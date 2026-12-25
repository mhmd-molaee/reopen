"""Embed every source chunk of the repo at each instance's base revision.

    python -m context.embed hadoop hbase cassandra spark vscode

Vectors are cached by chunk hash, so a function that did not change between
two revisions is embedded once. Only validation and test instances (the last
40% of each project by t*) are indexed. Resumable: finished revisions and
already chunked (blob, path) pairs are skipped.

    python -m context.embed hadoop --revs revs.txt     # only these revisions

Runs on the GPU when there is one, else on the CPU (about 10-20x slower).
REOPEN_INDEX_DIR moves the index elsewhere.

Output: data/context/index/<project>.sqlite
  files(blob, path, chunks)  chunks = JSON [[start, end, symbol, hash], ...]
  vecs(hash, v)              float16, L2-normalised
  revs(sha)                  revisions fully indexed
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import subprocess
import time
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from reopen_data import config
from .chunks import chunk_file, chunk_hash, language

MODEL = "Alibaba-NLP/gte-modernbert-base"
INDEX_DIR = Path(os.environ.get("REOPEN_INDEX_DIR", config.DATA_DIR / "context" / "index"))
BATCH = 64
FLUSH_AT = 20_000

log = logging.getLogger("embed")


def eval_revisions(project: str) -> list[str]:
    """Base revisions of the val + test instances, oldest first."""
    from .build import load, split
    rows = load(project)
    shas = [r["inputs"]["patch"].get("base_sha") for r in split(rows, "val") + split(rows, "test")]
    return list(dict.fromkeys(s for s in shas if s))


def open_db(project: str) -> sqlite3.Connection:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(INDEX_DIR / f"{project}.sqlite")
    db.execute("pragma journal_mode=wal")
    db.execute("create table if not exists files(blob text, path text, chunks text, primary key(blob, path))")
    db.execute("create table if not exists vecs(hash text primary key, v blob)")
    db.execute("create table if not exists revs(sha text primary key)")
    return db


class Blobs:
    """One long-running `git cat-file --batch` per repo."""

    def __init__(self, project: str):
        self.p = subprocess.Popen(["git", "--git-dir", str(config.REPOS_DIR / f"{project}.git"),
                                   "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def read(self, sha: str) -> bytes:
        self.p.stdin.write(sha.encode() + b"\n")
        self.p.stdin.flush()
        header = self.p.stdout.readline().split()
        if header[1] == b"missing":
            return b""
        data = self.p.stdout.read(int(header[2]))
        self.p.stdout.read(1)
        return data


def ls_tree(project: str, rev: str) -> list[tuple[str, str]] | None:
    r = subprocess.run(["git", "--git-dir", str(config.REPOS_DIR / f"{project}.git"), "-c", "core.quotePath=false",
                        "ls-tree", "-r", rev], capture_output=True)
    if r.returncode != 0:
        return None
    out = []
    for line in filter(None, r.stdout.decode("utf-8", "replace").split("\n")):
        meta, path = line.split("\t", 1)
        mode, kind, blob = meta.split()
        if kind == "blob" and language(path):
            out.append((blob, path))
    return out


def _chunk(job):
    blob, path, data = job
    return blob, path, [(c.start, c.end, c.symbol, c.text) for c in chunk_file(path, data)]


class Embedder:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModel.from_pretrained(MODEL).to(self.device, dtype).eval()

    @torch.no_grad()
    def __call__(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), BATCH):
            b = self.tok(texts[i:i + BATCH], padding=True, truncation=True, max_length=512,
                         return_tensors="pt").to(self.device)
            v = self.model(**b).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(v.float(), dim=-1).half().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 768), np.float16)


def flush(db, embed, pending: dict[str, str], files: list, revs: list):
    """Vectors, file rows and finished revisions go in one transaction, so a
    crash never leaves a file marked as chunked without its vectors."""
    items = sorted(pending.items(), key=lambda kv: len(kv[1]))
    vecs = embed([t for _, t in items])
    db.executemany("insert or ignore into vecs values (?, ?)",
                   [(h, v.tobytes()) for (h, _), v in zip(items, vecs)])
    db.executemany("insert or ignore into files values (?, ?, ?)", files)
    db.executemany("insert or ignore into revs values (?)", [(r,) for r in revs])
    db.commit()
    pending.clear()
    files.clear()
    revs.clear()


def index_project(project: str, embed: Embedder, pool: Pool, revs: list[str] | None = None):
    db = open_db(project)
    done = {r[0] for r in db.execute("select sha from revs")}
    have = {(b, p) for b, p in db.execute("select blob, path from files")}
    vecs = {r[0] for r in db.execute("select hash from vecs")}
    revs = revs if revs is not None else eval_revisions(project)
    blobs = Blobs(project)
    log.info("%s: %d revisions (%d done), %d files, %d vectors cached",
             project, len(revs), len(done), len(have), len(vecs))

    pending: dict[str, str] = {}
    files, finished = [], []
    t0 = time.time()
    for i, rev in enumerate(revs):
        if rev in done:
            continue
        tree = ls_tree(project, rev)
        if tree is None:
            log.warning("%s: revision %s not in clone, skipped", project, rev[:10])
            continue
        jobs = [(b, p, blobs.read(b)) for b, p in tree if (b, p) not in have]
        for blob, path, chunks in pool.imap_unordered(_chunk, jobs, chunksize=16):
            meta = []
            for start, end, sym, text in chunks:
                h = chunk_hash(path, text)
                meta.append((start, end, sym, h))
                if h not in vecs:
                    vecs.add(h)
                    pending[h] = f"{path}\n{text}"
            files.append((blob, path, json.dumps(meta)))
            have.add((blob, path))
        finished.append(rev)
        if len(pending) >= FLUSH_AT:
            flush(db, embed, pending, files, finished)
        if i % 20 == 0:
            log.info("%s: rev %d/%d, %d new files, %d vectors, %.0f min",
                     project, i + 1, len(revs), len(jobs), len(vecs), (time.time() - t0) / 60)
    flush(db, embed, pending, files, finished)
    log.info("%s: done, %d vectors, %.0f min", project, len(vecs), (time.time() - t0) / 60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("projects", nargs="+")
    ap.add_argument("--revs", help="file with one revision per line (default: val + test base revisions)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    revs = Path(a.revs).read_text(encoding="utf-8").split() if a.revs else None
    embed = Embedder()
    with Pool(6) as pool:
        for project in a.projects:
            index_project(project, embed, pool, revs)


if __name__ == "__main__":
    main()
