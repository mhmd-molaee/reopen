"""Word counts of every chunk in the dense index, for BM25 over the whole repo.

    python -m context.lexical hadoop hbase ...

Reads the (blob, path) pairs that context.embed has chunked, re-chunks them
and stores postings. Run it after (or while) embedding; it only processes
pairs it has not seen, so it can be re-run to catch up.

Output: data/context/index/<project>_bm25.sqlite
  postings(word, hash, tf)    one row per word per chunk
  chunks(hash, dl)            chunk length in words
  done(blob, path)
"""
from __future__ import annotations

import logging
import sqlite3
import sys
import time
from collections import Counter
from multiprocessing import Pool

from .chunks import chunk_file, chunk_hash
from .embed import INDEX_DIR, Blobs
from .retrieve import words

log = logging.getLogger("lexical")


def open_db(project: str) -> sqlite3.Connection:
    db = sqlite3.connect(INDEX_DIR / f"{project}_bm25.sqlite")
    db.execute("pragma journal_mode=wal")
    db.execute("pragma synchronous=off")
    db.execute("create table if not exists postings(word text, hash text, tf integer)")
    db.execute("create table if not exists chunks(hash text primary key, dl integer)")
    db.execute("create table if not exists done(blob text, path text, primary key(blob, path))")
    return db


def _count(job):
    blob, path, data = job
    out = []
    for c in chunk_file(path, data):
        tf = Counter(words(c.text))
        out.append((chunk_hash(path, c.text), sum(tf.values()), tf))
    return blob, path, out


def index_project(project: str, pool: Pool):
    src = sqlite3.connect((INDEX_DIR / f"{project}.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    db = open_db(project)
    done = {(b, p) for b, p in db.execute("select blob, path from done")}
    seen = {h for (h,) in db.execute("select hash from chunks")}
    todo = [(b, p) for b, p in src.execute("select blob, path from files") if (b, p) not in done]
    log.info("%s: %d files to index (%d done, %d chunks)", project, len(todo), len(done), len(seen))
    blobs = Blobs(project)
    t0 = time.time()
    for i in range(0, len(todo), 2000):
        part = todo[i:i + 2000]
        jobs = [(b, p, blobs.read(b)) for b, p in part]
        post, lens = [], []
        for blob, path, chunks in pool.imap_unordered(_count, jobs, chunksize=32):
            for h, dl, tf in chunks:
                if h in seen:
                    continue
                seen.add(h)
                lens.append((h, dl))
                post.extend((w, h, n) for w, n in tf.items())
        db.executemany("insert into postings values (?, ?, ?)", post)
        db.executemany("insert or ignore into chunks values (?, ?)", lens)
        db.executemany("insert or ignore into done values (?, ?)", part)
        db.commit()
        log.info("%s: %d/%d files, %d chunks, %.1f min", project, i + len(part), len(todo), len(seen),
                 (time.time() - t0) / 60)
    db.execute("create index if not exists postings_word on postings(word)")
    db.commit()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with Pool(6) as pool:
        for project in sys.argv[1:]:
            index_project(project, pool)


if __name__ == "__main__":
    main()
