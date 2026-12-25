"""Turn a context record into prompt text. retrieved=False gives the
input without repository context (baseline B5)."""
from __future__ import annotations

from collections import defaultdict


def render(ctx: dict, retrieved: bool = True) -> str:
    b = ctx["bug"]
    out = [f"## Bug report ({ctx['key']})",
           f"Summary: {b['summary']}",
           f"Type: {b.get('type') or '-'}   Priority: {b.get('priority') or '-'}   "
           f"Components: {', '.join(b.get('components') or []) or '-'}   "
           f"Affects: {', '.join(b.get('affects_versions') or []) or '-'}",
           "", b["description"] or "(no description)"]

    out += ["", "## Discussion before the fix was submitted"]
    if ctx["comments"]:
        for c in ctx["comments"]:
            out += [f"[{c['author']}, {(c['created'] or '')[:10]}]", c["body"], ""]
    else:
        out.append("(none)")

    if ctx["prior_prs"]:
        out += ["", "## Earlier fix attempts"]
        out += [f"- {p['title']} ({p['state']})" for p in ctx["prior_prs"]]

    p = ctx["patch"]
    out += ["", "## Submitted patch", f"Title: {p['title']}"]
    if p["body"]:
        out += ["", p["body"]]
    out += ["", "```diff", p["diff"], "```"]
    if p["summarized"]:
        out += ["Not shown in full:"] + [f"- {s}" for s in p["summarized"]]

    if ctx["delta"]:
        out += ["", "## Changed symbols"]
        out += [f"- {d['symbol']} ({d['file']}): {', '.join(d['change'])}" for d in ctx["delta"]]

    if retrieved:
        out += ["", "## Related code the patch did not change"]
        by_file = defaultdict(list)
        for r in ctx["retrieved"]:
            by_file[r["path"]].append(r)
        for path, hits in by_file.items():
            out += ["", f"### {path}"]
            for h in hits:
                out += [f"// lines {h['lines'][0]}-{h['lines'][1]}: {h['why']}", "```", h["text"], "```"]
    return "\n".join(out)
