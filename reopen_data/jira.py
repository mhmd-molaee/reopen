"""Apache Jira fetchers (no authentication needed)."""
from __future__ import annotations

import logging

from . import config
from .client import HttpClient

log = logging.getLogger(__name__)
API = config.JIRA_API

FIELDS = ",".join([
    "summary", "description", "status", "priority", "resolution", "resolutiondate", "labels",
    "components", "issuetype", "versions", "fixVersions", "created", "updated", "comment",
    "issuelinks", "reporter", "assignee",
])


def _name(v):
    return (v or {}).get("name") if isinstance(v, dict) else v


def _person(v):
    return (v or {}).get("displayName") if v else None


ROSTER_FIELDS = "reporter,assignee,created,resolutiondate,resolution,issuetype"


def fetch_roster(client: HttpClient, jira_key: str, page_size: int = 1000) -> list[dict]:
    """Every issue of a Jira project (all years, all types), with only the fields needed for
    people-experience features: who reported it, who it is assigned to now, when it was
    created and resolved. One JQL search page per `page_size` issues."""
    jql = f"project = {jira_key} ORDER BY created ASC"
    out: list[dict] = []
    total = None
    while total is None or len(out) < total:
        j = client.get_json(f"{API}/search", params={"jql": jql, "fields": ROSTER_FIELDS,
                                                     "startAt": len(out), "maxResults": page_size})
        total = j["total"]
        if not j["issues"]:
            break
        for it in j["issues"]:
            f = it["fields"]
            out.append({"id": it["id"], "key": it["key"], "issuetype": _name(f.get("issuetype")),
                        "reporter": _person(f.get("reporter")), "assignee": _person(f.get("assignee")),
                        "created": f.get("created"), "resolutiondate": f.get("resolutiondate"),
                        "resolution": _name(f.get("resolution"))})
        log.info("%s roster: %d/%d", jira_key, len(out), total)
    return out


def fetch_roster_row(client: HttpClient, key: str) -> dict | None:
    """One issue's roster row (the fields of `fetch_roster`), for an issue of another Jira
    project that a studied issue links to."""
    j = client.get_json(f"{API}/issue/{key}", params={"fields": ROSTER_FIELDS}, allow_missing=True)
    if j is None:
        return None
    f = j["fields"]
    return {"id": j["id"], "key": j["key"], "issuetype": _name(f.get("issuetype")),
            "reporter": _person(f.get("reporter")), "assignee": _person(f.get("assignee")),
            "created": f.get("created"), "resolutiondate": f.get("resolutiondate"),
            "resolution": _name(f.get("resolution"))}


def fetch_issue(client: HttpClient, issue_id: str) -> dict | None:
    """Issue fields, all comments, full status/field history and remote (GitHub) links."""
    j = client.get_json(f"{API}/issue/{issue_id}", params={"expand": "changelog", "fields": FIELDS},
                        allow_missing=True)
    if j is None:
        return None
    f = j["fields"]
    key = j["key"]

    histories = j["changelog"]["histories"]
    total = j["changelog"].get("total", len(histories))
    while len(histories) < total:  # expand=changelog can be capped; page the rest
        page = client.get_json(f"{API}/issue/{key}/changelog", params={"startAt": len(histories)},
                               allow_missing=True)
        if not page or not page.get("values"):
            log.warning("%s: changelog truncated at %d/%d", key, len(histories), total)
            break
        histories.extend(page["values"])

    comments = f["comment"]["comments"]
    if f["comment"]["total"] > len(comments):
        page = client.get_json(f"{API}/issue/{key}/comment", params={"maxResults": 5000})
        comments = page["comments"]

    remotelinks = client.get_json(f"{API}/issue/{issue_id}/remotelink", allow_missing=True) or []

    return {
        "id": j["id"], "key": key, "html_url": f"https://issues.apache.org/jira/browse/{key}",
        "summary": f.get("summary"), "description": f.get("description") or "",
        "status": _name(f.get("status")), "priority": _name(f.get("priority")),
        "resolution": _name(f.get("resolution")), "resolutiondate": f.get("resolutiondate"),
        "issuetype": _name(f.get("issuetype")), "labels": f.get("labels") or [],
        "components": [c["name"] for c in f.get("components") or []],
        "versions": [v["name"] for v in f.get("versions") or []],
        "fixVersions": [v["name"] for v in f.get("fixVersions") or []],
        "created": f.get("created"), "updated": f.get("updated"),
        "reporter": _person(f.get("reporter")), "assignee": _person(f.get("assignee")),
        "issuelinks": [{"type": l["type"]["name"],
                        "outward": (l.get("outwardIssue") or {}).get("key"),
                        "inward": (l.get("inwardIssue") or {}).get("key")}
                       for l in f.get("issuelinks") or []],
        "comments": [{"author": _person(c.get("author")), "created": c["created"],
                      "updated": c.get("updated"), "body": c.get("body") or ""} for c in comments],
        "changelog": [{"created": h["created"], "author": _person(h.get("author")),
                       "items": [{"field": i["field"], "from": i.get("fromString"), "to": i.get("toString")}
                                 for i in h["items"]]}
                      for h in histories],
        "remotelinks": [{"url": (r.get("object") or {}).get("url"),
                         "title": (r.get("object") or {}).get("title")} for r in remotelinks],
    }
