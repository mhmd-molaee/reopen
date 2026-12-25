"""HTTP client with per-host throttling, outage waiting and GitHub rate-limit handling."""
from __future__ import annotations

import logging
import threading
import time
from urllib.parse import urlsplit

import requests

from . import config

log = logging.getLogger(__name__)


class RateLimited(Exception):
    """GitHub budget exhausted and the reset is further away than max_wait."""

    def __init__(self, reset_at: float):
        self.reset_at = reset_at
        mins = max(0, reset_at - time.time()) / 60
        super().__init__(f"GitHub rate limit exhausted; resets in {mins:.0f} min. "
                         "Add a token in reopen_data/config.py or re-run later (fetch resumes).")


class HostUnreachable(Exception):
    """A host stayed unreachable longer than max_outage."""


class AuthError(Exception):
    """A configured token was rejected; stop instead of failing every request."""


class _HostGate:
    """Process-wide state per host: minimum spacing between requests and a
    shared outage flag, so N threads don't each hammer a host that is down."""

    def __init__(self, min_interval: float):
        self.min_interval = min_interval
        self.lock = threading.Lock()
        self.next_at = 0.0
        self.down_since: float | None = None

    def wait_turn(self) -> None:
        with self.lock:
            now = time.monotonic()
            at = max(now, self.next_at)
            self.next_at = at + self.min_interval
        if at > now:
            time.sleep(at - now)


_GATES: dict[str, _HostGate] = {}
_JIRA_TOKEN_REJECTED = threading.Event()  # process-wide: stop sending a token Jira refused
_GATES_LOCK = threading.Lock()


def _gate(url: str) -> _HostGate:
    host = urlsplit(url).hostname or ""
    with _GATES_LOCK:
        if host not in _GATES:
            _GATES[host] = _HostGate(config.HOST_MIN_INTERVAL.get(host, 0.0))
        return _GATES[host]


class HttpClient:
    def __init__(self, github_token: str = "", max_wait: float = 3700,
                 max_outage: float = config.MAX_OUTAGE_SECONDS, jira_token: str | None = None):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = config.USER_AGENT
        self.github_token = github_token
        self.jira_token = config.jira_token() if jira_token is None else jira_token
        self._jira_limits_logged = False
        self.max_wait = max_wait
        self.max_outage = max_outage
        self.gh_remaining: int | None = None
        self.gh_reset: float = 0.0
        self.gh_calls = 0
        self.gql_remaining: int | None = None  # GraphQL has its own points budget
        self.gql_reset: float = 0.0
        self.gql_calls = 0

    # ------------------------------------------------------------------ core
    def _is_github(self, url: str) -> bool:
        return url.startswith(config.GITHUB_API)

    def _github_headers(self, accept: str) -> dict:
        h = {"Accept": accept, "X-GitHub-Api-Version": "2022-11-28"}
        if self.github_token:
            h["Authorization"] = f"Bearer {self.github_token}"
        return h

    def _jira_headers(self) -> dict:
        h = {"Accept": "application/json"}
        if self.jira_token and not _JIRA_TOKEN_REJECTED.is_set():
            h["Authorization"] = f"Bearer {self.jira_token}"
        return h

    def _observe_jira_limits(self, gate: _HostGate, r: requests.Response) -> None:
        """Jira Data Center rate limiting advertises a token bucket in headers
        (X-RateLimit-FillRate per X-RateLimit-Interval-Seconds). Log it once, and
        slow down if the server allows less than we send. Never speeds up on its
        own: raise HOST_MIN_INTERVAL by hand if the advertised limit justifies it."""
        h = r.headers
        if not self._jira_limits_logged:
            self._jira_limits_logged = True
            found = {k: v for k, v in h.items() if k.lower().startswith("x-ratelimit") or k.lower() == "retry-after"}
            log.info("Jira (%s): rate-limit headers %s", "token" if self.jira_token else "anonymous",
                     found or "none advertised")
        try:
            fill, interval = float(h["X-RateLimit-FillRate"]), float(h.get("X-RateLimit-Interval-Seconds", 1))
        except (KeyError, ValueError):
            return
        if fill > 0 and interval / fill > gate.min_interval:
            log.info("Jira allows %.2f req/s; slowing down to match", fill / interval)
            gate.min_interval = interval / fill

    def _wait_or_raise(self, until: float) -> None:
        wait = until - time.time() + 2
        if wait <= 0:
            return
        if wait > self.max_wait:
            raise RateLimited(until)
        log.info("GitHub rate limit reached: pausing %.0f min until reset", wait / 60)
        time.sleep(wait)

    def _connection_failed(self, gate: _HostGate, host: str, err: Exception, attempt: int) -> None:
        """Back off on connection errors. Short blips retry quickly; a host that
        stays down (e.g. an IP block) is waited out with long, growing pauses."""
        with gate.lock:
            first = gate.down_since is None
            if first:
                gate.down_since = time.time()
            down_for = time.time() - gate.down_since
        if down_for > self.max_outage:
            raise HostUnreachable(f"{host} unreachable for {down_for / 3600:.1f} h ({type(err).__name__})")
        pause = min(5 * 2 ** attempt, 1800)
        if attempt >= 3 or first:
            log.warning("%s unreachable for %.0f min (%s); next try in %.0f s", host, down_for / 60,
                        _short(err), pause)
        time.sleep(pause)

    def get(self, url: str, params: dict | None = None, accept: str = "application/vnd.github+json",
            allow_missing: bool = False) -> requests.Response | None:
        github = self._is_github(url)
        host = urlsplit(url).hostname or ""
        jira = url.startswith(config.JIRA_API)
        headers = self._github_headers(accept) if github else self._jira_headers() if jira else {"Accept": "application/json"}
        gate = _gate(url)
        attempt = http_errors = 0
        while True:
            if github and self.gh_remaining == 0:
                self._wait_or_raise(self.gh_reset)
                self.gh_remaining = None
            gate.wait_turn()
            try:
                r = self.session.get(url, params=params, headers=headers, timeout=90)
            except (requests.ConnectionError, requests.Timeout) as e:
                self._connection_failed(gate, host, e, attempt)
                attempt += 1
                continue
            if gate.down_since is not None:
                log.info("%s reachable again after %.0f min", host, (time.time() - gate.down_since) / 60)
                gate.down_since = None
            attempt = 0

            if jira:
                self._observe_jira_limits(gate, r)
                if r.status_code == 401 and "Authorization" in headers:
                    # The token is optional for public Apache Jira data: drop it and continue.
                    if not _JIRA_TOKEN_REJECTED.is_set():
                        _JIRA_TOKEN_REJECTED.set()
                        log.error("Jira rejected JIRA_TOKEN (401); continuing anonymously. Apache Jira is "
                                  "self-hosted: it needs a Jira Personal Access Token from your profile at "
                                  "issues.apache.org, not an Atlassian Cloud (ATATT...) API token.")
                    headers = self._jira_headers()
                    continue
            if github and r.status_code == 401 and self.github_token:
                raise AuthError("GitHub rejected GITHUB_TOKEN (401): check or regenerate it in reopen_data/local_settings.py")

            if github:
                self.gh_calls += 1
                if "X-RateLimit-Remaining" in r.headers:
                    self.gh_remaining = int(r.headers["X-RateLimit-Remaining"])
                    self.gh_reset = float(r.headers.get("X-RateLimit-Reset", 0))
                if r.status_code in (403, 429):
                    if self.gh_remaining == 0:
                        self._wait_or_raise(self.gh_reset)
                        self.gh_remaining = None
                        continue
                    if "Retry-After" in r.headers or "secondary rate limit" in r.text.lower():
                        self._wait_or_raise(time.time() + float(r.headers.get("Retry-After", 60)))
                        continue

            if r.status_code == 429 or r.status_code >= 500:
                http_errors += 1
                if http_errors > 6:
                    r.raise_for_status()
                wait = float(r.headers.get("Retry-After", 5 * 2 ** http_errors))
                log.info("HTTP %s from %s; retry in %.0f s", r.status_code, host, wait)
                time.sleep(wait)
                continue
            if allow_missing and r.status_code in (404, 410, 451):
                return None
            if allow_missing and jira and r.status_code in (401, 403) and "Authorization" not in headers:
                return None  # restricted (non-public) Jira issue: treat as missing
            r.raise_for_status()
            return r

    def graphql(self, query: str, variables: dict | None = None) -> dict:
        """POST a GitHub GraphQL query; returns the full response ({"data", "errors"}).
        Per-field errors (e.g. NOT_FOUND for one aliased PR) are left to the caller."""
        url = config.GITHUB_GRAPHQL
        host = urlsplit(url).hostname or ""
        gate = _gate(url)
        attempt = http_errors = 0
        while True:
            if self.gql_remaining == 0:
                self._wait_or_raise(self.gql_reset)
                self.gql_remaining = None
            gate.wait_turn()
            try:
                r = self.session.post(url, json={"query": query, "variables": variables or {}},
                                      headers=self._github_headers("application/json"), timeout=120)
            except (requests.ConnectionError, requests.Timeout) as e:
                self._connection_failed(gate, host, e, attempt)
                attempt += 1
                continue
            if gate.down_since is not None:
                log.info("%s reachable again after %.0f min", host, (time.time() - gate.down_since) / 60)
                gate.down_since = None
            attempt = 0
            if r.status_code == 401:
                raise AuthError("GitHub rejected GITHUB_TOKEN (401): check or regenerate it in reopen_data/local_settings.py")
            self.gql_calls += 1
            if "X-RateLimit-Remaining" in r.headers:
                self.gql_remaining = int(r.headers["X-RateLimit-Remaining"])
                self.gql_reset = float(r.headers.get("X-RateLimit-Reset", 0))
            if r.status_code in (403, 429):
                if self.gql_remaining == 0:
                    continue  # waits at the top of the loop
                self._wait_or_raise(time.time() + float(r.headers.get("Retry-After", 60)))
                continue
            if r.status_code >= 500:  # GraphQL returns 502 for queries that time out server-side
                http_errors += 1
                if http_errors > 6:
                    r.raise_for_status()
                wait = 5 * 2 ** http_errors
                log.info("HTTP %s from GitHub GraphQL; retry in %.0f s", r.status_code, wait)
                time.sleep(wait)
                continue
            r.raise_for_status()
            j = r.json()
            if any(e.get("type") == "RATE_LIMITED" for e in j.get("errors") or []):
                self._wait_or_raise(max(self.gql_reset, time.time() + 60))
                self.gql_remaining = None
                continue
            return j

    # --------------------------------------------------------------- helpers
    def get_json(self, url: str, params: dict | None = None, allow_missing: bool = False):
        r = self.get(url, params=params, allow_missing=allow_missing)
        return None if r is None else r.json()

    def get_paginated(self, url: str, params: dict | None = None, max_pages: int = 30) -> list:
        """GitHub list endpoint, following Link: rel=next."""
        params = {"per_page": 100, **(params or {})}
        out: list = []
        for _ in range(max_pages):
            r = self.get(url, params=params, allow_missing=True)
            if r is None:
                break
            out.extend(r.json())
            nxt = r.links.get("next", {}).get("url")
            if not nxt:
                break
            url, params = nxt, None
        return out


def _short(err: Exception) -> str:
    s = str(err)
    for marker in ("WinError", "Errno", "timed out", "RemoteDisconnected", "Connection refused"):
        i = s.find(marker)
        if i >= 0:
            return s[i:i + 90].split("'")[0].rstrip(" (,")
    return type(err).__name__
