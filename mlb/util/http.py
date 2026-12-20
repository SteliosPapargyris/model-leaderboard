"""Polite HTTP for every fetcher and poller.

One User-Agent (config.USER_AGENT); retries with capped, jittered backoff; Retry-After as seconds or an
HTTP date, remembered per host so other threads wait too; a minimum interval and a concurrency cap per
host; byte-range reads that insist on 206, a matching Content-Range and the exact length; grouping of
nearby ranges into one request; a size guard so a server that ignores Range cannot push a whole file.

Sources: the retry rules, Retry-After parsing, per-host cooldown and the range grouping (4 KiB gap,
16 MiB span) follow an earlier polite HTTP client of the author's (read 18 Dec 2026).
Host manners come from the task brief of 18 Dec 2026 and dossier 5.6: NOMADS one request at a time,
at least 5 s apart, at least 60 s back-off on 403, 429 or 503 [ai-13]; IEM 1 request a second [obs-4];
AWC the cache file [obs-2]; ECMWF prefer the AWS mirror [ai-7, nwp-6].
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import math
import random
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeVar
from urllib.parse import urlsplit

import requests

from mlb.config import USER_AGENT

#: Inclusive byte range, as in the HTTP Range header: (start, end) or (start, None) for "to the end".
ByteRange = tuple[int, int | None]

ATTEMPTS = 4            # tries per request (desk value)
BACKOFF_FIRST_S = 2.0   # ceiling doubles per retry: 2, 4, 8 ... jittered down to half (desk value)
BACKOFF_CAP_S = 60.0    # our own waits never exceed this (desk value)
RANGE_GAP = 4096        # merge ranges whose gap is at most this many bytes (desk value)
RANGE_MAX_SPAN = 16 * 1024 ** 2  # never merge into a request longer than this (desk value)
COOLDOWN_CAP_S = 3600.0  # a broken Retry-After header cannot block a host for more than this (desk value)


class HttpError(Exception):
    """A request failed for good (after retries, or a status that is never retried)."""

    def __init__(self, message: str, *, url: str, status: int | None = None) -> None:
        super().__init__(f"{message} [{status if status is not None else '-'}] {url}")
        self.url = url
        self.status = status


class NotFound(HttpError):
    """404 or 410: the file is not (yet) there. Never retried."""


class RangeError(HttpError):
    """The server ignored or mangled a Range request (200 instead of 206, wrong Content-Range, 416)."""


class TooLarge(HttpError):
    """The body is larger than ``max_bytes``; the transfer was stopped."""


class GiveUp(HttpError):
    """The host asked us to wait longer than the policy allows; try again on a later cycle."""


@dataclass(frozen=True)
class HostPolicy:
    """Manners for one host.

    ``min_interval_s``: minimum time between request starts. ``max_concurrency``: requests in flight.
    ``block_statuses``: answers that mean "slow down"; they are retried and start a host cooldown of at
    least ``block_backoff_s`` (or the Retry-After, if longer). ``retry_after_limit_s``: a longer requested
    wait raises GiveUp instead of sleeping inline.
    """

    min_interval_s: float = 0.0
    max_concurrency: int = 4
    block_statuses: tuple[int, ...] = (429, 503)
    block_backoff_s: float = 0.0
    retry_after_limit_s: float = 300.0
    source: str = ""


DEFAULT_POLICY = HostPolicy(source="default")
_S3_ECMWF = HostPolicy(min_interval_s=0.5, max_concurrency=2, block_backoff_s=20.0,
                       source="probed 18 Dec 2026: object GETs 1 s apart got 503 SlowDown with no Retry-After")
HOST_POLICIES: Mapping[str, HostPolicy] = MappingProxyType({
    "nomads.ncep.noaa.gov": HostPolicy(min_interval_s=5.0, max_concurrency=1, block_statuses=(403, 429, 503),
                                       block_backoff_s=60.0, source="task brief 18 Dec 2026; dossier 5.6 [ai-13]"),
    "mesonet.agron.iastate.edu": HostPolicy(min_interval_s=1.0, max_concurrency=1, source="1 request a second [obs-4]"),
    "aviationweather.gov": HostPolicy(min_interval_s=1.0, max_concurrency=1,
                                      source="at most 100 requests a minute; use the cache file [obs-2]"),
    "data.ecmwf.int": HostPolicy(max_concurrency=2, source="portal connection limits [ai-7, nwp-6]"),
    "ecmwf-forecasts.s3.eu-central-1.amazonaws.com": _S3_ECMWF,
    "ecmwf-forecasts.s3.amazonaws.com": _S3_ECMWF,
})


def host_key(url_or_host: str) -> str:
    """Lower-case host name of a URL or bare host ('' if none)."""
    text = (url_or_host or "").strip()
    if not text:
        return ""
    if "://" not in text:
        text = "https://" + text
    return (urlsplit(text).hostname or "").lower()


def parse_retry_after(value: str | None, now: datetime | None = None) -> float | None:
    """Seconds a Retry-After header asks for (delta-seconds or HTTP date); None if absent or unreadable."""
    if value is None:
        return None
    text = str(value).strip()
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text)
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - (now or datetime.now(timezone.utc))).total_seconds())


def backoff_seconds(attempt: int, rng: Callable[[], float] = random.random) -> float:
    """After try ``attempt`` (0-based) wait between half and all of min(cap, first * 2**attempt)."""
    ceiling = min(BACKOFF_CAP_S, BACKOFF_FIRST_S * 2 ** attempt)
    return ceiling * (0.5 + 0.5 * rng())


# --------------------------------------------------------------------------------------------------
# Range grouping (pure)
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RangeGroup:
    """One request covering several wanted ranges; ``members`` are indices into the input list."""

    start: int
    end: int | None
    members: tuple[int, ...]


def group_ranges(ranges: Sequence[ByteRange], gap: int = RANGE_GAP, max_span: int = RANGE_MAX_SPAN) -> list[RangeGroup]:
    """Merge ranges that are at most ``gap`` bytes apart into requests no longer than ``max_span``.

    Ranges are inclusive (start, end); an open end (None) never merges with what follows it. Overlapping
    ranges merge. The result is sorted by start; every input index appears in exactly one group.
    """
    for start, end in ranges:
        if start < 0 or (end is not None and end < start):
            raise ValueError(f"bad byte range ({start}, {end})")
    order = sorted(range(len(ranges)), key=lambda i: (ranges[i][0], math.inf if ranges[i][1] is None else ranges[i][1]))
    groups: list[list[Any]] = []
    for i in order:
        start, end = ranges[i]
        if groups:
            g_start, g_end, members = groups[-1]
            if (g_end is not None and end is not None and start - g_end - 1 <= gap
                    and max(end, g_end) - g_start + 1 <= max_span):
                groups[-1][1] = max(end, g_end)
                members.append(i)
                continue
        groups.append([start, end, [i]])
    return [RangeGroup(s, e, tuple(m)) for s, e, m in groups]


def slice_group(group: RangeGroup, content: bytes, ranges: Sequence[ByteRange]) -> dict[int, bytes]:
    """Cut each member range out of the bytes fetched for its group."""
    out: dict[int, bytes] = {}
    for i in group.members:
        start, end = ranges[i]
        out[i] = content[start - group.start: None if end is None else end - group.start + 1]
    return out


# --------------------------------------------------------------------------------------------------
# Per-host state, shared by every session of a process unless a test passes its own
# --------------------------------------------------------------------------------------------------


@dataclass
class _HostState:
    policy: HostPolicy
    lock: threading.Lock = field(default_factory=threading.Lock)
    slots: threading.BoundedSemaphore = field(init=False)
    next_start: float = 0.0
    cooldown_until: float = 0.0
    bytes: int = 0
    requests: int = 0

    def __post_init__(self) -> None:
        self.slots = threading.BoundedSemaphore(max(1, self.policy.max_concurrency))


class HostStates:
    """Thread-safe table of per-host timing state and byte counters."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hosts: dict[str, _HostState] = {}

    def get(self, host: str, policy: HostPolicy) -> _HostState:
        with self._lock:
            state = self._hosts.get(host)
            if state is None:
                state = self._hosts[host] = _HostState(policy)
            return state

    def bytes_by_host(self) -> dict[str, int]:
        with self._lock:
            return {h: s.bytes for h, s in self._hosts.items()}

    def requests_by_host(self) -> dict[str, int]:
        with self._lock:
            return {h: s.requests for h, s in self._hosts.items()}

    def total_bytes(self) -> int:
        return sum(self.bytes_by_host().values())


#: The process-wide table; every PoliteSession uses it unless given another.
SHARED_STATES = HostStates()


@dataclass(frozen=True)
class Fetched:
    """A finished response with its whole body."""

    url: str
    status: int
    headers: Mapping[str, str]
    content: bytes
    byte_range: ByteRange | None = None

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.content)


class _Transient(Exception):
    def __init__(self, error: HttpError) -> None:
        super().__init__(str(error))
        self.error = error


_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+|\*)")
T = TypeVar("T")


class PoliteSession:
    """HTTP client with the manners above. Thread-safe; one requests.Session per thread.

    ``sleep``, ``clock`` and ``rng`` are injectable for tests; ``states`` defaults to SHARED_STATES so
    that every session in the process shares host intervals and cooldowns.
    """

    def __init__(self, *, user_agent: str = USER_AGENT, policies: Mapping[str, HostPolicy] | None = None,
                 attempts: int = ATTEMPTS, timeout: tuple[float, float] = (20.0, 120.0),
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 rng: Callable[[], float] = random.random, states: HostStates | None = None) -> None:
        self.user_agent = user_agent
        self.policies = dict(HOST_POLICIES) | dict(policies or {})
        self.attempts = max(1, attempts)
        self.timeout = timeout
        self._sleep = sleep
        self._clock = clock
        self._rng = rng
        self.states = states if states is not None else SHARED_STATES
        self._local = threading.local()

    # -- plumbing -----------------------------------------------------------------------------------

    def policy_for(self, url_or_host: str) -> HostPolicy:
        return self.policies.get(host_key(url_or_host), DEFAULT_POLICY)

    def _session(self) -> requests.Session:
        s = getattr(self._local, "session", None)
        if s is None:
            s = self._local.session = requests.Session()
            s.headers["User-Agent"] = self.user_agent
        return s

    def close(self) -> None:
        s = getattr(self._local, "session", None)
        if s is not None:
            s.close()
            self._local.session = None

    def _note_cooldown(self, state: _HostState, seconds: float) -> None:
        if seconds <= 0 or not math.isfinite(seconds):
            return
        with state.lock:
            state.cooldown_until = max(state.cooldown_until, self._clock() + min(seconds, COOLDOWN_CAP_S))

    def _wait_turn(self, state: _HostState, url: str) -> None:
        with state.lock:
            now = self._clock()
            if state.cooldown_until - now > state.policy.retry_after_limit_s:
                raise GiveUp(f"host cooling down for {state.cooldown_until - now:.0f} s", url=url)
            start = max(now, state.next_start, state.cooldown_until)
            state.next_start = start + state.policy.min_interval_s
            state.requests += 1
        if start > now:
            self._sleep(start - now)

    # -- requests -----------------------------------------------------------------------------------

    def request(self, method: str, url: str, *, params: Mapping[str, Any] | None = None,
                headers: Mapping[str, str] | None = None, byte_range: ByteRange | None = None,
                max_bytes: int | None = None) -> Fetched:
        """One polite request with retries; returns the whole body or raises an HttpError subclass."""
        hdrs = {"User-Agent": self.user_agent, **(headers or {})}
        if byte_range is not None:
            start, end = byte_range
            if start < 0 or (end is not None and end < start):
                raise ValueError(f"bad byte range {byte_range}")
            hdrs["Range"] = f"bytes={start}-{'' if end is None else end}"
            hdrs["Accept-Encoding"] = "identity"   # byte counts must match the file, not a compressed body
        state = self.states.get(host_key(url), self.policy_for(url))
        last: HttpError | None = None
        for attempt in range(self.attempts):
            try:
                with state.slots:
                    self._wait_turn(state, url)
                    return self._attempt(method, url, params, hdrs, byte_range, max_bytes, state)
            except _Transient as exc:
                last = exc.error
                if attempt == self.attempts - 1:
                    break
                self._sleep(backoff_seconds(attempt, self._rng))
        assert last is not None
        raise last

    def _attempt(self, method: str, url: str, params: Mapping[str, Any] | None, hdrs: Mapping[str, str],
                 byte_range: ByteRange | None, max_bytes: int | None, state: _HostState) -> Fetched:
        policy = state.policy
        try:
            resp = self._session().request(method, url, params=params, headers=hdrs, timeout=self.timeout,
                                           stream=True, allow_redirects=True)
        except (requests.ConnectionError, requests.Timeout) as exc:
            raise _Transient(HttpError(f"{type(exc).__name__}: {exc}", url=url)) from exc
        try:
            status = resp.status_code
            if 200 <= status < 300:
                return self._read_ok(resp, url, method, byte_range, max_bytes, state)
            asked = parse_retry_after(resp.headers.get("Retry-After"))
            if status in (404, 410):
                raise NotFound("not found", url=url, status=status)
            if status == 416:
                raise RangeError("range not satisfiable", url=url, status=status)
            blocked = status in policy.block_statuses
            if blocked or status in (408, 429) or status >= 500:
                wait = max(asked or 0.0, policy.block_backoff_s if blocked else 0.0)
                if asked is not None and asked > policy.retry_after_limit_s:
                    self._note_cooldown(state, asked)
                    raise GiveUp(f"Retry-After {asked:.0f} s is over the limit", url=url, status=status)
                self._note_cooldown(state, wait)
                raise _Transient(HttpError("transient status", url=url, status=status))
            raise HttpError("request refused", url=url, status=status)
        finally:
            resp.close()

    def _read_ok(self, resp: requests.Response, url: str, method: str, byte_range: ByteRange | None,
                 max_bytes: int | None, state: _HostState) -> Fetched:
        headers = dict(resp.headers)
        expected: int | None = None
        if byte_range is not None:
            if resp.status_code != 206:
                raise RangeError("server ignored the Range header", url=url, status=resp.status_code)
            start, end = byte_range
            match = _CONTENT_RANGE.fullmatch(resp.headers.get("Content-Range", "").strip())
            if match:
                got_start, got_end = int(match[1]), int(match[2])
                total = int(match[3]) if match[3] != "*" else None
                # RFC 9110 section 14.1.2 (read 18 Dec 2026): a last-pos at or past the length is replaced by length - 1.
                cut_at_eof = end is not None and total is not None and got_end == total - 1 and got_end < end
                if got_start != start or (end is not None and got_end != end and not cut_at_eof):
                    raise RangeError(f"Content-Range {match[0]!r} does not match {byte_range}", url=url,
                                     status=206)
                expected = got_end - got_start + 1
            elif end is not None:
                expected = end - start + 1
        elif "Content-Encoding" not in resp.headers and resp.headers.get("Content-Length", "").isdigit():
            expected = int(resp.headers["Content-Length"])
        if method.upper() == "HEAD":
            return Fetched(resp.url, resp.status_code, headers, b"", byte_range)
        if max_bytes is not None and expected is not None and expected > max_bytes:
            raise TooLarge(f"{expected} bytes announced, limit {max_bytes}", url=url, status=resp.status_code)
        chunks: list[bytes] = []
        size = 0
        try:
            for chunk in resp.iter_content(chunk_size=1 << 16):
                if chunk:
                    chunks.append(chunk)
                    size += len(chunk)
                    if max_bytes is not None and size > max_bytes:
                        raise TooLarge(f"over {max_bytes} bytes", url=url, status=resp.status_code)
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as exc:
            raise _Transient(HttpError(f"broken body: {exc}", url=url, status=resp.status_code)) from exc
        content = b"".join(chunks)
        with state.lock:
            state.bytes += len(content)
        if expected is not None and len(content) != expected:
            raise _Transient(HttpError(f"short body: {len(content)} of {expected} bytes", url=url,
                                       status=resp.status_code))
        return Fetched(resp.url, resp.status_code, headers, content, byte_range)

    # -- conveniences -------------------------------------------------------------------------------

    def get(self, url: str, **kwargs: Any) -> Fetched:
        return self.request("GET", url, **kwargs)

    def head(self, url: str, **kwargs: Any) -> Fetched:
        return self.request("HEAD", url, **kwargs)

    def get_bytes(self, url: str, **kwargs: Any) -> bytes:
        return self.get(url, **kwargs).content

    def get_text(self, url: str, **kwargs: Any) -> str:
        return self.get(url, **kwargs).text

    def get_json(self, url: str, **kwargs: Any) -> Any:
        return self.get(url, **kwargs).json()

    def exists(self, url: str) -> bool:
        """True on 2xx to a HEAD request, False on 404 or 410; other failures raise."""
        try:
            self.head(url)
            return True
        except NotFound:
            return False

    def fetch_ranges(self, url: str, ranges: Sequence[ByteRange], *, gap: int = RANGE_GAP,
                     max_span: int = RANGE_MAX_SPAN, workers: int = 1) -> list[bytes]:
        """Bytes of each range, in input order, fetched as grouped requests (see group_ranges)."""
        groups = group_ranges(ranges, gap=gap, max_span=max_span)
        out: list[bytes | None] = [None] * len(ranges)

        def one(group: RangeGroup) -> dict[int, bytes]:
            return slice_group(group, self.get_bytes(url, byte_range=(group.start, group.end)), ranges)

        if workers <= 1 or len(groups) <= 1:
            parts = [one(g) for g in groups]
        else:
            with cf.ThreadPoolExecutor(max_workers=workers) as pool:
                parts = list(pool.map(one, groups))
        for part in parts:
            for i, blob in part.items():
                out[i] = blob
        unfilled = [i for i, b in enumerate(out) if b is None]
        if unfilled:
            raise RuntimeError(f"ranges left unfilled: {unfilled}")
        return [b for b in out if b is not None]


def try_mirrors(urls: Iterable[str], fetch: Callable[[str], T]) -> tuple[str, T]:
    """Call ``fetch`` on each URL in order and return (url, result) of the first success.

    NotFound, GiveUp and other HttpErrors move on to the next mirror; when every mirror fails the last
    error is raised (NotFound only if every mirror said not found).
    """
    errors: list[HttpError] = []
    for url in urls:
        try:
            return url, fetch(url)
        except HttpError as exc:
            errors.append(exc)
    if not errors:
        raise ValueError("no mirror URLs given")
    if all(isinstance(e, NotFound) for e in errors):
        raise errors[-1]
    raise next(e for e in reversed(errors) if not isinstance(e, NotFound))
