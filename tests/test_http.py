"""Polite HTTP against a local server (no internet). Time is faked: sleeps advance a fake clock."""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import pytest

from mlb import config
from mlb.util import http
from mlb.util.http import (GiveUp, HostPolicy, HostStates, HttpError, NotFound, PoliteSession, RangeError,
                           TooLarge, group_ranges, parse_retry_after, slice_group, try_mirrors)

BODY = (bytes(range(256)) * 4)[:1000]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # keep test output clean
        pass

    def _send(self, status, body=b"", headers=None, head=False):
        self.send_response(status)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def _handle(self, head):
        srv = self.server
        path = urlsplit(self.path).path
        with srv.lock:
            n = srv.counters[path] = srv.counters.get(path, 0) + 1
            srv.last_headers = dict(self.headers)
        rng = self.headers.get("Range")
        if path == "/data":
            if rng:
                m = re.fullmatch(r"bytes=(\d+)-(\d*)", rng)
                a = int(m[1])
                b = min(int(m[2]) if m[2] else len(BODY) - 1, len(BODY) - 1)
                if a >= len(BODY):
                    return self._send(416, head=head)
                return self._send(206, BODY[a:b + 1], {"Content-Range": f"bytes {a}-{b}/{len(BODY)}"}, head)
            return self._send(200, BODY, head=head)
        if path == "/ignore-range":
            return self._send(200, BODY, head=head)
        if path == "/short":
            return self._send(206, BODY[:50], {"Content-Range": f"bytes 0-99/{len(BODY)}"}, head)
        if path == "/bad-range":
            return self._send(206, BODY[5:105], {"Content-Range": f"bytes 5-104/{len(BODY)}"}, head)
        if path == "/flaky":
            return self._send(503, b"busy", {"Retry-After": "30"}) if n == 1 else self._send(200, b"ok")
        if path == "/date-retry":
            when = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=120), usegmt=True)
            return self._send(429, b"slow", {"Retry-After": when}) if n == 1 else self._send(200, b"ok")
        if path == "/forbidden-once":
            return self._send(403, b"no") if n == 1 else self._send(200, b"ok")
        if path == "/always-500":
            return self._send(500, b"err")
        if path == "/far-retry":
            return self._send(503, b"later", {"Retry-After": "4000"})
        if path == "/headers":
            return self._send(200, json.dumps(dict(self.headers)).encode(), head=head)
        if path == "/big":
            return self._send(200, b"x" * 5000, head=head)
        return self._send(404, b"missing", head=head)

    def do_GET(self):
        self._handle(head=False)

    def do_HEAD(self):
        self._handle(head=True)


class QuietServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):  # clients may drop kept-alive sockets; not a failure
        pass


@pytest.fixture
def server():
    srv = QuietServer(("127.0.0.1", 0), Handler)
    srv.counters, srv.last_headers, srv.lock = {}, {}, threading.Lock()
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", srv
    srv.shutdown()
    srv.server_close()


class FakeTime:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def make_session(fake: FakeTime, attempts: int = 4, **policy) -> PoliteSession:
    policies = {"127.0.0.1": HostPolicy(**policy)} if policy else None
    return PoliteSession(policies=policies, attempts=attempts, sleep=fake.sleep, clock=fake.clock,
                         rng=lambda: 0.0, states=HostStates(), timeout=(5.0, 10.0))


# -- pure helpers --------------------------------------------------------------------------------------


def test_parse_retry_after():
    now = datetime(2026, 12, 18, 9, 0, tzinfo=timezone.utc)
    assert parse_retry_after("120") == 120.0
    assert parse_retry_after("Fri, 18 Dec 2026 09:02:00 GMT", now) == 120.0
    assert parse_retry_after("Fri, 18 Dec 2026 08:00:00 GMT", now) == 0.0
    assert parse_retry_after("soon") is None and parse_retry_after(None) is None


def test_backoff_seconds():
    # ceiling 2, 4, 8 ... capped at 60, scaled by 0.5 to 1.0
    assert http.backoff_seconds(0, lambda: 0.0) == 1.0
    assert http.backoff_seconds(1, lambda: 0.0) == 2.0
    assert http.backoff_seconds(2, lambda: 1.0) == 8.0
    assert http.backoff_seconds(10, lambda: 1.0) == 60.0


def test_host_key_and_policies():
    assert http.host_key("https://NOMADS.ncep.noaa.gov/pub/x") == "nomads.ncep.noaa.gov"
    assert http.host_key("data.ecmwf.int") == "data.ecmwf.int"
    p = PoliteSession(states=HostStates()).policy_for("https://nomads.ncep.noaa.gov/pub/data/x.idx")
    assert (p.min_interval_s, p.max_concurrency, p.block_backoff_s) == (5.0, 1, 60.0)
    assert set(p.block_statuses) == {403, 429, 503}
    iem = PoliteSession(states=HostStates()).policy_for("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py")
    assert iem.min_interval_s == 1.0 and iem.max_concurrency == 1
    assert PoliteSession(states=HostStates()).user_agent == config.USER_AGENT == "model-leaderboard/0.1"


def test_group_ranges_known_answers():
    # adjacent (gap 0) and gap exactly RANGE_GAP merge; one byte more does not
    assert [(g.start, g.end, g.members) for g in group_ranges([(0, 99), (100, 199)])] == [(0, 199, (0, 1))]
    assert len(group_ranges([(0, 99), (4196, 4200)])) == 1      # gap 4196 - 99 - 1 = 4096
    assert len(group_ranges([(0, 99), (4197, 4200)])) == 2      # gap 4097
    assert len(group_ranges([(0, 10), (20, 30)], max_span=25)) == 2  # 31 bytes > 25
    assert len(group_ranges([(0, 99), (100, None)])) == 2       # an open end never merges
    g = group_ranges([(500, 599), (0, 99), (50, 149)])
    assert [(x.start, x.end, x.members) for x in g] == [(0, 599, (1, 2, 0))]
    with pytest.raises(ValueError):
        group_ranges([(10, 5)])


def test_slice_group():
    ranges = [(10, 19), (15, 24), (30, None)]
    group = http.RangeGroup(10, None, (0, 1, 2))
    parts = slice_group(group, BODY[10:], ranges)
    assert parts[0] == BODY[10:20] and parts[1] == BODY[15:25] and parts[2] == BODY[30:]


# -- against the local server --------------------------------------------------------------------------


def test_user_agent_is_sent(server):
    url, _ = server
    got = make_session(FakeTime()).get_json(url + "/headers")
    assert got["User-Agent"] == "model-leaderboard/0.1"


def test_byte_range_206_exact(server):
    url, srv = server
    f = make_session(FakeTime()).get(url + "/data", byte_range=(10, 19))
    assert f.status == 206 and f.content == BODY[10:20] and f.byte_range == (10, 19)
    assert srv.last_headers["Range"] == "bytes=10-19" and srv.last_headers["Accept-Encoding"] == "identity"


def test_open_and_past_the_end_ranges(server):
    url, _ = server
    s = make_session(FakeTime())
    assert s.get_bytes(url + "/data", byte_range=(990, None)) == BODY[990:]
    # RFC 9110 14.1.2: an end past the file is cut to the last byte, answered as bytes 900-999/1000
    assert s.get_bytes(url + "/data", byte_range=(900, 5000)) == BODY[900:]


def test_server_ignoring_range_is_an_error(server):
    url, srv = server
    with pytest.raises(RangeError):
        make_session(FakeTime()).get(url + "/ignore-range", byte_range=(0, 9))
    assert srv.counters["/ignore-range"] == 1  # not retried


def test_mismatched_content_range_is_an_error(server):
    url, _ = server
    with pytest.raises(RangeError):
        make_session(FakeTime()).get(url + "/bad-range", byte_range=(0, 99))


def test_short_body_is_retried_then_fails(server):
    url, srv = server
    fake = FakeTime()
    with pytest.raises(HttpError, match="short body"):
        make_session(fake, attempts=2).get(url + "/short", byte_range=(0, 99))
    assert srv.counters["/short"] == 2 and fake.sleeps == [1.0]


def test_retry_after_seconds_is_respected(server):
    url, srv = server
    fake = FakeTime()
    assert make_session(fake).get_text(url + "/flaky") == "ok"
    # backoff 1.0 s, then the rest of the 30 s host cooldown
    assert srv.counters["/flaky"] == 2 and fake.sleeps == [1.0, 29.0]


def test_retry_after_http_date_is_respected(server):
    url, _ = server
    fake = FakeTime()
    assert make_session(fake).get_text(url + "/date-retry") == "ok"
    assert 118.0 <= sum(fake.sleeps) <= 121.0


def test_retry_after_over_the_limit_gives_up_and_blocks_the_host(server):
    url, srv = server
    s = make_session(FakeTime())
    with pytest.raises(GiveUp):
        s.get(url + "/far-retry")
    assert srv.counters["/far-retry"] == 1
    with pytest.raises(GiveUp):
        s.get(url + "/data")
    assert "/data" not in srv.counters  # never sent


def test_block_status_and_backoff_policy(server):
    url, srv = server
    with pytest.raises(HttpError, match="refused"):
        make_session(FakeTime()).get(url + "/forbidden-once")  # 403 is final by default
    srv.counters.clear()
    fake = FakeTime()
    s = make_session(fake, block_statuses=(403, 429, 503), block_backoff_s=60.0)  # the NOMADS rule
    assert s.get_text(url + "/forbidden-once") == "ok"
    assert sum(fake.sleeps) == 60.0 and srv.counters["/forbidden-once"] == 2


def test_server_errors_retry_with_backoff_then_fail(server):
    url, srv = server
    fake = FakeTime()
    with pytest.raises(HttpError) as info:
        make_session(fake, attempts=3).get(url + "/always-500")
    assert info.value.status == 500 and srv.counters["/always-500"] == 3 and fake.sleeps == [1.0, 2.0]


def test_not_found_is_not_retried(server):
    url, srv = server
    s = make_session(FakeTime())
    with pytest.raises(NotFound):
        s.get(url + "/nothing")
    assert srv.counters["/nothing"] == 1
    assert s.exists(url + "/data") is True and s.exists(url + "/nothing") is False


def test_min_interval_between_requests(server):
    url, _ = server
    fake = FakeTime()
    s = make_session(fake, min_interval_s=5.0, max_concurrency=1)
    s.get(url + "/data")
    s.get(url + "/data")
    assert fake.sleeps == [5.0]


def test_size_guard(server):
    url, _ = server
    with pytest.raises(TooLarge):
        make_session(FakeTime()).get(url + "/big", max_bytes=1000)


def test_fetch_ranges_groups_requests(server):
    url, srv = server
    ranges = [(900, 999), (0, 9), (20, 29)]
    s = make_session(FakeTime())
    assert s.fetch_ranges(url + "/data", ranges) == [BODY[900:], BODY[0:10], BODY[20:30]]
    assert srv.counters["/data"] == 1
    assert s.states.requests_by_host()["127.0.0.1"] == 1 and s.states.total_bytes() == 1000
    srv.counters.clear()
    assert s.fetch_ranges(url + "/data", ranges, gap=5, workers=2) == [BODY[900:], BODY[0:10], BODY[20:30]]
    assert srv.counters["/data"] == 3


def test_try_mirrors(server):
    url, _ = server
    s = make_session(FakeTime(), attempts=1)
    used, text = try_mirrors([url + "/nothing", url + "/headers"], s.get_text)
    assert used.endswith("/headers") and "User-Agent" in text
    with pytest.raises(NotFound):
        try_mirrors([url + "/nothing", url + "/gone"], s.get_text)
    with pytest.raises(HttpError) as info:
        try_mirrors([url + "/always-500", url + "/nothing"], s.get_text)
    assert info.value.status == 500
