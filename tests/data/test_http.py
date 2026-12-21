from __future__ import annotations

import httpx
import pytest

from f1el.data.http import HttpClient, RateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


def test_rate_limiter_respects_per_second_limit() -> None:
    clock = FakeClock()
    rl = RateLimiter([(3, 1.0)], clock=clock, sleep=clock.sleep)
    times = []
    for _ in range(7):
        rl.acquire()
        times.append(clock.t)
    # Any 1 s window contains at most 3 calls.
    for i in range(len(times) - 3):
        assert times[i + 3] - times[i] >= 1.0 - 1e-9
    assert times[:3] == [0.0, 0.0, 0.0]


def test_rate_limiter_combines_second_and_minute_limits() -> None:
    clock = FakeClock()
    rl = RateLimiter([(3, 1.0), (30, 60.0)], clock=clock, sleep=clock.sleep)
    times = []
    for _ in range(31):
        rl.acquire()
        times.append(clock.t)
    assert times[30] - times[0] >= 60.0 - 1e-9
    for i in range(len(times) - 3):
        assert times[i + 3] - times[i] >= 1.0 - 1e-9


def test_rate_limiter_requires_limits() -> None:
    with pytest.raises(ValueError):
        RateLimiter([])


def _client(handler: httpx.MockTransport, clock: FakeClock) -> HttpClient:
    return HttpClient(
        "https://example.test/v1",
        max_per_second=100,
        max_per_minute=1000,
        max_retries=3,
        sleep=clock.sleep,
        transport=handler,
    )


def test_client_retries_on_429_and_honours_retry_after() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, headers={"Retry-After": "7"})
        return httpx.Response(200, json=[{"ok": True}])

    clock = FakeClock()
    client = _client(httpx.MockTransport(handler), clock)
    assert client.get_json("laps", {"session_key": 1}) == [{"ok": True}]
    assert calls["n"] == 3
    assert clock.sleeps.count(7.0) == 2


def test_client_gives_up_after_max_retries() -> None:
    clock = FakeClock()
    client = _client(httpx.MockTransport(lambda r: httpx.Response(503)), clock)
    with pytest.raises(httpx.HTTPStatusError):
        client.get_json("laps")
    assert client.n_requests == 4  # 1 + 3 retries


def test_client_does_not_retry_on_404() -> None:
    clock = FakeClock()
    client = _client(httpx.MockTransport(lambda r: httpx.Response(404)), clock)
    with pytest.raises(httpx.HTTPStatusError):
        client.get_json("laps")
    assert client.n_requests == 1
