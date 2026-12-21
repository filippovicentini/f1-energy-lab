"""Polite HTTP client: sliding-window rate limits plus retries with backoff."""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import httpx

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}


class RateLimiter:
    """Enforce several "at most N calls per window" limits at once.

    ``limits`` is a list of ``(max_calls, window_s)``. ``clock`` and ``sleep`` are
    injectable so the limiter can be tested without waiting.
    """

    def __init__(
        self,
        limits: list[tuple[int, float]],
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not limits:
            raise ValueError("at least one limit is required")
        self.limits = limits
        self.clock = clock
        self.sleep = sleep
        self._calls: deque[float] = deque()
        self._max_window = max(w for _, w in limits)

    def _wait_time(self, now: float) -> float:
        while self._calls and now - self._calls[0] >= self._max_window:
            self._calls.popleft()
        wait = 0.0
        for max_calls, window in self.limits:
            recent = [t for t in self._calls if now - t < window]
            if len(recent) >= max_calls:
                # Wait until the oldest call in this window leaves it.
                wait = max(wait, recent[-max_calls] + window - now)
        return wait

    def acquire(self) -> None:
        while True:
            now = self.clock()
            wait = self._wait_time(now)
            if wait <= 0:
                self._calls.append(now)
                return
            self.sleep(wait)


class HttpClient:
    """GET JSON with rate limiting and retries on 429/5xx/network errors."""

    def __init__(
        self,
        base_url: str,
        max_per_second: int,
        max_per_minute: int,
        timeout_s: float = 60,
        max_retries: int = 6,
        sleep: Callable[[float], None] = time.sleep,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.sleep = sleep
        self.limiter = RateLimiter([(max_per_second, 1.0), (max_per_minute, 60.0)], sleep=sleep)
        self.client = httpx.Client(
            timeout=timeout_s,
            transport=transport,
            headers={"User-Agent": "f1-energy-lab (research; non-commercial)"},
        )
        self.n_requests = 0

    def get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        url = f"{self.base_url}/{path.lstrip('/')}"
        for attempt in range(self.max_retries + 1):
            self.limiter.acquire()
            self.n_requests += 1
            try:
                resp = self.client.get(url, params=params)
            except httpx.TransportError as exc:
                if attempt == self.max_retries:
                    raise
                delay = min(2**attempt, 60)
                log.warning("network error on %s (%s); retry in %ss", url, exc, delay)
                self.sleep(delay)
                continue
            if resp.status_code in RETRY_STATUS and attempt < self.max_retries:
                delay = _retry_after(resp) or min(2**attempt * 2, 120)
                log.warning("HTTP %s on %s; retry in %.0fs", resp.status_code, url, delay)
                self.sleep(delay)
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError("unreachable")  # pragma: no cover

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> HttpClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _retry_after(resp: httpx.Response) -> float | None:
    value = resp.headers.get("Retry-After")
    if value is None:
        return None
    try:
        return max(float(value), 0.0)
    except ValueError:
        return None
