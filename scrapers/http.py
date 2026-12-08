"""Polite async HTTP client with per-host rate limiting, timeouts, bounded retries, and Retry-After support."""

from __future__ import annotations

import asyncio
import email.utils
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx


TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


@dataclass
class HttpFetchResult:
    url: str
    final_url: str
    status_code: int | None
    text: str = ""
    json_data: Any = None
    error: str = ""
    attempts: int = 0
    blocked: bool = False


def parse_retry_after(header_value: str | None, max_wait: float = 15.0) -> float:
    """Parse HTTP Retry-After header (seconds or HTTP-date) bounded safely by *max_wait*."""
    if not header_value:
        return 1.0
    val = header_value.strip()
    try:
        secs = float(val)
        return max(0.1, min(secs, max_wait))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(val)
        delta = dt.timestamp() - time.time()
        return max(0.1, min(delta, max_wait))
    except (TypeError, ValueError):
        return 1.0


class PoliteHttpClient:
    """Async HTTP wrapper enforcing identifying User-Agent, per-host pacing, and bounded retries."""

    def __init__(
        self,
        user_agent: str,
        timeout_seconds: float = 12.0,
        max_retries: int = 2,
        min_interval_per_host: float = 0.6,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.user_agent = user_agent
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.min_interval_per_host = min_interval_per_host
        self._host_locks: dict[str, asyncio.Lock] = {}
        self._host_last_req: dict[str, float] = {}
        self._client = httpx.AsyncClient(
            timeout=timeout_seconds,
            follow_redirects=True,
            transport=transport,
            headers={
                "User-Agent": user_agent,
                "Accept-Language": "fr-CA,fr;q=0.9,en-CA;q=0.8",
            },
        )

    async def __aenter__(self) -> "PoliteHttpClient":
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _pace_host(self, url: str) -> None:
        host = urlparse(url).netloc.lower()
        lock = self._host_locks.setdefault(host, asyncio.Lock())
        async with lock:
            last = self._host_last_req.get(host, 0.0)
            now = time.monotonic()
            wait = self.min_interval_per_host - (now - last)
            if wait > 0:
                await asyncio.sleep(wait)
            self._host_last_req[host] = time.monotonic()

    async def get(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        expect_json: bool = False,
    ) -> HttpFetchResult:
        last_err = ""
        attempts = 0
        for attempt in range(self.max_retries + 1):
            attempts = attempt + 1
            await self._pace_host(url)
            try:
                resp = await self._client.get(url, params=params, headers=headers)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    await asyncio.sleep(min(0.5 * (2**attempt), 4.0))
                    continue
                return HttpFetchResult(
                    url=url,
                    final_url=url,
                    status_code=None,
                    error=last_err,
                    attempts=attempts,
                )

            if resp.status_code in TRANSIENT_STATUS_CODES and attempt < self.max_retries:
                wait_s = (
                    parse_retry_after(resp.headers.get("Retry-After"))
                    if resp.status_code == 429
                    else min(0.5 * (2**attempt), 4.0)
                )
                await asyncio.sleep(wait_s)
                continue

            blocked = resp.status_code in (401, 403) or (
                "just a moment" in resp.text[:400].lower() and resp.status_code != 200
            )
            if resp.status_code >= 400:
                return HttpFetchResult(
                    url=str(resp.url),
                    final_url=str(resp.url),
                    status_code=resp.status_code,
                    text=resp.text[:1000],
                    error=f"HTTP {resp.status_code}",
                    attempts=attempts,
                    blocked=blocked,
                )

            if expect_json:
                try:
                    parsed = resp.json()
                except ValueError as exc:
                    return HttpFetchResult(
                        url=str(resp.url),
                        final_url=str(resp.url),
                        status_code=resp.status_code,
                        text=resp.text[:1000],
                        error=f"Invalid JSON: {exc}",
                        attempts=attempts,
                    )
                return HttpFetchResult(
                    url=str(resp.url),
                    final_url=str(resp.url),
                    status_code=resp.status_code,
                    text=resp.text,
                    json_data=parsed,
                    attempts=attempts,
                )

            return HttpFetchResult(
                url=str(resp.url),
                final_url=str(resp.url),
                status_code=resp.status_code,
                text=resp.text,
                attempts=attempts,
            )

        return HttpFetchResult(url=url, final_url=url, status_code=None, error=last_err or "Unknown HTTP error", attempts=attempts)
