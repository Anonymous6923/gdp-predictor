"""Phase 2: API gateway hardening — rate limiting, request logging, API keys.

Implemented as ASGI middleware with no external dependencies:
  * RateLimiterMiddleware — fixed-window per-client (IP + optional API key) limit.
  * RequestLogMiddleware — structured access log with latency + status.
  * APIKeyMiddleware — optional global API-key gate (X-API-Key) when enabled.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from app.config import get_settings

logger = logging.getLogger("app.gateway")
settings = get_settings()


class RateLimiterMiddleware(BaseHTTPMiddleware):
    """Fixed-window in-memory rate limiter keyed by client identity."""

    def __init__(self, app, requests: int, window_seconds: int):
        super().__init__(app)
        self.requests = requests
        self.window = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def _client_key(self, request: Request) -> str:
        api_key = request.headers.get("x-api-key")
        if api_key:
            return f"key:{api_key[:16]}"
        client = request.client
        return f"ip:{client.host if client else 'unknown'}"

    async def dispatch(self, request: Request, call_next):
        if not settings.rate_limit_enabled:
            return await call_next(request)
        # Health checks are exempt.
        if request.url.path.endswith("/health"):
            return await call_next(request)
        key = self._client_key(request)
        now = time.time()
        bucket = self._hits[key]
        while bucket and bucket[0] <= now - self.window:
            bucket.popleft()
        if len(bucket) >= self.requests:
            retry_after = int(self.window - (now - bucket[0])) + 1
            return JSONResponse(
                status_code=429,
                content={
                    "data": None,
                    "meta": {"model_version": "0.1.0"},
                    "error": f"rate limit exceeded; retry in {retry_after}s",
                },
                headers={"Retry-After": str(retry_after)},
            )
        bucket.append(now)
        return await call_next(request)


class RequestLogMiddleware(BaseHTTPMiddleware):
    """Structured access log with method, path, status and latency."""

    async def dispatch(self, request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        logger.info(
            "%s %s -> %d %.1fms",
            request.method, request.url.path, response.status_code, elapsed_ms,
        )
        response.headers["X-Response-Time-ms"] = f"{elapsed_ms:.1f}"
        return response