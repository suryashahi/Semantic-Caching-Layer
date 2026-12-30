"""Shared API security helpers (rate limiting and optional admin token auth)."""

from __future__ import annotations

import hmac
import threading
import time
from collections import deque

from fastapi import HTTPException, Request

_rl_lock = threading.Lock()
_rl_buckets: dict[str, deque[float]] = {}


def check_rate_limit(request: Request) -> None:
    """Enforce lightweight in-memory per-IP rate limiting when enabled."""
    settings = getattr(request.app.state, "settings", None)
    limit = getattr(settings, "rate_limit_per_min", 0) if settings else 0
    if limit <= 0:
        return

    forwarded = request.headers.get("x-forwarded-for", "")
    client_ip = (
        forwarded.split(",")[0].strip()
        if forwarded
        else (request.client.host if request.client else "unknown")
    )
    now = time.monotonic()
    cutoff = now - 60.0
    with _rl_lock:
        bucket = _rl_buckets.setdefault(client_ip, deque())
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({limit} requests/minute). Please wait a moment.",
                headers={"Retry-After": "60"},
            )
        bucket.append(now)


def reset_rate_limiter() -> None:
    """Clear in-memory rate-limit buckets (useful in tests)."""
    with _rl_lock:
        _rl_buckets.clear()


def require_admin_token(request: Request) -> None:
    """Protect mutating admin routes when ADMIN_TOKEN is configured."""
    settings = getattr(request.app.state, "settings", None)
    expected = (getattr(settings, "admin_token", "") or "").strip() if settings else ""
    if not expected:
        return
    provided = request.headers.get("x-admin-token", "").strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=403,
            detail="Forbidden: missing or invalid X-Admin-Token header.",
        )
