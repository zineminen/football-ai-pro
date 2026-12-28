"""Authenticated, quota-light API-Football connectivity check.

This endpoint performs exactly one read-only league/season coverage request.
It does not claim that all seven competitions or every optional feed are covered.
"""
from __future__ import annotations

import secrets
import time

from fastapi import APIRouter, Header, HTTPException

from app.config import settings

from app.providers.api_football import ApiFootballAPIError, ApiFootballClient
from app.providers.base import ProviderNotConfigured

router = APIRouter()
_last_check_at = 0.0
CHECK_COOLDOWN_SECONDS = 60
# One well-known senior men's competition; this is a connectivity probe only.
PROBE_LEAGUE_ID = 39
PROBE_SEASON = 2026


@router.get("/v1/providers/api-football/coverage-check")
@router.post("/v1/providers/api-football/coverage-check")
async def api_football_coverage_check(x_collection_token: str | None = Header(default=None)):
    """Verify key + one exact league-season endpoint without spending seven calls."""
    global _last_check_at
    expected_token = settings.sportradar_test_token
    if not expected_token or not x_collection_token or not secrets.compare_digest(x_collection_token, expected_token):
        raise HTTPException(status_code=401, detail={"status": "unauthorized"})

    client = ApiFootballClient()
    if not client.status().configured:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured",
            "message": "API_FOOTBALL_API_KEY is not configured in the server environment.",
        })

    remaining = CHECK_COOLDOWN_SECONDS - (time.monotonic() - _last_check_at)
    if remaining > 0:
        raise HTTPException(status_code=429, headers={"Retry-After": str(int(remaining) + 1)}, detail={
            "status": "cooldown",
            "retry_after_seconds": int(remaining) + 1,
            "message": "API-Football connectivity check is limited to one request per minute.",
        })

    _last_check_at = time.monotonic()
    try:
        result = await client.fetch_league_coverage(PROBE_LEAGUE_ID, PROBE_SEASON)
        return {
            "status": "connected" if result.get("status") == "available" else "authenticated_coverage_unavailable",
            "provider": "api_football",
            "validation_scope": "one authenticated Premier League league-season coverage request",
            "probe": result,
            "all_seven_leagues_verified": False,
            "fixture_collection_enabled": False,
            "note": "Connectivity is not collection. Fixture identity matching and timestamped persistence remain separate gates.",
        }
    except ProviderNotConfigured:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured",
            "message": "API_FOOTBALL_API_KEY is not configured in the server environment.",
        }) from None
    except ApiFootballAPIError as exc:
        plan_restricted = (
            exc.category == "provider_error"
            and "plan" in (exc.diagnostics.get("provider_error_fields") or [])
        )
        category = "plan_restriction" if plan_restricted else exc.category
        code = (
            403 if plan_restricted
            else 504 if exc.category == "timeout"
            else 429 if exc.category == "rate_limit"
            else 502
        )
        headers = {"Retry-After": "60"} if exc.category == "rate_limit" else None
        message = (
            "The configured API-Football plan does not include the requested league-season."
            if plan_restricted else str(exc)
        )
        raise HTTPException(status_code=code, headers=headers, detail={
            "status": "failed",
            "category": category,
            "upstream_status": exc.status_code,
            "message": message,
            "diagnostics": exc.diagnostics,
        }) from None
