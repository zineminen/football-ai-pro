"""Authenticated, quota-light API-Football connectivity checks.

Each endpoint performs exactly one read-only league/season coverage request.
Coverage checks do not collect fixtures or activate model training.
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
_last_primeira_check_at = 0.0
CHECK_COOLDOWN_SECONDS = 60
# Existing diagnostic probe; retained for backwards compatibility.
PROBE_LEAGUE_ID = 39
PROBE_SEASON = 2026
# API-Football public coverage catalogue identifies Primeira Liga as league 266.
# 2024 is selected as a likely free-tier historical season (verify against account).
PRIMEIRA_LIGA_ID = 266
PRIMEIRA_LIGA_PROBE_SEASON = 2024


def _authorize(x_collection_token: str | None) -> None:
    expected_token = settings.sportradar_test_token
    if not expected_token or not x_collection_token or not secrets.compare_digest(x_collection_token, expected_token):
        raise HTTPException(status_code=401, detail={"status": "unauthorized"})


def _check_configured(client: ApiFootballClient) -> None:
    if not client.status().configured:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured",
            "message": "API_FOOTBALL_API_KEY is not configured in the server environment.",
        })


def _check_cooldown(last_at: float, label: str) -> None:
    remaining = CHECK_COOLDOWN_SECONDS - (time.monotonic() - last_at)
    if remaining > 0:
        raise HTTPException(status_code=429, headers={"Retry-After": str(int(remaining) + 1)}, detail={
            "status": "cooldown",
            "retry_after_seconds": int(remaining) + 1,
            "message": f"{label} is limited to one request per minute.",
        })


def _raise_provider_error(exc: ApiFootballAPIError) -> None:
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


@router.get("/v1/providers/api-football/coverage-check")
@router.post("/v1/providers/api-football/coverage-check")
async def api_football_coverage_check(x_collection_token: str | None = Header(default=None)):
    """Verify key + one exact EPL league-season endpoint without spending seven calls."""
    global _last_check_at
    _authorize(x_collection_token)
    client = ApiFootballClient()
    _check_configured(client)
    _check_cooldown(_last_check_at, "API-Football connectivity check")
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
        _raise_provider_error(exc)


@router.get("/v1/providers/api-football/primeira-liga-coverage-check")
@router.post("/v1/providers/api-football/primeira-liga-coverage-check")
async def api_football_primeira_liga_coverage_check(x_collection_token: str | None = Header(default=None)):
    """One-call, read-only Portugal Primeira Liga senior competition/season probe."""
    global _last_primeira_check_at
    _authorize(x_collection_token)
    client = ApiFootballClient()
    _check_configured(client)
    _check_cooldown(_last_primeira_check_at, "Primeira Liga coverage check")
    _last_primeira_check_at = time.monotonic()
    try:
        result = await client.fetch_league_coverage(PRIMEIRA_LIGA_ID, PRIMEIRA_LIGA_PROBE_SEASON)
        return {
            "status": "connected" if result.get("status") == "available" else "authenticated_coverage_unavailable",
            "provider": "api_football",
            "validation_scope": "one authenticated Portugal Primeira Liga 2024 league-season coverage request",
            "competition_identity_expected": {
                "league_id": PRIMEIRA_LIGA_ID,
                "country": "Portugal",
                "name": "Primeira Liga",
                "season": PRIMEIRA_LIGA_PROBE_SEASON,
                "gender": "men",
            },
            "probe": result,
            "fixture_collection_enabled": False,
            "note": "This is a read-only coverage check. No fixtures are collected or written; competition identity and fixture data require separate validation.",
        }
    except ProviderNotConfigured:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured",
            "message": "API_FOOTBALL_API_KEY is not configured in the server environment.",
        }) from None
    except ApiFootballAPIError as exc:
        _raise_provider_error(exc)
