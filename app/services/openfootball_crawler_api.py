"""Authenticated internal API for the permissioned OpenFootball crawler."""
from __future__ import annotations

import secrets
from fastapi import APIRouter, Depends, Header, HTTPException
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.services.verified_web_crawler import TARGET_DATASETS, crawl_season, verify_and_release

router = APIRouter()


def _authorize(token: str | None) -> None:
    expected = settings.fap_collection_token
    if not expected:
        raise HTTPException(status_code=503, detail={"status": "not_configured"})
    if not token or not secrets.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail={"status": "unauthorized"})


@router.post("/v1/providers/openfootball/crawl/{league_key}/{season}")
async def crawl_one(
    league_key: str,
    season: str,
    x_collection_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    _authorize(x_collection_token)
    key = league_key.upper()
    if key not in TARGET_DATASETS:
        raise HTTPException(status_code=400, detail={
            "status": "unsupported_league",
            "allowed_leagues": list(TARGET_DATASETS),
        })
    try:
        return await crawl_season(db, key, season)
    except Exception as exc:
        db.rollback()
        if exc.__class__.__name__ == "HTTPStatusError":
            status = getattr(getattr(exc, "response", None), "status_code", None)
            raise HTTPException(status_code=502, detail={
                "status": "source_unavailable",
                "upstream_status": status,
                "league_key": key,
                "season": season,
            }) from None
        if isinstance(exc, ValueError):
            raise HTTPException(status_code=400, detail={"status": "invalid_request", "message": str(exc)}) from None
        raise


@router.post("/v1/providers/openfootball/crawl-all/{season}")
async def crawl_all(
    season: str,
    x_collection_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    """One bounded sequential pass over the nine explicit adult-league datasets."""
    _authorize(x_collection_token)
    results = {}
    for key in TARGET_DATASETS:
        try:
            results[key] = await crawl_season(db, key, season)
        except Exception as exc:
            db.rollback()
            if exc.__class__.__name__ == "HTTPStatusError":
                results[key] = {
                    "status": "source_unavailable",
                    "upstream_status": getattr(getattr(exc, "response", None), "status_code", None),
                }
            elif isinstance(exc, ValueError):
                results[key] = {"status": "invalid_request", "message": str(exc)}
            else:
                results[key] = {"status": "failed", "error_type": type(exc).__name__}
    successful = sum(1 for item in results.values() if item.get("status") == "collected_quarantined")
    return {
        "status": "completed" if successful == len(TARGET_DATASETS) else "partial",
        "leagues_requested": len(TARGET_DATASETS),
        "leagues_collected": successful,
        "records_quarantined": sum(int(item.get("inserted_quarantined", 0)) for item in results.values()),
        "records_released_to_training": 0,
        "results": results,
        "note": "Crawler data is quarantined. A separate independent source must match teams, date and score before release.",
    }


@router.post("/v1/providers/openfootball/verify/{record_id}")
def verify_one(
    record_id: int,
    evidence: dict,
    x_collection_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    _authorize(x_collection_token)
    try:
        return verify_and_release(db, record_id, evidence)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"status": "verification_blocked", "message": str(exc)}) from None
