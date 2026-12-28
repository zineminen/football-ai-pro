"""Idempotent import API for cross-checked public EFL Championship history."""
from __future__ import annotations
import secrets
from collections import Counter
from fastapi import APIRouter, Header, HTTPException
from app.config import settings
from app.database import SessionLocal
from app.services.historical_dataset import validate_historical_batch
from app.services.historical_repository import persist_historical_import

router = APIRouter()

@router.get("/v1/history/public-import/efl-championship/health")
def public_efl_history_health():
    return {"status": "ready", "league_key": "EFL_CHAMPIONSHIP", "dataset_key": "efl_championship"}

@router.post("/v1/history/public-import/efl-championship")
def import_public_efl_history(
    payload: dict,
    x_collection_token: str | None = Header(default=None),
):
    expected = settings.fap_collection_token
    if not expected or not x_collection_token or not secrets.compare_digest(x_collection_token, expected):
        raise HTTPException(status_code=401, detail={"status": "unauthorized"})
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list) or not records or len(records) > 400:
        raise HTTPException(status_code=400, detail={"status": "invalid_batch_size", "max_records": 400})
    for row in records:
        raw = row.get("raw_record") if isinstance(row.get("raw_record"), dict) else {}
        cross = raw.get("cross_check") if isinstance(raw.get("cross_check"), dict) else {}
        urls = raw.get("source_urls") if isinstance(raw.get("source_urls"), dict) else {}
        if (
            str(row.get("league_key") or "").upper() != "EFL_CHAMPIONSHIP"
            or row.get("evidence_status") != "independently_cross_checked"
            or raw.get("tier") != 2 or raw.get("expunged") != 0
            or raw.get("kickoff_precision") != "date_only"
            or cross.get("matched") is not True
            or cross.get("date_and_home_away_match") is not True
            or cross.get("home_score_match") is not True
            or cross.get("away_score_match") is not True
            or not str(urls.get("primary") or "").startswith("https://raw.githubusercontent.com/seanelvidge/")
            or not str(urls.get("secondary") or "").startswith("https://raw.githubusercontent.com/openfootball/england/")
        ):
            raise HTTPException(status_code=400, detail={"status": "source_or_cross_check_gate_failed"})
    outcomes = validate_historical_batch(records)
    counts = Counter(item["status"] for item in outcomes)
    with SessionLocal() as db:
        persisted = persist_historical_import(db, outcomes)
    return {
        "status": "imported",
        "league_key": "EFL_CHAMPIONSHIP",
        "dataset_key": "efl_championship",
        "accepted": counts.get("accepted", 0),
        "quarantined": counts.get("quarantined", 0),
        "persistence": persisted,
        "reasons": dict(Counter(reason for item in outcomes for reason in item.get("reasons", []))),
    }
