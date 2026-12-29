"""Idempotent import API for cross-checked public EFL Championship history."""
from __future__ import annotations
import secrets
from collections import Counter
from fastapi import APIRouter, Header, HTTPException
from app.config import settings
from app.database import SessionLocal
from app.services.historical_dataset import validate_historical_batch
from app.services.historical_repository import deduplicate_historical_match_records, persist_historical_import
from app.services.resource_gate import HEAVY_OPERATION_LOCK

router = APIRouter()
PERSIST_CHUNK_SIZE = 50


def is_allowed_efl_source_urls(urls: dict) -> bool:
    primary = str(urls.get("primary") or "")
    secondary_candidates = [
        str(urls.get("secondary") or ""),
        str(urls.get("openfootball") or ""),
        str(urls.get("matchdaynightly") or ""),
    ]
    allowed_secondary = (
        "https://raw.githubusercontent.com/openfootball/england/",
        "https://raw.githubusercontent.com/nightlydata-official/english-football-analytics-open-data/",
    )
    secondary = [url for url in secondary_candidates if url]
    return (
        primary.startswith("https://raw.githubusercontent.com/seanelvidge/")
        and bool(secondary)
        and all(url.startswith(allowed_secondary) for url in secondary)
    )


@router.get("/v1/history/public-import/efl-championship/health")
def public_efl_history_health():
    return {
        "status": "ready",
        "league_key": "EFL_CHAMPIONSHIP",
        "dataset_key": "efl_championship",
        "source_gate_version": "efl-public-source-gate-3",
        "identity_merge_version": "canonical-match-upsert-1",
        "accepted_secondary_sources": ["openfootball", "matchdaynightly"],
    }


@router.post("/v1/history/dedupe")
def deduplicate_history_records(
    x_collection_token: str | None = Header(default=None),
):
    """Merge duplicate canonical match rows before training or importing."""
    expected = settings.fap_collection_token
    if not expected or not x_collection_token or not secrets.compare_digest(x_collection_token, expected):
        raise HTTPException(status_code=401, detail={"status": "unauthorized"})
    with HEAVY_OPERATION_LOCK:
        with SessionLocal() as db:
            result = deduplicate_historical_match_records(db)
            db.commit()
    return {"status": "deduplicated", **result}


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
            or int(cross.get("secondary_source_count", 0) or 0) < 1
            or not is_allowed_efl_source_urls(urls)
        ):
            raise HTTPException(status_code=400, detail={"status": "source_or_cross_check_gate_failed"})

    # Share the same process-local memory gate as model training and full-league
    # crawling. Without this, 400-record imports can overlap a crawler/trainer on
    # the 512 MiB Render instance and trigger repeated OOM restarts.
    with HEAVY_OPERATION_LOCK:
        outcomes = validate_historical_batch(records)
        counts = Counter(item["status"] for item in outcomes)
        persistence = {
            "inserted": 0,
            "already_present": 0,
            "deduplication": {
                "duplicate_groups_merged": 0,
                "duplicate_rows_removed": 0,
                "conflict_groups_quarantined": 0,
            },
        }
        for start in range(0, len(outcomes), PERSIST_CHUNK_SIZE):
            chunk = outcomes[start:start + PERSIST_CHUNK_SIZE]
            with SessionLocal() as db:
                persisted = persist_historical_import(db, chunk)
            persistence["inserted"] += int(persisted.get("inserted", 0) or 0)
            persistence["already_present"] += int(persisted.get("already_present", 0) or 0)
            dedupe = persisted.get("deduplication") or {}
            for key in persistence["deduplication"]:
                persistence["deduplication"][key] += int(dedupe.get(key, 0) or 0)

        return {
            "status": "imported",
            "league_key": "EFL_CHAMPIONSHIP",
            "dataset_key": "efl_championship",
            "accepted": counts.get("accepted", 0),
            "quarantined": counts.get("quarantined", 0),
            "persistence": persistence,
            "reasons": dict(Counter(reason for item in outcomes for reason in item.get("reasons", []))),
        }    return {
        "status": "imported",
        "league_key": "EFL_CHAMPIONSHIP",
        "dataset_key": "efl_championship",
        "accepted": counts.get("accepted", 0),
        "quarantined": counts.get("quarantined", 0),
        "persistence": persistence,
        "reasons": dict(Counter(reason for item in outcomes for reason in item.get("reasons", []))),
    }
