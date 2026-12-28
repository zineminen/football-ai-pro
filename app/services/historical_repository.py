"""Explicit, idempotent persistence for normalized historical match imports."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any, Iterable

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models_history import HistoricalMatchRecord


def _as_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _fingerprint(result: dict[str, Any]) -> str:
    # Observation timestamps and provider generation timestamps change on each
    # poll even when the match facts are identical. Exclude those volatile
    # fields so re-collecting the same event remains idempotent.
    record = result.get("record") or {}
    stable_record = {
        key: value for key, value in record.items()
        if key not in {"observed_at", "provider_generated_at"}
    }
    # Sportradar schedule generation timestamps are nested in raw_record;
    # exclude them too, otherwise every daily refresh creates duplicate rows.
    raw_record = stable_record.get("raw_record")
    if isinstance(raw_record, dict):
        stable_raw_record = dict(raw_record)
        stable_raw_record.pop("provider_generated_at", None)
        stable_raw_record.pop("generated_at", None)
        stable_record["raw_record"] = stable_raw_record
    encoded = json.dumps(
        {"status": result.get("status"), "reasons": result.get("reasons", []),
         "record": stable_record},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def persist_historical_import(
    db: Session, validation_results: Iterable[dict[str, Any]]
) -> dict[str, int]:
    """Persist accepted and quarantined outcomes as immutable audit rows.

    Repeating the same import is idempotent. A different version of the same
    provider event is retained as another audit row, not silently overwritten.
    """
    inserted = 0
    already_present = 0
    for result in validation_results:
        record = result.get("record") or {}
        fingerprint = _fingerprint(result)
        league_key = record.get("league_key")
        provider_match_id = record.get("provider_match_id")
        existing = db.scalar(select(HistoricalMatchRecord.id).where(
            HistoricalMatchRecord.league_key == league_key,
            HistoricalMatchRecord.provider_match_id == provider_match_id,
            HistoricalMatchRecord.record_fingerprint == fingerprint,
        )) if league_key and provider_match_id else None
        if existing is not None:
            already_present += 1
            continue

        db.add(HistoricalMatchRecord(
            league_key=league_key or "UNKNOWN",
            dataset_key=record.get("dataset_key"),
            provider_match_id=provider_match_id,
            kickoff_utc=_as_datetime(record.get("kickoff_utc")),
            home_team_id=record.get("home_team_id"),
            home_team=record.get("home_team"),
            away_team_id=record.get("away_team_id"),
            away_team=record.get("away_team"),
            home_score=record.get("home_score") if isinstance(record.get("home_score"), int) else None,
            away_score=record.get("away_score") if isinstance(record.get("away_score"), int) else None,
            match_status=record.get("match_status"),
            source=record.get("source") or "unknown",
            evidence_status=record.get("evidence_status") or "unverified",
            validation_status=result.get("status") or "quarantined",
            quarantine_reasons=list(result.get("reasons") or []),
            record_fingerprint=fingerprint,
            raw_record=record,
            observed_at=_as_datetime(record.get("observed_at")) or datetime.now().astimezone(),
        ))
        inserted += 1

    try:
        db.commit()
    except Exception:
        db.rollback()
        raise
    return {"inserted": inserted, "already_present": already_present}
