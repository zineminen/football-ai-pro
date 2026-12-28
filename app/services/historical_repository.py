"""One canonical historical row per match; retain all source evidence in raw_record."""
# Canonical identity upsert is required before any league training.
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Iterable

from sqlalchemy import select, func, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models_history import HistoricalMatchRecord


_EVIDENCE_RANK = {
    "official_confirmed": 4,
    "user_screenshot_confirmed": 3,
    "independently_cross_checked": 2,
    "third_party_pending": 1,
    "unverified": 0,
}


def _timestamp(value: datetime) -> float:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.timestamp()


def _as_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _normalize_team(value: Any) -> str:
    return "".join(char.casefold() for char in str(value or "") if char.isalnum())


def _date_key(value: Any) -> str | None:
    parsed = _as_datetime(value)
    if parsed is not None:
        return parsed.date().isoformat()
    if isinstance(value, str) and len(value) >= 10:
        return value[:10]
    return None


def _canonical_provider_match_id(record: dict[str, Any]) -> str | None:
    existing = record.get("provider_match_id")
    if existing:
        return str(existing)
    league = str(record.get("league_key") or "").strip().lower()
    date = _date_key(record.get("kickoff_utc"))
    home = _normalize_team(record.get("home_team_id") or record.get("home_team"))
    away = _normalize_team(record.get("away_team_id") or record.get("away_team"))
    if not all((league, date, home, away)):
        return None
    return f"{league}:{date}:{home[:40]}:{away[:40]}"[:128]


def _fingerprint(result: dict[str, Any]) -> str:
    record = result.get("record") or {}
    stable_record = {
        key: value for key, value in record.items()
        if key not in {"observed_at", "provider_generated_at"}
    }
    raw_record = stable_record.get("raw_record")
    if isinstance(raw_record, dict):
        stable_raw_record = dict(raw_record)
        stable_raw_record.pop("provider_generated_at", None)
        stable_raw_record.pop("generated_at", None)
        stable_raw_record.pop("source_observations", None)
        stable_record["raw_record"] = stable_raw_record
    encoded = json.dumps(
        {"status": result.get("status"), "reasons": result.get("reasons", []),
         "record": stable_record},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _snapshot_from_row(row: HistoricalMatchRecord) -> dict[str, Any]:
    raw = dict(row.raw_record or {})
    nested = list(raw.pop("source_observations", []) or [])
    fingerprint = row.record_fingerprint or hashlib.sha256(
        json.dumps(raw, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    if not any(item.get("record_fingerprint") == fingerprint for item in nested):
        nested.append({
            "source": row.source,
            "record_fingerprint": fingerprint,
            "observed_at": row.observed_at.isoformat() if row.observed_at else None,
            "raw_record": raw,
        })
    return {"observations": nested, "raw_record": raw}


def _merge_observations(observations: list[dict[str, Any]]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    unique_observations = []
    seen = set()
    source_urls: dict[str, Any] = {}
    source_licenses: dict[str, Any] = {}
    cross_sources = set()
    cross_checks = []
    source_names = set()
    for observation in observations:
        fingerprint = observation.get("record_fingerprint")
        identity = fingerprint or json.dumps(observation, sort_keys=True, default=str)
        if identity in seen:
            continue
        seen.add(identity)
        unique_observations.append(observation)
        source = observation.get("source")
        if source:
            source_names.add(str(source))
        raw = observation.get("raw_record") or {}
        for key, value in raw.items():
            if key in {"source_observations", "source_urls", "source_licenses", "cross_check"}:
                continue
            if key not in merged or merged[key] in (None, "", [], {}):
                merged[key] = value
        source_urls.update(raw.get("source_urls") or {})
        source_licenses.update(raw.get("source_licenses") or {})
        cross = raw.get("cross_check") or {}
        cross_sources.update(cross.get("sources") or [])
        if cross:
            cross_checks.append(cross)
    if source_urls:
        merged["source_urls"] = source_urls
    if source_licenses:
        merged["source_licenses"] = source_licenses
    if cross_sources:
        cross = {"sources": sorted(cross_sources)}
        for key in ("matched", "date_and_home_away_match", "full_time_score_match"):
            values = [item[key] for item in cross_checks if key in item]
            if values:
                cross[key] = all(value is True for value in values)
        cross["secondary_source_count"] = max(
            (int(item.get("secondary_source_count") or 0) for item in cross_checks),
            default=max(0, len(cross_sources) - 1),
        )
        merged["cross_check"] = cross
    merged["merged_source_names"] = sorted(source_names)
    merged["source_observations"] = unique_observations
    return merged


def _row_identity_conflicts(rows: list[HistoricalMatchRecord]) -> dict[str, list[str]]:
    conflicts = {}
    for field in ("home_score", "away_score"):
        values = sorted({str(getattr(row, field)) for row in rows if getattr(row, field) is not None})
        if len(values) > 1:
            conflicts[field] = values
    kickoff_dates = sorted({_date_key(row.kickoff_utc) for row in rows if row.kickoff_utc is not None})
    if len(kickoff_dates) > 1:
        conflicts["kickoff_date"] = kickoff_dates
    for side in ("home", "away"):
        ids = sorted({str(getattr(row, f"{side}_team_id")) for row in rows if getattr(row, f"{side}_team_id")})
        names = {_normalize_team(getattr(row, f"{side}_team")) for row in rows if getattr(row, f"{side}_team")}
        if len(names) > 1 or (not names and len(ids) > 1):
            conflicts[f"{side}_team"] = sorted(names) or ids
    return conflicts


def _ensure_identity_unique_constraint(db: Session) -> None:
    if db.get_bind().dialect.name != "postgresql":
        return
    db.execute(text("SELECT pg_advisory_xact_lock(hashtext('football-ai-pro-historical-match-identity'))"))
    db.execute(text(
        "ALTER TABLE historical_match_records "
        "DROP CONSTRAINT IF EXISTS uq_history_league_event_fingerprint"
    ))
    db.execute(text("""
        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_constraint
                WHERE conname = 'uq_history_league_provider_match'
                  AND conrelid = 'historical_match_records'::regclass
            ) THEN
                ALTER TABLE historical_match_records
                ADD CONSTRAINT uq_history_league_provider_match
                UNIQUE (league_key, provider_match_id);
            END IF;
        END $$;
    """))


def deduplicate_historical_match_records(db: Session) -> dict[str, int]:
    """Merge duplicate identities, preserve source snapshots, and enforce one row per match."""
    duplicate_keys = db.execute(
        select(HistoricalMatchRecord.league_key, HistoricalMatchRecord.provider_match_id)
        .where(HistoricalMatchRecord.provider_match_id.is_not(None))
        .group_by(HistoricalMatchRecord.league_key, HistoricalMatchRecord.provider_match_id)
        .having(func.count() > 1)
    ).all()
    merged_groups = deleted_rows = conflict_groups = 0
    for league_key, provider_match_id in duplicate_keys:
        rows = list(db.scalars(
            select(HistoricalMatchRecord).where(
                HistoricalMatchRecord.league_key == league_key,
                HistoricalMatchRecord.provider_match_id == provider_match_id,
            ).order_by(HistoricalMatchRecord.id)
        ).all())
        if len(rows) < 2:
            continue
        canonical = max(rows, key=lambda row: (
            row.validation_status == "accepted",
            _EVIDENCE_RANK.get(row.evidence_status, 0),
            len(row.raw_record or {}),
            row.observed_at.timestamp() if row.observed_at else 0,
            -row.id,
        ))
        observations = []
        for row in rows:
            observations.extend(_snapshot_from_row(row)["observations"])
        canonical.raw_record = _merge_observations(observations)
        conflicts = _row_identity_conflicts(rows)
        if conflicts:
            conflict_groups += 1
            canonical.validation_status = "quarantined"
            canonical.raw_record["duplicate_identity_conflicts"] = conflicts
        elif any(row.validation_status == "accepted" for row in rows):
            canonical.validation_status = "accepted"
        canonical.quarantine_reasons = sorted({
            reason for row in rows for reason in (row.quarantine_reasons or [])
        } | ({"duplicate_identity_conflict"} if conflicts else set()))
        canonical.evidence_status = max(
            (row.evidence_status for row in rows),
            key=lambda value: _EVIDENCE_RANK.get(value, 0),
        )
        canonical.observed_at = max(
            (row.observed_at for row in rows if row.observed_at is not None),
            default=canonical.observed_at,
        )
        for field in (
            "dataset_key", "kickoff_utc", "home_team_id", "home_team",
            "away_team_id", "away_team", "home_score", "away_score", "match_status",
        ):
            if getattr(canonical, field) is None:
                value = next((getattr(row, field) for row in rows if getattr(row, field) is not None), None)
                setattr(canonical, field, value)
        sources = canonical.raw_record.get("merged_source_names") or []
        canonical.source = "multi_source_merged" if len(sources) > 1 else canonical.source
        for row in rows:
            if row.id != canonical.id:
                db.delete(row)
                deleted_rows += 1
        merged_groups += 1
    db.flush()
    _ensure_identity_unique_constraint(db)
    return {
        "duplicate_groups_merged": merged_groups,
        "duplicate_rows_removed": deleted_rows,
        "conflict_groups_quarantined": conflict_groups,
    }


def _incoming_observation(record: dict[str, Any], fingerprint: str) -> dict[str, Any]:
    raw = dict(record.get("raw_record") or {})
    raw.pop("source_observations", None)
    observed = _as_datetime(record.get("observed_at"))
    return {
        "source": record.get("source") or "unknown",
        "record_fingerprint": fingerprint,
        "observed_at": observed.isoformat() if observed else None,
        "raw_record": raw,
    }


def _merge_existing_record(
    existing: HistoricalMatchRecord,
    result: dict[str, Any],
    record: dict[str, Any],
    fingerprint: str,
) -> bool:
    incoming_raw = dict(record.get("raw_record") or {})
    current_raw = dict(existing.raw_record or {})
    existing_snapshot = _snapshot_from_row(existing)["observations"]
    incoming_snapshot = _incoming_observation(record, fingerprint)
    observations = existing_snapshot + [incoming_snapshot]
    merged_raw = _merge_observations(observations)
    added = len(merged_raw.get("source_observations", [])) > len(existing_snapshot)
    existing.raw_record = merged_raw

    conflicts = _row_identity_conflicts([existing])
    incoming_values = {
        "kickoff_utc": _as_datetime(record.get("kickoff_utc")),
        "home_score": record.get("home_score") if isinstance(record.get("home_score"), int) else None,
        "away_score": record.get("away_score") if isinstance(record.get("away_score"), int) else None,
        "home_team_id": record.get("home_team_id"),
        "home_team": record.get("home_team"),
        "away_team_id": record.get("away_team_id"),
        "away_team": record.get("away_team"),
        "match_status": record.get("match_status"),
    }
    for field, value in incoming_values.items():
        current = getattr(existing, field)
        if current is not None and value is not None:
            if field == "kickoff_utc":
                mismatch = _date_key(current) != _date_key(value)
            elif field in {"home_team", "away_team"}:
                mismatch = _normalize_team(current) != _normalize_team(value)
            elif field in {"home_team_id", "away_team_id"}:
                side = "home" if field.startswith("home") else "away"
                current_name = record.get(f"{side}_team")
                existing_name = getattr(existing, f"{side}_team")
                mismatch = (
                    current != value
                    and _normalize_team(existing_name) != _normalize_team(current_name)
                )
            else:
                mismatch = current != value
            if mismatch:
                conflicts[field] = sorted({str(current), str(value)})
        elif current is None and value is not None:
            setattr(existing, field, value)
    if conflicts:
        existing.validation_status = "quarantined"
        existing.quarantine_reasons = sorted(
            set(existing.quarantine_reasons or [])
            | set(result.get("reasons") or [])
            | {"duplicate_identity_conflict"}
        )
        existing.raw_record["duplicate_identity_conflicts"] = conflicts
    elif (existing.validation_status != "accepted" and result.get("status") == "accepted"
        and not existing.raw_record.get("duplicate_identity_conflicts")):
        existing.validation_status = "accepted"
        existing.quarantine_reasons = []
    if record.get("dataset_key") and not existing.dataset_key:
        existing.dataset_key = record.get("dataset_key")
    if record.get("match_status") == "closed":
        existing.match_status = "closed"
    elif not existing.match_status and record.get("match_status"):
        existing.match_status = record.get("match_status")
    incoming_evidence = record.get("evidence_status") or "unverified"
    if _EVIDENCE_RANK.get(incoming_evidence, 0) > _EVIDENCE_RANK.get(existing.evidence_status, 0):
        existing.evidence_status = incoming_evidence
    if added and existing.source != record.get("source"):
        existing.source = "multi_source_merged"
    observed = _as_datetime(record.get("observed_at"))
    if observed and (existing.observed_at is None or _timestamp(observed) > _timestamp(existing.observed_at)):
        existing.observed_at = observed
    if added:
        existing.record_fingerprint = fingerprint
    return added


def persist_historical_import(
    db: Session, validation_results: Iterable[dict[str, Any]], _retry: bool = True
) -> dict[str, int]:
    """Upsert one row per canonical match; merge new source evidence instead of duplicating matches."""
    results = list(validation_results)
    if not results:
        return {"inserted": 0, "already_present": 0}
    try:
        deduplication = deduplicate_historical_match_records(db)
        prepared = []
        ids_by_league: dict[str, set[str]] = defaultdict(set)
        for result in results:
            record = dict(result.get("record") or {})
            league_key = str(record.get("league_key") or "UNKNOWN")
            provider_match_id = _canonical_provider_match_id(record)
            if provider_match_id:
                record["provider_match_id"] = provider_match_id
                ids_by_league[league_key].add(provider_match_id)
            prepared.append((result, record, _fingerprint({**result, "record": record}), league_key, provider_match_id))

        existing_by_identity = {}
        for league_key, provider_ids in ids_by_league.items():
            if not provider_ids:
                continue
            rows = db.scalars(select(HistoricalMatchRecord).where(
                HistoricalMatchRecord.league_key == league_key,
                HistoricalMatchRecord.provider_match_id.in_(list(provider_ids)),
            )).all()
            for row in rows:
                existing_by_identity[(league_key, row.provider_match_id)] = row

        inserted = already_present = 0
        for result, record, fingerprint, league_key, provider_match_id in prepared:
            existing = existing_by_identity.get((league_key, provider_match_id)) if provider_match_id else None
            if existing is not None:
                _merge_existing_record(existing, result, record, fingerprint)
                already_present += 1
                continue
            row = HistoricalMatchRecord(
                league_key=league_key,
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
                raw_record=dict(record.get("raw_record") or {}),
                observed_at=_as_datetime(record.get("observed_at")) or datetime.now().astimezone(),
            )
            db.add(row)
            if provider_match_id:
                existing_by_identity[(league_key, provider_match_id)] = row
            inserted += 1
        db.commit()
        return {"inserted": inserted, "already_present": already_present, "deduplication": deduplication}
    except IntegrityError:
        db.rollback()
        if _retry:
            return persist_historical_import(db, results, _retry=False)
        raise
    except Exception:
        db.rollback()
        raise
