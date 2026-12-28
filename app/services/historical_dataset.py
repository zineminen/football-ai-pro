"""Strict normalization gate for verified historical match records.

This module does not fetch provider data or write to the database. It accepts
only already-normalized records and keeps every league in its own dataset.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable

from app.leagues import get_league

COMPLETED_STATUSES = {"closed", "ended", "finished"}
ACCEPTED_EVIDENCE = {"official_confirmed", "user_screenshot_confirmed", "independently_cross_checked"}
ADULT_AGE_CATEGORIES = {"adult", "senior"}


def _parse_aware_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def validate_historical_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return an accepted normalized row or a quarantined row with reasons."""
    reasons: list[str] = []
    league_key = str(record.get("league_key") or "").upper()
    league = get_league(league_key)
    if league is None:
        reasons.append("unsupported_league")
    provider_match_id = record.get("provider_match_id")
    if not isinstance(provider_match_id, str) or not provider_match_id.strip():
        reasons.append("missing_provider_match_id")

    if record.get("is_adult_competition") is not True:
        reasons.append("not_confirmed_adult_competition")
    if str(record.get("gender") or "").lower() != "male":
        reasons.append("not_confirmed_male_competition")
    if str(record.get("age_category") or "").lower() not in ADULT_AGE_CATEGORIES:
        reasons.append("age_category_not_confirmed_adult")

    status = str(record.get("match_status") or "").lower()
    if status not in COMPLETED_STATUSES:
        reasons.append("match_not_confirmed_completed")

    home_id, away_id = record.get("home_team_id"), record.get("away_team_id")
    home_name, away_name = record.get("home_team"), record.get("away_team")
    if not all(isinstance(x, str) and x.strip() for x in (home_id, away_id, home_name, away_name)):
        reasons.append("missing_team_identity")
    elif home_id == away_id:
        reasons.append("home_away_team_identity_conflict")

    home_goals, away_goals = record.get("home_score"), record.get("away_score")
    for field, value in (("home_score", home_goals), ("away_score", away_goals)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            reasons.append(f"invalid_{field}")

    source = record.get("source")
    if not isinstance(source, str) or not source.strip():
        reasons.append("missing_source")
    evidence = str(record.get("evidence_status") or "").lower()
    if evidence not in ACCEPTED_EVIDENCE:
        reasons.append("result_evidence_not_verified")

    kickoff = _parse_aware_datetime(record.get("kickoff_utc"))
    observed = _parse_aware_datetime(record.get("observed_at"))
    if kickoff is None:
        reasons.append("invalid_or_timezone_naive_kickoff")
    if observed is None:
        reasons.append("invalid_or_timezone_naive_observed_at")

    normalized = {
        "league_key": league_key if league else None,
        "dataset_key": league["dataset"] if league else None,
        "provider_match_id": provider_match_id.strip() if isinstance(provider_match_id, str) else None,
        "kickoff_utc": kickoff.isoformat() if kickoff else None,
        "home_team_id": home_id,
        "home_team": home_name,
        "away_team_id": away_id,
        "away_team": away_name,
        "home_score": home_goals,
        "away_score": away_goals,
        "match_status": status or None,
        "source": source.strip() if isinstance(source, str) else None,
        "evidence_status": evidence or None,
        "observed_at": observed.isoformat() if observed else None,
        "raw_record": record.get("raw_record") if isinstance(record.get("raw_record"), dict) else {},
    }
    return {
        "status": "accepted" if not reasons else "quarantined",
        "reasons": reasons,
        "record": normalized,
    }


def validate_historical_batch(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate rows; quarantine conflicting IDs and collapse exact duplicates."""
    results = [validate_historical_record(row) for row in records]
    groups: dict[tuple[str | None, str | None], list[int]] = {}
    for index, result in enumerate(results):
        row = result["record"]
        if result["status"] == "accepted":
            key = (row["league_key"], row["provider_match_id"])
            groups.setdefault(key, []).append(index)

    for indices in groups.values():
        if len(indices) < 2:
            continue
        signatures = {
            (
                results[i]["record"]["home_team_id"],
                results[i]["record"]["away_team_id"],
                results[i]["record"]["home_score"],
                results[i]["record"]["away_score"],
                results[i]["record"]["kickoff_utc"],
            )
            for i in indices
        }
        if len(signatures) > 1:
            for i in indices:
                results[i]["status"] = "quarantined"
                results[i]["reasons"].append("conflicting_duplicate_match_records")
        else:
            for i in indices[1:]:
                results[i]["status"] = "quarantined"
                results[i]["reasons"].append("duplicate_match_record")
    return results
