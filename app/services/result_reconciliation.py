"""Strict extraction of official, completed football results from Sportradar schedules."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

FINAL_STATUSES = {"closed", "ended", "finished"}
ALLOWED_LEAGUES = {"EPL", "EFL_CHAMPIONSHIP"}


def _parse_utc(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def extract_official_results(
    league_key: str,
    season_id: str,
    schedule: dict[str, Any],
    *,
    expected_competition_id: str | None = None,
    observed_at: datetime | None = None,
) -> dict[str, Any]:
    """Accept only final, score-complete adult-league events with stable provider identities.

    This helper does not mutate the database. Callers must still check for prior
    provider-event records and quarantine any conflicting score revisions.
    """
    key = str(league_key or "").upper()
    if key not in ALLOWED_LEAGUES:
        raise ValueError("Unsupported adult league.")
    if not isinstance(season_id, str) or not season_id.startswith("sr:season:"):
        raise ValueError("Invalid Sportradar season ID.")
    if expected_competition_id is not None and (
        not isinstance(expected_competition_id, str)
        or not expected_competition_id.startswith("sr:competition:")
    ):
        raise ValueError("Invalid expected Sportradar competition ID.")
    if isinstance(schedule, dict) and schedule.get("season_id") not in (None, season_id):
        raise ValueError("Schedule season ID does not match the requested season.")
    rows = schedule.get("matches") if isinstance(schedule, dict) else None
    if not isinstance(rows, list):
        raise ValueError("Malformed schedule: matches must be a list.")

    observed = observed_at or datetime.now(timezone.utc)
    if observed.tzinfo is None or observed.utcoffset() is None:
        raise ValueError("observed_at must be timezone-aware.")

    accepted: list[dict[str, Any]] = []
    excluded: dict[str, int] = {}
    seen: dict[str, tuple[int, int]] = {}
    conflicts: list[dict[str, Any]] = []

    def exclude(reason: str) -> None:
        excluded[reason] = excluded.get(reason, 0) + 1

    for row in rows:
        if not isinstance(row, dict):
            exclude("malformed_row")
            continue
        if expected_competition_id is None:
            exclude("competition_identity_unverified")
            continue
        if row.get("competition_id") != expected_competition_id:
            exclude("competition_id_mismatch_or_missing")
            continue
        if str(row.get("competition_gender") or "").strip().lower() != "men":
            exclude("competition_not_verified_adult_men")
            continue
        status = str(row.get("status") or "").strip().lower()
        if status not in FINAL_STATUSES:
            exclude("not_final")
            continue
        event_id = row.get("sport_event_id")
        if not isinstance(event_id, str) or not event_id.startswith("sr:sport_event:"):
            exclude("missing_provider_event_id")
            continue
        kickoff = _parse_utc(row.get("start_time"))
        if kickoff is None:
            exclude("invalid_kickoff")
            continue
        competitors = row.get("competitors")
        if not isinstance(competitors, list):
            exclude("missing_competitors")
            continue
        home = next((c for c in competitors if isinstance(c, dict) and c.get("qualifier") == "home"), None)
        away = next((c for c in competitors if isinstance(c, dict) and c.get("qualifier") == "away"), None)
        if not home or not away:
            exclude("home_away_identity_missing")
            continue
        home_id, away_id = home.get("id"), away.get("id")
        home_name, away_name = home.get("name"), away.get("name")
        if not all(isinstance(x, str) and x.strip() for x in (home_id, away_id, home_name, away_name)):
            exclude("team_identity_incomplete")
            continue
        if home_id == away_id:
            exclude("duplicate_team_identity")
            continue
        try:
            home_score, away_score = int(row.get("home_score")), int(row.get("away_score"))
        except (TypeError, ValueError):
            exclude("score_missing_or_invalid")
            continue
        if home_score < 0 or away_score < 0:
            exclude("negative_score")
            continue

        prior = seen.get(event_id)
        if prior is not None:
            if prior != (home_score, away_score):
                conflicts.append({
                    "provider_match_id": event_id,
                    "reason": "duplicate_event_conflicting_scores_in_same_schedule",
                    "scores": [prior, (home_score, away_score)],
                })
            else:
                exclude("duplicate_event")
            continue
        seen[event_id] = (home_score, away_score)

        canonical = {
            "league_key": key,
            "dataset_key": season_id,
            "provider_match_id": event_id,
            "kickoff_utc": kickoff.isoformat(),
            "home_team_id": home_id,
            "home_team": home_name,
            "away_team_id": away_id,
            "away_team": away_name,
            "home_score": home_score,
            "away_score": away_score,
            "match_status": status,
            "source": "sportradar:official_season_schedule",
            "evidence_status": "official_confirmed",
            "validation_status": "accepted",
            "quarantine_reasons": [],
            "observed_at": observed.astimezone(timezone.utc).isoformat(),
            "raw_record": {
                "sport_event_id": event_id,
                "start_time": row.get("start_time"),
                "status": status,
                "home_score": home_score,
                "away_score": away_score,
                "competitors": [home, away],
                "coverage": row.get("coverage"),
                "competition": row.get("competition"),
                "competition_id": row.get("competition_id"),
                "competition_gender": row.get("competition_gender"),
                "provider_generated_at": schedule.get("generated_at"),
            },
        }
        fingerprint_payload = {
            name: canonical[name] for name in (
                "league_key", "provider_match_id", "kickoff_utc",
                "home_team_id", "away_team_id", "home_score", "away_score", "source", "evidence_status",
            )
        }
        canonical["record_fingerprint"] = hashlib.sha256(
            json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        accepted.append(canonical)

    # Never accept a provider event if the same schedule payload contains
    # conflicting final scores for that event ID.
    conflicting_ids = {item["provider_match_id"] for item in conflicts}
    if conflicting_ids:
        accepted = [item for item in accepted if item["provider_match_id"] not in conflicting_ids]
        excluded["event_conflicting_duplicate_quarantined"] = len(conflicting_ids)

    return {
        "league_key": key,
        "season_id": season_id,
        "observed_at": observed.astimezone(timezone.utc).isoformat(),
        "accepted_candidates": accepted,
        "conflicts": conflicts,
        "excluded": excluded,
        "accepted_candidate_count": len(accepted),
    }
