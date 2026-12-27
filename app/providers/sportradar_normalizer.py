"""Convert a Sportradar Soccer v4 match summary into the strict history schema.

Competition age/gender attributes are supplied only for the seven competition
catalog entries already verified as adult men's competitions. Event-level
scores and final status still must be present in the summary itself.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.leagues import get_league
from app.services.historical_dataset import validate_historical_record

# These flags are grounded in the previously checked Sportradar competition
# catalog (gender=men for each configured competition), not inferred from clubs.
VERIFIED_COMPETITION_METADATA = {
    "EPL": {"gender": "male", "age_category": "adult"},
    "LALIGA": {"gender": "male", "age_category": "adult"},
    "SERIE_A": {"gender": "male", "age_category": "adult"},
    "BUNDESLIGA": {"gender": "male", "age_category": "adult"},
    "LIGUE_1": {"gender": "male", "age_category": "adult"},
    "J_LEAGUE": {"gender": "male", "age_category": "adult"},
    "A_LEAGUE_MEN": {"gender": "male", "age_category": "adult"},
}


def normalize_sportradar_summary(
    league_key: str,
    payload: dict[str, Any],
    observed_at: datetime | None = None,
) -> dict[str, Any]:
    """Return the quality-gate result for one completed Sportradar event."""
    key = league_key.upper()
    league = get_league(key)
    competition = VERIFIED_COMPETITION_METADATA.get(key)
    event = payload.get("sport_event")
    event = event if isinstance(event, dict) else {}
    status = payload.get("sport_event_status")
    status = status if isinstance(status, dict) else {}
    competitors = event.get("competitors")
    competitors = competitors if isinstance(competitors, list) else []

    home = next((row for row in competitors
                 if isinstance(row, dict) and row.get("qualifier") == "home"), {})
    away = next((row for row in competitors
                 if isinstance(row, dict) and row.get("qualifier") == "away"), {})

    event_id = event.get("id")
    if not isinstance(event_id, str):
        event_id = None

    record = {
        "league_key": key,
        "provider_match_id": event_id,
        "kickoff_utc": event.get("start_time"),
        "home_team_id": home.get("id"),
        "home_team": home.get("name"),
        "away_team_id": away.get("id"),
        "away_team": away.get("name"),
        "match_status": status.get("status"),
        "home_score": status.get("home_score"),
        "away_score": status.get("away_score"),
        "is_adult_competition": bool(league and competition),
        "gender": competition.get("gender") if competition else None,
        "age_category": competition.get("age_category") if competition else None,
        "source": "Sportradar Soccer v4",
        "evidence_status": "official_confirmed",
        "observed_at": (observed_at or datetime.now(timezone.utc)).isoformat(),
    }
    result = validate_historical_record(record)
    period_scores = status.get("period_scores") if isinstance(status.get("period_scores"), list) else []
    first_period = next((
        item for item in period_scores
        if isinstance(item, dict) and (
            str(item.get("period_number", item.get("number", ""))) == "1"
            or str(item.get("period", "")).strip().lower() in {"1", "first", "first_half", "1st_half"}
        )
    ), None)
    if first_period is not None:
        half_home = first_period.get("home_score")
        half_away = first_period.get("away_score")
        if isinstance(half_home, int) and not isinstance(half_home, bool) and half_home >= 0:
            result["record"]["half_time_home_score"] = half_home
        if isinstance(half_away, int) and not isinstance(half_away, bool) and half_away >= 0:
            result["record"]["half_time_away_score"] = half_away
    result["record"]["provider_generated_at"] = payload.get("generated_at")
    result["record"]["source_competition_id"] = (
        event.get("sport_event_context", {}).get("competition", {}).get("id")
        if isinstance(event.get("sport_event_context"), dict)
        and isinstance(event.get("sport_event_context", {}).get("competition"), dict)
        else None
    )
    return result
