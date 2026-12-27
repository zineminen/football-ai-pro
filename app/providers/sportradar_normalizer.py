"""Convert a Sportradar Soccer v4 match summary into the strict history schema.

Competition age/gender attributes are supplied only for the seven competition
catalog entries already verified as adult men's competitions. Event-level
scores and final status still must be present in the summary itself.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any

from app.leagues import get_league
from app.services.historical_dataset import validate_historical_record


TEAM_STAT_FIELDS = {
    "ball_possession", "cards_given", "chances_created", "clearances",
    "corner_kicks", "crosses_successful", "crosses_total", "defensive_blocks",
    "diving_saves", "fouls", "free_kicks", "goal_kicks", "injuries",
    "interceptions", "offsides", "red_cards", "shots_blocked",
    "shots_off_target", "shots_on_target", "shots_saved", "shots_total",
    "substitutions", "throw_ins", "yellow_cards", "yellow_red_cards",
}
COVERAGE_FIELDS = {
    "basic_team_stats", "deeper_team_stats", "extended_team_stats",
    "basic_player_stats", "deeper_player_stats", "extended_player_stats",
    "basic_play_by_play", "deeper_play_by_play", "extended_play_by_play",
    "lineups", "formations", "venue", "lineups_availability",
}


def _verified_team_statistics(payload: dict[str, Any], home_id: Any, away_id: Any) -> dict[str, dict[str, int | float]]:
    """Keep only documented numeric team totals, matched to verified event team IDs."""
    statistics = payload.get("statistics")
    totals = statistics.get("totals") if isinstance(statistics, dict) else None
    competitors = totals.get("competitors") if isinstance(totals, dict) else None
    if not isinstance(competitors, list):
        return {}
    expected_ids = {"home": home_id, "away": away_id}
    result: dict[str, dict[str, int | float]] = {}
    for row in competitors:
        if not isinstance(row, dict):
            continue
        qualifier = row.get("qualifier")
        if qualifier not in expected_ids or row.get("id") != expected_ids[qualifier]:
            continue
        values = row.get("statistics")
        if not isinstance(values, dict):
            continue
        clean: dict[str, int | float] = {}
        for name, value in values.items():
            if name not in TEAM_STAT_FIELDS or isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if not math.isfinite(float(value)) or value < 0:
                continue
            if name == "ball_possession" and value > 100:
                continue
            clean[name] = value
        if clean:
            result[qualifier] = clean
    return result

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
    team_statistics = _verified_team_statistics(payload, home.get("id"), away.get("id"))
    result["record"]["team_statistics_status"] = "available" if len(team_statistics) == 2 else "partial" if team_statistics else "unavailable"
    if team_statistics:
        result["record"]["team_statistics"] = team_statistics
    coverage = event.get("coverage") if isinstance(event.get("coverage"), dict) else {}
    coverage_properties = coverage.get("sport_event_properties") if isinstance(coverage.get("sport_event_properties"), dict) else {}
    result["record"]["coverage_properties"] = {
        name: value for name, value in coverage_properties.items()
        if name in COVERAGE_FIELDS and (isinstance(value, bool) or isinstance(value, str))
    }
    result["record"]["provider_generated_at"] = payload.get("generated_at")
    result["record"]["source_competition_id"] = (
        event.get("sport_event_context", {}).get("competition", {}).get("id")
        if isinstance(event.get("sport_event_context"), dict)
        and isinstance(event.get("sport_event_context", {}).get("competition"), dict)
        else None
    )
    return result
