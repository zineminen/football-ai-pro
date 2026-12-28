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
from app.providers.sportradar_checks import TARGETS
from app.services.historical_dataset import validate_historical_record


TEAM_STAT_FIELDS = {
    "ball_possession", "cards_given", "chances_created", "clearances",
    "corner_kicks", "crosses_successful", "crosses_total", "defensive_blocks",
    "diving_saves", "fouls", "free_kicks", "goal_kicks", "injuries",
    "interceptions", "offsides", "red_cards", "shots_blocked",
    "shots_off_target", "shots_on_target", "shots_saved", "shots_total",
    "substitutions", "throw_ins", "yellow_cards", "yellow_red_cards",
    "long_passes_successful", "long_passes_total", "long_passes_unsuccessful",
    "passes_successful", "passes_total", "passes_unsuccessful",
    "tackles_successful", "tackles_total", "tackles_unsuccessful",
    "dribbles", "dribbles_completed", "dribbles_unsuccessful",
    "crosses_unsuccessful", "loss_of_possession", "was_fouled",
}
PLAYER_STAT_FIELDS = {
    "assists", "chances_created", "clearances", "corner_kicks",
    "crosses_successful", "crosses_total", "crosses_unsuccessful",
    "defensive_blocks", "diving_saves", "dribbles", "dribbles_completed",
    "dribbles_successful_pct", "dribbles_unsuccessful", "fouls_committed",
    "fouls_won", "goals_scored", "interceptions", "long_passes_successful",
    "long_passes_total", "long_passes_unsuccessful", "loss_of_possession",
    "offsides", "own_goals", "passes_successful", "passes_total",
    "passes_unsuccessful", "red_cards", "shots_blocked", "shots_off_target",
    "shots_on_target", "substituted_in", "substituted_out",
    "tackles_successful", "tackles_total", "tackles_unsuccessful",
    "yellow_cards", "yellow_red_cards",
}
COVERAGE_FIELDS = {
    "basic_team_stats", "deeper_team_stats", "extended_team_stats",
    "basic_player_stats", "deeper_player_stats", "extended_player_stats",
    "basic_play_by_play", "deeper_play_by_play", "extended_play_by_play",
    "lineups", "formations", "venue", "lineups_availability",
}


def _verified_player_statistics(
    payload: dict[str, Any], home_id: Any, away_id: Any
) -> dict[str, list[dict[str, Any]]]:
    """Retain documented numeric player metrics only under exact event team IDs."""
    statistics = payload.get("statistics")
    totals = statistics.get("totals") if isinstance(statistics, dict) else None
    competitors = totals.get("competitors") if isinstance(totals, dict) else None
    if not isinstance(competitors, list):
        return {}
    expected_ids = {"home": home_id, "away": away_id}
    result: dict[str, list[dict[str, Any]]] = {}
    for team in competitors:
        if not isinstance(team, dict):
            continue
        side = team.get("qualifier")
        if side not in expected_ids or team.get("id") != expected_ids[side]:
            continue
        players = team.get("players")
        if not isinstance(players, list):
            continue
        clean_players = []
        for player in players:
            if not isinstance(player, dict) or not isinstance(player.get("id"), str):
                continue
            raw_stats = player.get("statistics")
            if not isinstance(raw_stats, dict):
                raw_stats = {}
            clean_stats: dict[str, int | float] = {}
            for name, value in raw_stats.items():
                if (
                    name in PLAYER_STAT_FIELDS
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                    and value >= 0
                ):
                    clean_stats[name] = value
            if "passes_successful" in clean_stats and "passes_total" in clean_stats and clean_stats["passes_total"] > 0:
                clean_stats["pass_accuracy_pct"] = round(
                    min(100.0, clean_stats["passes_successful"] / clean_stats["passes_total"] * 100.0), 3
                )
            row: dict[str, Any] = {
                "player_id": player["id"],
                "name": player.get("name"),
                "starter": player.get("starter") if isinstance(player.get("starter"), bool) else None,
                "position": player.get("type") or player.get("position"),
                "preferred_foot": player.get("preferred_foot"),
                "statistics": clean_stats,
            }
            if clean_stats or row["starter"] is not None:
                clean_players.append(row)
        if clean_players:
            result[side] = clean_players
    return result


def _verified_match_context(payload: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    """Keep match context fields as provider evidence, without inferring missing values."""
    conditions = payload.get("sport_event_conditions")
    if not isinstance(conditions, dict):
        conditions = event.get("sport_event_conditions")
    if not isinstance(conditions, dict):
        conditions = {}
    venue = event.get("venue")
    if not isinstance(venue, dict):
        venue = payload.get("venue")
    if not isinstance(venue, dict):
        venue = {}
    weather = conditions.get("weather")
    if not isinstance(weather, dict):
        weather = {}
    referees = conditions.get("referees")
    if not isinstance(referees, list):
        referees = []
    allowed_venue = {
        key: venue[key] for key in (
            "id", "name", "city_name", "country_name", "country_code",
            "capacity", "timezone", "map_coordinates", "changed",
            "reduced_capacity", "reduced_capacity_max",
        ) if key in venue
    }
    allowed_weather = {
        key: weather[key] for key in ("overall_conditions", "pitch_conditions")
        if key in weather
    }
    allowed_referees = []
    for referee in referees:
        if not isinstance(referee, dict):
            continue
        allowed_referees.append({
            key: referee[key] for key in ("id", "name", "nationality", "country_code", "type")
            if key in referee
        })
    return {
        "venue": allowed_venue,
        "weather": allowed_weather,
        "referees": allowed_referees,
        "ground": conditions.get("ground") if isinstance(conditions.get("ground"), dict) else {},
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
        if "passes_successful" in clean and "passes_total" in clean and clean["passes_total"] > 0:
            clean["pass_accuracy_pct"] = round(
                min(100.0, clean["passes_successful"] / clean["passes_total"] * 100.0), 3
            )
        if clean:
            result[qualifier] = clean
    return result

def merge_verified_extended_summary(
    base_record: dict[str, Any], extended_payload: dict[str, Any]
) -> str:
    """Merge extended stats only when event, teams, and final score match exactly."""
    league_key = str(base_record.get("league_key") or "")
    normalized = normalize_sportradar_summary(league_key, extended_payload)
    extended = normalized.get("record") or {}
    identity_fields = (
        "provider_match_id", "home_team_id", "away_team_id", "home_score", "away_score"
    )
    if normalized.get("status") != "accepted" or any(
        extended.get(field) != base_record.get(field) for field in identity_fields
    ):
        return "identity_conflict"

    for side, values in (extended.get("team_statistics") or {}).items():
        if side not in {"home", "away"} or not isinstance(values, dict):
            continue
        base_record.setdefault("team_statistics", {}).setdefault(side, {}).update(values)

    for side, players in (extended.get("player_statistics") or {}).items():
        if side not in {"home", "away"} or not isinstance(players, list):
            continue
        existing = {
            player.get("player_id"): player
            for player in base_record.setdefault("player_statistics", {}).setdefault(side, [])
            if isinstance(player, dict) and player.get("player_id")
        }
        for player in players:
            if not isinstance(player, dict) or not player.get("player_id"):
                continue
            current = existing.get(player["player_id"])
            if current is None:
                base_record["player_statistics"][side].append(player)
                existing[player["player_id"]] = player
            else:
                current.setdefault("statistics", {}).update(player.get("statistics") or {})
                for field in ("name", "starter", "position", "preferred_foot"):
                    if current.get(field) is None and player.get(field) is not None:
                        current[field] = player[field]

    for side, values in (base_record.get("team_statistics") or {}).items():
        if values.get("passes_total", 0) > 0 and "passes_successful" in values:
            values["pass_accuracy_pct"] = round(
                min(100.0, values["passes_successful"] / values["passes_total"] * 100.0), 3
            )
    for players in (base_record.get("player_statistics") or {}).values():
        for player in players:
            values = player.get("statistics") or {}
            if values.get("passes_total", 0) > 0 and "passes_successful" in values:
                values["pass_accuracy_pct"] = round(
                    min(100.0, values["passes_successful"] / values["passes_total"] * 100.0), 3
                )

    context = extended.get("match_context") or {}
    if context:
        base_context = base_record.setdefault("match_context", {})
        for section, value in context.items():
            if value and not base_context.get(section):
                base_context[section] = value

    has_extended_data = bool(
        extended.get("team_statistics") or extended.get("player_statistics")
    )
    base_record["extended_statistics_status"] = (
        "available" if has_extended_data else "no_extended_statistics_returned"
    )
    return base_record["extended_statistics_status"]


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
    event_context = event.get("sport_event_context")
    event_context = event_context if isinstance(event_context, dict) else {}
    event_competition = event_context.get("competition")
    event_competition = event_competition if isinstance(event_competition, dict) else {}
    source_competition_id = event_competition.get("id")
    expected_competition_id = (TARGETS.get(key) or {}).get("competition_id")
    competition_identity_verified = bool(
        league and competition and expected_competition_id
        and source_competition_id == expected_competition_id
    )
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
        "is_adult_competition": competition_identity_verified,
        "gender": competition.get("gender") if competition_identity_verified else None,
        "age_category": competition.get("age_category") if competition_identity_verified else None,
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
    player_statistics = _verified_player_statistics(payload, home.get("id"), away.get("id"))
    result["record"]["player_statistics_status"] = (
        "available" if len(player_statistics) == 2 else "partial" if player_statistics else "unavailable"
    )
    if player_statistics:
        result["record"]["player_statistics"] = player_statistics
    result["record"]["match_context"] = _verified_match_context(payload, event)
    coverage = event.get("coverage") if isinstance(event.get("coverage"), dict) else {}
    coverage_properties = coverage.get("sport_event_properties") if isinstance(coverage.get("sport_event_properties"), dict) else {}
    result["record"]["coverage_properties"] = {
        name: value for name, value in coverage_properties.items()
        if name in COVERAGE_FIELDS and (isinstance(value, bool) or isinstance(value, str))
    }
    result["record"]["provider_generated_at"] = payload.get("generated_at")
    result["record"]["source_competition_id"] = source_competition_id
    return result
