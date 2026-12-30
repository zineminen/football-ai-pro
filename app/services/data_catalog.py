"""Canonical 20-block collection contract and freshness-aware crawl planner.

The manifest mirrors the user's 20-block API screenshot. It separates pre-match
features from post-match labels so results and in-play facts cannot leak into
pre-kickoff prediction features.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

DATA_BLOCKS: dict[str, dict[str, Any]] = {
    "01_match_basics": {"name": "比赛基础信息", "phase": "both", "fields": [
        "match_id", "competition_name", "competition_id", "season", "round", "stage",
        "group", "kickoff_utc", "timezone", "match_type", "competition_category", "match_status"]},
    "02_team_identity": {"name": "主客队信息", "phase": "pre", "fields": [
        "home_team_id", "away_team_id", "home_team_name_zh", "away_team_name_zh",
        "home_team_name_en", "away_team_name_en", "team_country", "league_membership",
        "team_abbreviation", "team_logo", "team_category", "team_relationship"]},
    "03_venue": {"name": "场地信息", "phase": "pre", "fields": [
        "venue_name", "venue_city", "venue_country", "venue_capacity", "home_away_marker",
        "neutral_venue", "venue_altitude", "venue_type"]},
    "04_referee": {"name": "裁判信息", "phase": "pre", "fields": [
        "referee_id", "referee_name", "referee_country", "referee_matches_officiated",
        "yellow_card_tendency", "red_card_tendency", "penalty_tendency",
        "historical_refereeing_profile", "referee_announced_at"]},
    "05_result_labels": {"name": "比赛结果标签", "phase": "post", "fields": [
        "full_time_score", "half_time_score", "result_1x2", "total_goals", "goal_difference",
        "both_teams_scored", "over_under_result", "asian_handicap_result"]},
    "06_team_form": {"name": "赛前球队状态", "phase": "pre", "fields": [
        "last5_results", "last10_results", "goals_for", "goals_against", "points",
        "avg_goals_for", "avg_goals_against", "home_away_form", "away_fatigue", "form_cycle"]},
    "07_team_technical_trends": {"name": "赛前球队技术趋势", "phase": "pre", "fields": [
        "rolling_possession", "shots", "shots_on_target", "pass_completion_rate",
        "tackles", "interceptions", "fouls", "corners", "blocked_shots", "saves",
        "crosses", "crosses_completed", "cross_completion_rate", "offsides", "yellow_cards", "red_cards",
        "xg", "xga", "xgot", "xa", "big_chances", "box_shots", "box_touches", "transition_efficiency"]},
    "08_player_form": {"name": "赛前球员状态", "phase": "pre", "fields": [
        "player_last5_appearances", "player_last10_appearances", "starts", "minutes",
        "goals", "assists", "ratings", "shots", "passes", "tackles", "xg", "xa",
        "yellow_cards", "red_cards"]},
    "09_player_workload": {"name": "球员负荷/疲劳", "phase": "pre", "fields": [
        "appearances_7d", "appearances_14d", "appearances_30d", "minutes_7d",
        "minutes_14d", "minutes_30d", "rest_days", "consecutive_starts",
        "consecutive_appearances", "consecutive_substitute_appearances",
        "substitute_to_start_count"]},
    "10_lineup": {"name": "阵容信息", "phase": "pre", "fields": [
        "lineup_confirmed", "lineup_observed_at", "lineup_source_status",
        "lineup_observation_status", "lineup_published_at", "formation", "starting_xi",
        "substitutes", "player_positions", "shirt_numbers", "captain",
        "absent_players", "injury_suspension_list", "availability_report",
        "availability_observed_at", "expected_starting_xi", "expected_lineup_status"]},
    "11_squad_strength": {"name": "阵容强度", "phase": "pre", "fields": [
        "starting_xi_market_value", "average_player_rating", "missing_core_players",
        "starting_lineup_stability", "average_age", "experience", "formation_structure",
        "bench_depth"]},
    "12_schedule_density": {"name": "赛程密集度", "phase": "pre", "fields": [
        "previous_match_time", "next_match_time", "matches_7d", "matches_14d",
        "matches_30d", "consecutive_away_matches", "cross_border_travel",
        "cross_continent_travel", "cup_league_schedule_mix"]},
    "13_table_pressure": {"name": "积分/排名压力", "phase": "pre", "fields": [
        "pre_match_rank", "pre_match_points", "gap_to_team_above", "gap_to_european_places",
        "gap_to_relegation_zone", "matches_remaining", "qualification_situation",
        "knockout_situation"]},
    "14_odds": {"name": "赔率数据", "phase": "pre", "fields": [
        "european_1x2_odds", "asian_handicap_odds", "over_under_odds",
        "opening_odds", "opening_timestamp", "bookmaker", "multi_bookmaker_average"]},
    "15_market_movement": {"name": "盘口变化", "phase": "pre", "fields": [
        "opening_line", "current_line", "pre_match_line", "opening_water",
        "current_water", "water_movement", "line_direction", "line_change_timestamp",
        "bookmaker_disagreement", "odds_volatility"]},
    "16_postmatch_team_stats": {"name": "赛后球队统计", "phase": "post", "fields": [
        "possession", "shots", "shots_on_target", "passes", "pass_completion_rate",
        "fouls", "corners", "offsides", "yellow_cards", "red_cards", "blocked_shots", "saves",
        "crosses", "cross_completion_rate", "tackles", "interceptions", "xg", "xga", "xgot", "xa",
        "big_chances", "box_shots", "box_touches"]},
    "17_postmatch_player_stats": {"name": "赛后球员统计", "phase": "post", "fields": [
        "player_rating", "minutes", "goals", "assists", "shots", "key_passes",
        "crosses", "tackles", "interceptions", "clearances", "blocks", "saves", "xg", "xa"]},
    "18_event_timeline": {"name": "事件时间线", "phase": "post", "fields": [
        "goals", "yellow_cards", "red_cards", "substitutions", "var", "penalties",
        "own_goals", "stoppage_time", "event_time", "player", "team", "event_sequence"]},
    "19_shot_map": {"name": "射门图", "phase": "post", "fields": [
        "shot_location", "goal_location", "shot_foot_or_head", "shot_scored",
        "shot_blocked", "shot_zone", "shot_xg", "shot_assist_player"]},
    "20_data_quality": {"name": "数据质量字段", "phase": "both", "fields": [
        "available_at", "pulled_at", "is_pre_kickoff", "quality_status",
        "source_name", "missing_rate", "update_status"]},
}

# Maximum age by block. Odds are handled by explicit kickoff-relative snapshots.
MAX_AGE_MINUTES = {
    "01_match_basics": 360, "02_team_identity": 10080, "03_venue": 10080,
    "04_referee": 360, "06_team_form": 360, "07_team_technical_trends": 720,
    "08_player_form": 360, "09_player_workload": 360, "10_lineup": 15,
    "11_squad_strength": 360, "12_schedule_density": 360, "13_table_pressure": 360,
    "14_odds": 5, "15_market_movement": 5, "20_data_quality": 5,
}
ODDS_SNAPSHOT_MINUTES = {"T-24H": 1440, "T-6H": 360, "T-1H": 60, "T-30M": 30}
ODDS_SNAPSHOT_TOLERANCE_MINUTES = 7


def _present(value: Any) -> bool:
    return value is not None and value != "" and value != [] and value != {}


def missing_fields(block_key: str, payload: dict[str, Any]) -> list[str]:
    fields = DATA_BLOCKS[block_key]["fields"]
    return [field for field in fields if not _present(payload.get(field))]


def due_odds_snapshot(kickoff_utc: datetime, now_utc: datetime | None = None) -> str | None:
    now = now_utc or datetime.now(timezone.utc)
    kickoff = kickoff_utc if kickoff_utc.tzinfo else kickoff_utc.replace(tzinfo=timezone.utc)
    minutes_to_kickoff = (kickoff.astimezone(timezone.utc) - now.astimezone(timezone.utc)).total_seconds() / 60
    for slot, target in ODDS_SNAPSHOT_MINUTES.items():
        if abs(minutes_to_kickoff - target) <= ODDS_SNAPSHOT_TOLERANCE_MINUTES:
            return slot
    return None


def collection_plan(match_payload: dict[str, Any], category_payloads: dict[str, dict[str, Any]],
                    now_utc: datetime | None = None) -> dict[str, Any]:
    """Return only missing, stale, or kickoff-window-due blocks for this fixture."""
    now = now_utc or datetime.now(timezone.utc)
    kickoff_raw = match_payload.get("kickoff_utc")
    kickoff = None
    if kickoff_raw:
        try:
            kickoff = datetime.fromisoformat(str(kickoff_raw).replace("Z", "+00:00"))
        except ValueError:
            kickoff = None
    finished = str(match_payload.get("match_status", "")).lower() in {"finished", "closed", "ended"}
    due: list[dict[str, Any]] = []
    for key, spec in DATA_BLOCKS.items():
        if key == "20_data_quality":
            due.append({"block": key, "missing_fields": missing_fields(key, category_payloads.get(key, {})),
                        "reason": "quality_audit"})
            continue
        if spec["phase"] == "post" and not finished:
            continue
        if spec["phase"] == "pre" and finished:
            continue
        current = category_payloads.get(key, {})
        absent = missing_fields(key, current)
        stale = False
        pulled = current.get("pulled_at")
        max_age = MAX_AGE_MINUTES.get(key)
        if pulled and max_age:
            try:
                captured = datetime.fromisoformat(str(pulled).replace("Z", "+00:00"))
                stale = (now - captured.astimezone(timezone.utc)).total_seconds() > max_age * 60
            except ValueError:
                stale = True
        elif not pulled and current:
            stale = True
        if key in {"14_odds", "15_market_movement"}:
            slot = due_odds_snapshot(kickoff, now) if kickoff else None
            existing_slots = set(current.get("snapshot_slots") or [])
            if slot and slot not in existing_slots:
                due.append({"block": key, "missing_fields": absent, "reason": "scheduled_odds_snapshot", "snapshot_slot": slot})
            elif not current.get("opening_odds"):
                due.append({"block": key, "missing_fields": absent, "reason": "opening_odds_missing"})
            continue
        if absent or stale:
            due.append({"block": key, "missing_fields": absent, "reason": "missing_or_stale"})
    return {"blocks_total": len(DATA_BLOCKS), "blocks_due": len(due), "collection_plan": due}



def build_block_payloads(row: dict[str, Any], source_name: str, pulled_at: datetime,
                         quality_status: str = "pending_review",
                         update_status: str = "new") -> dict[str, dict[str, Any]]:
    """Project a normalized source row into the exact 20-block coverage contract."""
    aliases = {
        "01_match_basics": {
            "match_id": "match_id", "competition_name": "competition",
            "competition_id": "competition_id", "season": "season", "round": "round",
            "stage": "stage", "group": "group", "kickoff_utc": "kickoff_utc",
            "timezone": "timezone", "match_type": "match_type",
            "competition_category": "competition_category", "match_status": "match_status",
        },
        "02_team_identity": {
            "home_team_id": "home_team_id", "away_team_id": "away_team_id",
            "home_team_name_zh": "home_team_name_zh", "away_team_name_zh": "away_team_name_zh",
            "home_team_name_en": "home_team", "away_team_name_en": "away_team",
            "team_country": "team_country", "league_membership": "league_membership",
            "team_abbreviation": "team_abbreviation", "team_logo": "team_logo",
            "team_category": "team_category", "team_relationship": "team_relationship",
        },
    }
    blocks: dict[str, dict[str, Any]] = {}
    for block_key, spec in DATA_BLOCKS.items():
        if block_key == "20_data_quality":
            continue
        block: dict[str, Any] = {}
        for field in spec["fields"]:
            source_field = aliases.get(block_key, {}).get(field, field)
            value = row.get(source_field)
            if block_key == "16_postmatch_team_stats":
                stats = row.get("postmatch_team_stats") if isinstance(row.get("postmatch_team_stats"), dict) else {}
                value = stats.get(field, value)
            elif block_key == "17_postmatch_player_stats":
                players = row.get("postmatch_player_stats") if isinstance(row.get("postmatch_player_stats"), list) else []
                if players:
                    player_fields = {
                        "player_rating": "rating", "minutes": "minutes", "goals": "goals",
                        "assists": "assists", "shots": "shots", "key_passes": "key_passes",
                        "crosses": "crosses", "tackles": "tackles", "interceptions": "interceptions",
                        "clearances": "clearances", "blocks": "blocks", "saves": "saves",
                        "xg": "xg", "xa": "xa",
                    }
                    source_field = player_fields.get(field, field)
                    values = [player.get(source_field) for player in players if player.get(source_field) is not None]
                    value = values or value
            elif block_key == "18_event_timeline":
                events = row.get("event_timeline") if isinstance(row.get("event_timeline"), list) else row.get("goal_events") if isinstance(row.get("goal_events"), list) else []
                event_types = [str(event.get("type") or "").casefold() for event in events]
                if field == "goals":
                    value = [event for event in events if "goal" in str(event.get("type") or "").casefold() or event.get("scorer")] or value
                elif field == "event_sequence":
                    value = events or value
                elif field == "event_time":
                    value = [event.get("minute") for event in events if event.get("minute") is not None] or value
                elif field == "player":
                    value = [event.get("player") or event.get("scorer") for event in events if event.get("player") or event.get("scorer")] or value
                elif field == "team":
                    value = [event.get("side") for event in events if event.get("side")] or value
                elif field == "yellow_cards":
                    value = [event for event in events if "yellow" in str(event.get("type") or "").casefold()] or value
                elif field == "red_cards":
                    value = [event for event in events if "red" in str(event.get("type") or "").casefold()] or value
                elif field == "substitutions":
                    value = [event for event in events if "substitution" in str(event.get("type") or "").casefold()] or value
                elif field == "var":
                    value = [event for event in events if "var" in str(event.get("type") or "").casefold()] or value
                elif field == "stoppage_time":
                    value = [event for event in events if event.get("extra_minute") not in (None, "", 0, "0")] or value
                elif field == "penalties":
                    value = [event for event in events if "penalty" in str(event.get("type") or "").casefold()] or value
                elif field == "own_goals":
                    value = [event for event in events if "own goal" in str(event.get("type") or "").casefold()] or value
            elif block_key == "19_shot_map":
                shots = row.get("shot_map") if isinstance(row.get("shot_map"), list) else []
                if field == "shot_location":
                    value = [shot.get("shot_location") or {"x": shot.get("x"), "y": shot.get("y")} for shot in shots if shot.get("x") is not None and shot.get("y") is not None] or value
                elif field == "goal_location":
                    value = [shot.get("goal_location") for shot in shots if shot.get("goal_location") is not None] or value
                elif field == "shot_foot_or_head":
                    value = [shot.get("shot_foot_or_head") for shot in shots if shot.get("shot_foot_or_head")] or value
                elif field == "shot_scored":
                    value = [shot.get("shot_scored") for shot in shots if shot.get("shot_scored") is not None] or value
                elif field == "shot_blocked":
                    value = [shot.get("shot_blocked") for shot in shots if shot.get("shot_blocked") is not None] or value
                elif field == "shot_zone":
                    value = [shot.get("shot_zone") for shot in shots if shot.get("shot_zone") is not None] or value
                elif field == "shot_xg":
                    value = [shot.get("shot_xg") for shot in shots if shot.get("shot_xg") is not None] or value
                elif field == "shot_assist_player":
                    value = [shot.get("shot_assist_player") for shot in shots if shot.get("shot_assist_player")] or value
            elif block_key == "06_team_form":
                derived = row.get("derived_team_form") if isinstance(row.get("derived_team_form"), dict) else {}
                value = derived.get(field, value)
            elif block_key == "09_player_workload":
                derived = row.get("derived_player_workload") if isinstance(row.get("derived_player_workload"), dict) else {}
                value = derived.get(field, value)
            elif block_key == "12_schedule_density":
                derived = row.get("derived_schedule_density") if isinstance(row.get("derived_schedule_density"), dict) else {}
                value = derived.get(field, value)
            elif block_key == "13_table_pressure":
                derived = row.get("derived_table_pressure") if isinstance(row.get("derived_table_pressure"), dict) else {}
                value = derived.get(field, value)
            elif block_key == "07_team_technical_trends":
                derived = row.get("derived_team_technical_trends") if isinstance(row.get("derived_team_technical_trends"), dict) else {}
                value = derived.get(field, value)
            elif block_key == "08_player_form":
                derived = row.get("derived_player_form") if isinstance(row.get("derived_player_form"), dict) else {}
                value = derived.get(field, value)
            if block_key == "05_result_labels":
                labels = row.get("result_label") if isinstance(row.get("result_label"), dict) else {}
                if field == "full_time_score" and labels.get("home_score") is not None and labels.get("away_score") is not None:
                    value = f"{labels['home_score']}-{labels['away_score']}"
                elif field == "half_time_score" and labels.get("half_home_score") is not None and labels.get("half_away_score") is not None:
                    value = f"{labels['half_home_score']}-{labels['half_away_score']}"
                elif field == "result_1x2" and labels.get("home_score") is not None and labels.get("away_score") is not None:
                    value = "home_win" if labels["home_score"] > labels["away_score"] else "draw" if labels["home_score"] == labels["away_score"] else "away_win"
                elif field == "total_goals" and labels.get("home_score") is not None and labels.get("away_score") is not None:
                    value = labels["home_score"] + labels["away_score"]
                elif field == "goal_difference" and labels.get("home_score") is not None and labels.get("away_score") is not None:
                    value = labels["home_score"] - labels["away_score"]
                elif field == "both_teams_scored" and labels.get("home_score") is not None and labels.get("away_score") is not None:
                    value = labels["home_score"] > 0 and labels["away_score"] > 0
            if block_key == "14_odds":
                opening = row.get("odds_opening") if isinstance(row.get("odds_opening"), dict) else {}
                if field == "opening_timestamp":
                    value = opening.get("opening_timestamp")
                elif field == "opening_odds":
                    opening_quotes = [{
                        "bookmaker": q.get("bookmaker"),
                        "european_1x2": (q.get("raw") or {}).get("opening"),
                        "opening_timestamp": None,
                    } for q in (row.get("_odds_quotes") or [])
                        if isinstance(q, dict) and q.get("market_type") == "european_1x2"
                        and isinstance(q.get("raw"), dict) and q["raw"].get("opening")]
                    if opening_quotes:
                        value = opening_quotes
                    elif opening:
                        value = opening
                elif field == "bookmaker" and opening.get("bookmaker"):
                    value = [opening.get("bookmaker")]
                elif field == "over_under_odds":
                    market_quotes = row.get("_market_quotes") if isinstance(row.get("_market_quotes"), list) else []
                    value = [quote for quote in market_quotes if quote.get("market") == "over_under"] or value
                elif field == "multi_bookmaker_average":
                    quotes = [q for q in (row.get("_odds_quotes") or [])
                              if isinstance(q, dict) and q.get("market_type") == "european_1x2"
                              and isinstance(q.get("decimal_odds"), dict)]
                    if quotes:
                        value = {
                            side: round(sum(float(q["decimal_odds"][side]) for q in quotes
                                             if q["decimal_odds"].get(side) is not None) /
                                        max(1, sum(1 for q in quotes if q["decimal_odds"].get(side) is not None)), 4)
                            for side in ("home", "draw", "away")
                        }
            if block_key == "15_market_movement":
                market_quotes = row.get("_market_quotes") if isinstance(row.get("_market_quotes"), list) else []
                if field == "line_change_timestamp":
                    value = row.get("odds_update_utc") or value
                elif field == "bookmaker_disagreement":
                    value = sorted({str(quote.get("bookmaker")) for quote in market_quotes if quote.get("bookmaker")}) or value
                elif field in {"opening_line", "current_line", "opening_water", "current_water", "water_movement"}:
                    asian = [quote for quote in market_quotes if quote.get("market") == "asian_handicap"]
                    if asian:
                        value = [{
                            "bookmaker": quote.get("bookmaker"), "line": quote.get("line"),
                            "selection": quote.get("selection"),
                            "opening_odds": quote.get("odds_open"),
                            "current_odds": quote.get("odds"),
                            "water_change": (
                                round(float(quote["odds"]) - float(quote["odds_open"]), 4)
                                if quote.get("odds") not in (None, "") and quote.get("odds_open") not in (None, "")
                                else None
                            ),
                        } for quote in asian]
                elif field == "odds_volatility":
                    value = [{
                        "bookmaker": quote.get("bookmaker"), "market": quote.get("market"),
                        "scope": quote.get("scope"), "line": quote.get("line"),
                        "opening_odds": quote.get("odds_open"), "current_odds": quote.get("odds"),
                        "captured_at": quote.get("captured_at"),
                    } for quote in market_quotes] or value
            if _present(value):
                block[field] = value
        if block_key in {"14_odds", "15_market_movement"}:
            quotes = [q for q in (row.get("_odds_quotes") or []) if isinstance(q, dict)]
            opening = [q for q in quotes if q.get("source_marks_opening") is True]
            current = [q for q in quotes if q.get("source_marks_opening") is not True]
            if block_key == "14_odds":
                if opening:
                    block["opening_odds"] = [{
                        "bookmaker": q.get("bookmaker"), "market": q.get("market_type"),
                        "line": q.get("handicap_line"), "decimal_odds": q.get("decimal_odds"),
                        "captured_at": q.get("captured_at"),
                    } for q in opening]
                    source_opening_time = next(((q.get("raw") or {}).get("opening_timestamp") for q in opening if (q.get("raw") or {}).get("opening_timestamp")), None)
                    if source_opening_time:
                        block["opening_timestamp"] = source_opening_time
                euro = [q for q in current if q.get("market_type") == "european_1x2"]
                asian = [q for q in current if q.get("market_type") == "asian_handicap"]
                totals = [q for q in current if q.get("market_type") == "over_under"]
                if euro:
                    block["european_1x2_odds"] = [{"bookmaker": q.get("bookmaker"), "decimal_odds": q.get("decimal_odds"), "captured_at": q.get("captured_at")} for q in euro]
                if asian:
                    block["asian_handicap_odds"] = [{"bookmaker": q.get("bookmaker"), "line": q.get("handicap_line"), "decimal_odds": q.get("decimal_odds"), "captured_at": q.get("captured_at")} for q in asian]
                market_quotes = row.get("_market_quotes") if isinstance(row.get("_market_quotes"), list) else []
                if totals or market_quotes:
                    block["over_under_odds"] = [{"bookmaker": q.get("bookmaker"), "market": q.get("market"), "line": q.get("line"), "selection": q.get("selection"), "opening_odds": q.get("odds_open"), "current_odds": q.get("odds")} for q in market_quotes if q.get("market") == "over_under"] or [{"bookmaker": q.get("bookmaker"), "line": q.get("handicap_line"), "decimal_odds": q.get("decimal_odds")} for q in totals]
                bookmakers = sorted({str(q.get("bookmaker")) for q in quotes if q.get("bookmaker")})
                if bookmakers:
                    block["bookmaker"] = bookmakers
                if euro:
                    block["multi_bookmaker_average"] = {
                        side: round(sum(float(q["decimal_odds"][side]) for q in euro if isinstance(q.get("decimal_odds"), dict) and q["decimal_odds"].get(side) is not None) /
                                     max(1, sum(1 for q in euro if isinstance(q.get("decimal_odds"), dict) and q["decimal_odds"].get(side) is not None)), 4)
                        for side in ("home", "draw", "away")
                    }
            else:
                if row.get("odds_update_utc"):
                    block["line_change_timestamp"] = row.get("odds_update_utc")
                elif quotes:
                    block["line_change_timestamp"] = max((q.get("captured_at") for q in quotes if q.get("captured_at")), default=None)
                bookmakers = sorted({str(q.get("bookmaker")) for q in quotes if q.get("bookmaker")})
                if bookmakers:
                    block["bookmaker_disagreement"] = {"bookmakers": bookmakers, "bookmaker_count": len(bookmakers)}
                euro_now = [q for q in current if q.get("market_type") == "european_1x2" and isinstance(q.get("decimal_odds"), dict)]
                probability_samples = {"home": [], "draw": [], "away": []}
                for quote in euro_now:
                    inverse = {side: 1.0 / float(quote["decimal_odds"][side]) for side in ("home", "draw", "away") if quote["decimal_odds"].get(side) and float(quote["decimal_odds"][side]) > 1}
                    total_inverse = sum(inverse.values())
                    if total_inverse > 0:
                        for side in inverse:
                            probability_samples[side].append(inverse[side] / total_inverse)
                if euro_now:
                    block.setdefault("bookmaker_disagreement", {"bookmakers": bookmakers, "bookmaker_count": len(bookmakers)})
                    block["bookmaker_disagreement"]["no_vig_probability_spread"] = {
                        side: round(max(values) - min(values), 4) for side, values in probability_samples.items() if len(values) >= 2
                    }
                asian_open = [q for q in opening if q.get("market_type") == "asian_handicap"]
                asian_now = [q for q in current if q.get("market_type") == "asian_handicap"]
                if asian_open:
                    block["opening_line"] = [q.get("handicap_line") for q in asian_open]
                    block["opening_water"] = [q.get("decimal_odds") for q in asian_open]
                if asian_now:
                    block["current_line"] = [q.get("handicap_line") for q in asian_now]
                    block["current_water"] = [q.get("decimal_odds") for q in asian_now]
                movement = []
                for old in opening:
                    candidates = [q for q in current if q.get("bookmaker") == old.get("bookmaker") and q.get("market_type") == old.get("market_type")]
                    exact_line = [q for q in candidates if q.get("handicap_line") == old.get("handicap_line")]
                    new = exact_line[0] if exact_line else candidates[0] if len(candidates) == 1 else None
                    if new:
                        old_prices, new_prices = old.get("decimal_odds") or {}, new.get("decimal_odds") or {}
                        price_changes = {selection: round(float(new_prices[selection]) - float(old_prices[selection]), 4)
                                          for selection in old_prices if selection in new_prices}
                        movement.append({"bookmaker": old.get("bookmaker"), "market": old.get("market_type"),
                                         "opening_line": old.get("handicap_line"), "current_line": new.get("handicap_line"),
                                         "line": old.get("handicap_line"), "opening_water": old_prices,
                                         "current_water": new_prices, "water_movement": price_changes})
                market_quotes = row.get("_market_quotes") if isinstance(row.get("_market_quotes"), list) else []
                for quote in market_quotes:
                    try:
                        old_price, new_price = float(quote.get("odds_open")), float(quote.get("odds"))
                    except (TypeError, ValueError):
                        continue
                    movement.append({"bookmaker": quote.get("bookmaker"), "market": quote.get("market"),
                                     "line": quote.get("line"), "selection": quote.get("selection"),
                                     "opening_water": old_price, "current_water": new_price,
                                     "water_movement": round(new_price - old_price, 4)})
                if movement:
                    block["water_movement"] = movement
                    block["line_direction"] = [
                        "home_line_increased" if float(x["current_line"]) > float(x["opening_line"]) else
                        "home_line_decreased" if float(x["current_line"]) < float(x["opening_line"]) else "unchanged"
                        for x in movement if x.get("current_line") not in (None, "") and x.get("opening_line") not in (None, "")
                    ]
                if quotes:
                    block["odds_volatility"] = [{
                        "bookmaker": q.get("bookmaker"), "market": q.get("market_type"),
                        "line": q.get("handicap_line"), "price_role": (q.get("raw") or {}).get("price_role"),
                        "odds": q.get("decimal_odds"), "captured_at": q.get("captured_at"),
                    } for q in quotes]
        if block_key == "16_postmatch_team_stats":
            stats = row.get("postmatch_team_stats") if isinstance(row.get("postmatch_team_stats"), dict) else {}
            xg_pair = stats.get("xg") if isinstance(stats.get("xg"), dict) else None
            if xg_pair and any(xg_pair.get(side) is not None for side in ("home", "away")):
                block["xga"] = {"home": xg_pair.get("away"), "away": xg_pair.get("home")}
                block["_derived_fields"] = ["xga"]
                block["_data_origin"] = "mixed_source_and_derived"
        if block_key == "05_result_labels" and block:
            block["_data_origin"] = "mixed_source_and_derived"
            block["_derived_fields"] = ["result_1x2", "total_goals", "goal_difference", "both_teams_scored"]
        if block_key in {"06_team_form", "07_team_technical_trends", "08_player_form", "09_player_workload", "12_schedule_density", "13_table_pressure"} and block:
            block["_data_origin"] = "derived"
            block["_derived_from"] = "same_league_completed_matches_strictly_before_fixture"
            block["_derived_as_of_match_date"] = row.get("derived_as_of_match_date")
            block["_derived_max_input_match_date"] = row.get("derived_max_input_match_date")
        blocks[block_key] = block
    all_feature_fields = [field for key, spec in DATA_BLOCKS.items() if key != "20_data_quality" for field in spec["fields"]]
    present_count = sum(1 for key, block in blocks.items() for field in DATA_BLOCKS[key]["fields"] if _present(block.get(field)))
    missing_rate = round(1 - present_count / max(1, len(all_feature_fields)), 4)
    kickoff = row.get("kickoff_utc")
    is_pre_kickoff = None
    if kickoff:
        try:
            parsed = datetime.fromisoformat(str(kickoff).replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            is_pre_kickoff = pulled_at.astimezone(timezone.utc) < parsed.astimezone(timezone.utc)
        except ValueError:
            is_pre_kickoff = None
    blocks["20_data_quality"] = {
        "available_at": row.get("available_at"),
        "pulled_at": pulled_at.isoformat(),
        "is_pre_kickoff": is_pre_kickoff,
        "quality_status": quality_status,
        "source_name": source_name,
        "missing_rate": missing_rate,
        "update_status": update_status,
    }
    return blocks


def source_category_gaps(row: dict[str, Any], source: dict[str, Any]) -> list[dict[str, Any]]:
    """Only test fields a source is capable of supplying; post-match blocks wait for final."""
    blocks = row.get("_block_payloads") if isinstance(row.get("_block_payloads"), dict) else {}
    provided = source.get("provided_fields") if isinstance(source.get("provided_fields"), dict) else {}
    finished = str(row.get("match_status", "")).lower() in {"finished", "closed", "ended"}
    gaps = []
    for block_key in source.get("data_categories") or []:
        spec = DATA_BLOCKS.get(block_key)
        if not spec or (spec["phase"] == "post" and not finished):
            continue
        fields = provided.get(block_key, spec["fields"])
        missing = [field for field in fields if not _present((blocks.get(block_key) or {}).get(field))]
        if missing:
            gaps.append({"block": block_key, "missing_fields": missing})
    return gaps
