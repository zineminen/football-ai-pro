"""Bridge only fully evidenced adult men's fixtures into league-local training history.

A completed fixture is eligible only when team technical statistics, player
match statistics, pre-match player form, a complete pre-kickoff XI, a two-team
pre-match availability report, and verified pre-match odds are all present.
Incomplete fixtures remain quarantined; post-match observations are lagged
for future fixtures and never used as same-match pre-match inputs.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone, timedelta
from typing import Any

from sqlalchemy import select, or_

from app.database import SessionLocal
from app.leagues import get_league
from app.models_history import HistoricalMatchRecord
from app.models import OddsMarketSnapshot


COMPLETED = {"finished", "closed", "ended"}


def _present(value: Any) -> bool:
    return value not in (None, "", [], {})


def _aware(value: Any) -> datetime | None:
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


def _independent_result_sources(
    observations: list[dict[str, Any]], expected_score: tuple[int, int],
) -> tuple[bool, list[str]]:
    """Count distinct upstream publishers, not aliases sharing one publisher."""
    publishers: dict[str, tuple[str, tuple[int, int]]] = {}
    for observation in observations:
        if not isinstance(observation, dict):
            continue
        source = str(observation.get("source") or "")
        values = observation.get("data_values") or {}
        score = _score_pair(values.get("result_label")) if isinstance(values, dict) else None
        if not source or score is None:
            continue
        # Provider identifies the upstream publisher/repository. Domain is only
        # a fallback: multiple independent repositories may share raw.githubusercontent.com.
        publisher = str(
            observation.get("provider") or observation.get("domain") or source
        ).strip().casefold()
        publishers.setdefault(publisher, (source, score))
    scores = [value[1] for value in publishers.values()]
    names = sorted({value[0] for value in publishers.values()})
    agrees = bool(len(scores) >= 2 and len(set(scores)) == 1 and scores[0] == expected_score)
    return agrees, names


def _score_pair(value: Any) -> tuple[int, int] | None:
    if not isinstance(value, dict):
        return None
    home = value.get("home_score", value.get("home"))
    away = value.get("away_score", value.get("away"))
    if (isinstance(home, bool) or isinstance(away, bool)
            or not isinstance(home, (int, float)) or not isinstance(away, (int, float))
            or int(home) != home or int(away) != away or home < 0 or away < 0):
        return None
    return int(home), int(away)


def _stats_family(stats: Any) -> bool:
    if not isinstance(stats, dict):
        return False
    # Require a minimum technical-stat package from both sides. xG is retained
    # and used whenever the source actually supplies it, but is not fabricated
    # or treated as present merely because a provider advertises the field.
    required = ("shots", "shots_on_target", "corners", "possession")
    for metric in required:
        values = stats.get(metric)
        if not isinstance(values, dict):
            return False
        if not (_present(values.get("home")) and _present(values.get("away"))):
            return False
    return True

def _pre_match_technical_family(snapshot: Any) -> bool:
    """Accept verified bilateral pre-kickoff trends as usable model features."""
    if not isinstance(snapshot, dict):
        return False
    # These are the exact technical fields consumed by model_challenger's
    # pre-match feature context. The snapshot's source-date guard is validated
    # separately before this function is called.
    for metric in ("shots", "shots_on_target", "corners", "rolling_possession"):
        values = snapshot.get(metric)
        if not isinstance(values, dict):
            return False
        if not (_present(values.get("home")) and _present(values.get("away"))):
            return False
    return True


def _validated_pre_match_derived(payload: dict[str, Any], field: str, block_name: str, kickoff: datetime) -> dict[str, Any]:
    """Return only derived snapshots whose maximum source date is before kickoff."""
    value = payload.get(field)
    blocks = payload.get("_block_payloads") if isinstance(payload.get("_block_payloads"), dict) else {}
    if not isinstance(value, dict) or not value:
        value = blocks.get(block_name, {}) if isinstance(blocks, dict) else {}
    if not isinstance(value, dict) or not value:
        return {}
    # derive_pre_match_features stores its date guard at the payload root,
    # not inside each derived_* block. Read both locations; the old block-only
    # lookup rejected every correctly derived snapshot and silently discarded
    # the technical/player history before it reached training.
    max_date = value.get("_derived_max_input_match_date") or payload.get("derived_max_input_match_date")
    as_of = value.get("_derived_as_of_match_date") or payload.get("derived_as_of_match_date")
    try:
        max_day = datetime.fromisoformat(str(max_date)).date()
        as_of_day = datetime.fromisoformat(str(as_of)).date()
    except (TypeError, ValueError):
        return {}
    if max_day >= kickoff.date() or as_of_day > kickoff.date():
        return {}
    # Stamp the validated dates into the snapshot itself because both the
    # training-quality gate and feature builder consume raw_record snapshots.
    return {
        **value,
        "_derived_max_input_match_date": max_day.isoformat(),
        "_derived_as_of_match_date": as_of_day.isoformat(),
    }


def _has_player_form(value: dict[str, Any]) -> bool:
    """Require meaningful last-five appearance histories for both squads."""
    appearances = value.get("player_last10_appearances")
    if not isinstance(appearances, dict):
        return False
    for side in ("home", "away"):
        players = appearances.get(side)
        if not isinstance(players, list):
            return False
        usable_players = 0
        for player_rows in players:
            if not isinstance(player_rows, list) or len(player_rows) < 5:
                continue
            valid_rows = [
                item for item in player_rows[:10]
                if isinstance(item, dict)
                and _present(item.get("minutes"))
                and isinstance(item.get("starter"), bool)
            ]
            if len(valid_rows) >= 5:
                usable_players += 1
        if usable_players < 8:
            return False
    return True


def _materialize_block_evidence(payload: dict[str, Any]) -> dict[str, Any]:
    """Expose normalized training fields from the crawler's 20-block evidence store.

    Keep original block payloads intact for audit. Only copy observed values;
    never synthesize missing player identities, sides, timestamps, or odds.
    """
    result = dict(payload or {})
    blocks = result.get("_block_payloads")
    if not isinstance(blocks, dict):
        return result

    team_block = blocks.get("16_postmatch_team_stats")
    if isinstance(team_block, dict):
        team_stats = dict(result.get("postmatch_team_stats") or {})
        for field, value in team_block.items():
            if field not in {"pulled_at", "available_at", "source_name", "quality_status", "update_status"} and _present(value):
                old = team_stats.get(field)
                if isinstance(old, dict) and isinstance(value, dict):
                    team_stats[field] = {**value, **old}
                elif not _present(old):
                    team_stats[field] = value
        if team_stats:
            result["postmatch_team_stats"] = team_stats

    player_block = blocks.get("17_postmatch_player_stats")
    if isinstance(player_block, dict):
        rows = player_block.get("player_rows") or player_block.get("players")
        if isinstance(rows, list) and rows:
            existing_rows = result.get("postmatch_player_stats")
            result["postmatch_player_stats"] = _merge_evidence_json(
                existing_rows if isinstance(existing_rows, list) else [],
                rows, "postmatch_player_stats",
            )

    # Merge rolling pre-match feature blocks with root snapshots before
    # validating their source-date guards; neither location may hide the other.
    for block_name, field_name in (
        ("07_team_technical_trends", "derived_team_technical_trends"),
        ("08_player_form", "derived_player_form"),
    ):
        block_value = blocks.get(block_name)
        if isinstance(block_value, dict) and block_value:
            result[field_name] = _merge_evidence_json(
                result.get(field_name), block_value, field_name
            )

    lineup_block = blocks.get("10_lineup")
    if isinstance(lineup_block, dict):
        for field in (
            "lineup_confirmed", "lineup_observed_at", "lineup_source_status",
            "lineup_observation_status", "lineup_published_at", "formation",
            "starting_xi", "substitutes", "player_positions", "shirt_numbers",
            "captain", "absent_players", "injury_suspension_list",
            "availability_report", "availability_observed_at",
            "expected_starting_xi", "expected_lineup_status",
        ):
            if _present(lineup_block.get(field)):
                result[field] = _merge_evidence_json(
                    result.get(field), lineup_block[field], field
                )

    odds_block = blocks.get("14_odds")
    if isinstance(odds_block, dict):
        quotes = odds_block.get("verified_quotes") or odds_block.get("odds_quotes") or odds_block.get("pre_match_odds_quotes")
        if isinstance(quotes, list) and quotes:
            result["_odds_quotes"] = _merge_evidence_json(
                result.get("_odds_quotes") or [], quotes, "_odds_quotes"
            )
        opening = odds_block.get("opening_odds")
        if _present(opening):
            result["odds_opening"] = _merge_evidence_json(
                result.get("odds_opening"), opening, "odds_opening"
            )
    return result


def _normalized_player_match_stats(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Attach team attribution from the same-match roster when ESPN omits it.

    ESPN summary player rows can contain player IDs, minutes and starter flags
    while leaving team/team_id/side blank. The same response's roster is grouped
    by home/away; use that exact player-ID membership to fill attribution only.
    Post-match roster membership is never promoted to pre-match XI evidence.
    """
    payload = _materialize_block_evidence(payload)
    rows = payload.get("postmatch_player_stats")
    if not isinstance(rows, list):
        return []
    side_by_player: dict[str, str] = {}
    home_id = str(payload.get("home_team_id") or "")
    away_id = str(payload.get("away_team_id") or "")
    for field in ("starting_xi", "postmatch_official_lineup"):
        roster = payload.get(field)
        if not isinstance(roster, dict):
            continue
        for side in ("home", "away"):
            players = roster.get(side)
            if not isinstance(players, list):
                continue
            for player in players:
                if not isinstance(player, dict):
                    continue
                player_id = player.get("player_id") or player.get("id") or player.get("player")
                if player_id not in (None, ""):
                    side_by_player.setdefault(str(player_id), side)
    normalized: list[dict[str, Any]] = []
    for original in rows:
        if not isinstance(original, dict):
            continue
        player = dict(original)
        player_id = player.get("player_id") or player.get("id")
        side = str(player.get("side") or "").strip().lower()
        if side not in {"home", "away"}:
            player_team_id = str(player.get("team_id") or "")
            if player_team_id and home_id and player_team_id == home_id:
                side = "home"
            elif player_team_id and away_id and player_team_id == away_id:
                side = "away"
        if side not in {"home", "away"} and player_id not in (None, ""):
            side = side_by_player.get(str(player_id), "")
        if side in {"home", "away"}:
            player["side"] = side
            team_name = payload.get("home_team") if side == "home" else payload.get("away_team")
            if not _present(player.get("team")) and _present(team_name):
                player["team"] = team_name
        normalized.append(player)
    return normalized


def _has_complete_player_match_stats(value: Any) -> bool:
    if not isinstance(value, list):
        return False
    usable_players = set()
    starters = {"home": set(), "away": set()}
    for player in value:
        if not isinstance(player, dict):
            continue
        player_id = player.get("player_id") or player.get("id") or player.get("name")
        side_raw = str(player.get("side") or "").strip().lower()
        side = {"h": "home", "home": "home", "1": "home",
                "a": "away", "away": "away", "2": "away"}.get(side_raw)
        if side not in {"home", "away"}:
            continue
        if not player_id or not _present(player.get("name") or player.get("player_name")):
            continue
        if not _present(player.get("team")) or not _present(player.get("minutes")):
            continue
        if not isinstance(player.get("starter"), bool):
            continue
        player_key = (side, str(player_id))
        usable_players.add(player_key)
        if player.get("starter") is True:
            starters[side].add(str(player_id))
    return (
        len(usable_players) >= 18
        and len(starters["home"]) >= 8
        and len(starters["away"]) >= 8
    )


def _has_complete_starting_xi(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    for side in ("home", "away"):
        players = value.get(side)
        if not isinstance(players, list):
            return False
        identities = {
            str(player.get("player_id") or player.get("player") or player.get("player_name"))
            for player in players if isinstance(player, dict)
            and _present(player.get("player_id") or player.get("player") or player.get("player_name"))
        }
        if len(identities) < 11:
            return False
    return True


def _has_material_identity_conflict(
    conflicts: Any,
    observations: list[dict[str, Any]],
    league_key: str,
    corroborated_existing: bool,
) -> bool:
    # Import lazily to avoid the crawler/bridge module cycle.
    from app.services.web_crawler import _identity_team

    observations_by_source = {
        str(item.get("source")): item
        for item in observations if isinstance(item, dict) and item.get("source")
    }
    for conflict in conflicts if isinstance(conflicts, list) else []:
        if not isinstance(conflict, dict):
            continue
        field = conflict.get("field")
        prior_value, incoming_value = conflict.get("existing_value"), conflict.get("incoming_value")
        incoming_source = str(conflict.get("incoming_source") or "")
        incoming_observation = observations_by_source.get(incoming_source, {})
        incoming_identity = incoming_observation.get("field_values") or {}
        if field in {"home_team", "away_team"}:
            if _identity_team(prior_value, league_key) == _identity_team(incoming_value, league_key):
                continue
            return True
        if field == "result_label":
            prior_score, incoming_score = _score_pair(prior_value), _score_pair(incoming_value)
            if incoming_score is None or incoming_score == prior_score:
                continue
            return True
        if field == "kickoff_utc":
            if (incoming_identity.get("identity_only_date") is True
                    or incoming_identity.get("source_timezone_status") == "unknown_not_used_for_kickoff"):
                continue
            prior_time, incoming_time = _aware(prior_value), _aware(incoming_value)
            if prior_time is not None and incoming_time is not None and abs((prior_time - incoming_time).total_seconds()) <= 300:
                continue
            if corroborated_existing:
                continue
            return True
    return False


def _verified_odds_family(payload: dict[str, Any], kickoff: datetime) -> bool:
    quotes = payload.get("_odds_quotes") or []
    for quote in quotes:
        if not isinstance(quote, dict):
            continue
        raw = quote.get("raw") if isinstance(quote.get("raw"), dict) else {}
        timestamp = _aware(
            quote.get("source_quote_timestamp")
            or quote.get("captured_at")
            or raw.get("source_quote_timestamp")
            or raw.get("source_opening_timestamp")
            or raw.get("captured_at")
        )
        decimal_odds = quote.get("decimal_odds") if isinstance(quote.get("decimal_odds"), dict) else {}
        complete_1x2 = (
            quote.get("market_type") == "european_1x2"
            and all(_present(decimal_odds.get(side)) for side in ("home", "draw", "away"))
        )
        if timestamp is not None and timestamp < kickoff and complete_1x2:
            return True
        # Some licensed/public archives explicitly identify the first bookmaker
        # price as an opening quote but do not publish its exact clock time. Accept
        # only that labelled opening evidence; never fabricate a timestamp or infer
        # pre-match status from a generic post-match capture time.
        if (
            quote.get("source_marks_closing") is True
            and raw.get("quote_role") == "closing"
            and raw.get("source_quote_time_status") == "closing_confirmed_by_dataset_description_exact_time_not_published"
            and quote.get("market_type") == "european_1x2"
            and complete_1x2
        ):
            return True
        if (
            quote.get("source_marks_opening") is True
            and raw.get("quote_role") == "opening"
            and raw.get("source_quote_time_status") == "opening_confirmed_by_dataset_label_exact_time_not_published"
            and quote.get("market_type") == "european_1x2"
            and complete_1x2
        ):
            return True
    return False


def _merge_evidence_json(old: Any, new: Any, field: str | None = None) -> Any:
    """Merge independently collected evidence without overwriting verified values.

    Dict fields are merged recursively. Player/roster lists are joined by stable
    player identity so a later source can fill missing attributes without
    duplicating appearances. Conflicting populated scalar values are retained
    from the first deterministic source and remain visible in source conflicts.
    """
    if not _present(old):
        return new
    if not _present(new):
        return old
    if field in {"player_last5_appearances", "player_last10_appearances"} and isinstance(old, dict) and isinstance(new, dict):
        # These histories are positional arrays without stable player IDs.
        # Never concatenate them: that could count the same player twice and
        # falsely satisfy the minimum-eight-player training gate.
        def form_quality(value: Any) -> tuple[int, int, int]:
            if not isinstance(value, list):
                return (0, 0, 0)
            usable = 0
            rows_total = 0
            for history in value:
                if not isinstance(history, list):
                    continue
                valid = [
                    row for row in history if isinstance(row, dict)
                    and _present(row.get("minutes"))
                    and isinstance(row.get("starter"), bool)
                ]
                rows_total += len(valid)
                if len(valid) >= 5:
                    usable += 1
            return (usable, rows_total, len(value))
        selected = dict(old)
        for side in ("home", "away"):
            left, right = old.get(side), new.get(side)
            if not _present(left):
                selected[side] = right
            elif _present(right) and form_quality(right) > form_quality(left):
                selected[side] = right
        return selected
    if isinstance(old, dict) and isinstance(new, dict):
        merged = dict(old)
        for key, value in new.items():
            if not _present(value):
                continue
            merged[key] = _merge_evidence_json(merged.get(key), value, str(key))
        return merged
    if isinstance(old, list) and isinstance(new, list):
        if field in {"postmatch_player_stats", "player_rows", "players", "starting_xi", "expected_starting_xi", "substitutes"}:
            merged = list(old)
            positions = {}
            for index, item in enumerate(merged):
                if isinstance(item, dict):
                    identity = item.get("player_id") or item.get("id") or item.get("player") or item.get("player_name")
                    if identity not in (None, ""):
                        positions[str(identity)] = index
            for item in new:
                if not _present(item):
                    continue
                identity = None
                if isinstance(item, dict):
                    identity = item.get("player_id") or item.get("id") or item.get("player") or item.get("player_name")
                if identity not in (None, "") and str(identity) in positions:
                    index = positions[str(identity)]
                    merged[index] = _merge_evidence_json(merged[index], item)
                elif item not in merged:
                    if identity not in (None, ""):
                        positions[str(identity)] = len(merged)
                    merged.append(item)
            return merged
        merged = list(old)
        for item in new:
            if item not in merged:
                merged.append(item)
        return merged
    # Never let a later source silently replace a populated, potentially
    # conflicting value. The conflict itself is retained in _field_conflicts.
    return old


def _aggregate_canonical_evidence(
    anchor_payload: dict[str, Any], sibling_rows: list[Any], league_key: str,
) -> dict[str, Any]:
    """Aggregate evidence spread across quarantine rows for one canonical fixture."""
    from app.services.web_crawler import _identity_team

    result = dict(anchor_payload or {})
    anchor_home = _identity_team(result.get("home_team"), league_key)
    anchor_away = _identity_team(result.get("away_team"), league_key)
    evidence_fields = (
        "result_label", "match_status", "kickoff_utc", "competition",
        "postmatch_team_stats", "postmatch_player_stats",
        "postmatch_official_lineup", "official_match_report_lineup",
        "derived_player_form", "derived_team_technical_trends",
        "derived_as_of_match_date", "derived_max_input_match_date",
        "lineup_confirmed", "lineup_observed_at", "lineup_source_status",
        "lineup_observation_status", "lineup_published_at", "formation",
        "starting_xi", "substitutes", "player_positions", "shirt_numbers",
        "captain", "absent_players", "injury_suspension_list",
        "availability_report", "expected_starting_xi", "expected_lineup_status",
        "_odds_quotes", "_source_observations", "_field_conflicts",
        "_block_payloads", "goal_events", "event_timeline", "shot_map",
    )
    for sibling in sibling_rows:
        sibling_payload = sibling.payload if isinstance(sibling.payload, dict) else {}
        if sibling_payload.get("is_adult_competition") is not True:
            continue
        if (_identity_team(sibling_payload.get("home_team"), league_key) != anchor_home
                or _identity_team(sibling_payload.get("away_team"), league_key) != anchor_away):
            continue
        for field in evidence_fields:
            incoming = sibling_payload.get(field)
            if _present(incoming):
                result[field] = _merge_evidence_json(result.get(field), incoming, field)
    return result


def _merge_nonempty_json(
    old: Any, new: Any, path: str = "",
    conflicts: list[dict[str, Any]] | None = None,
    incoming_source: str = "public_crawler_multi_source",
    incoming_source_url: str | None = None,
    observed_at: str | None = None,
) -> Any:
    """Fill historical gaps while preserving old values and recording conflicts."""
    if old is None or old == "" or old == [] or old == {}:
        return new
    if new is None or new == "" or new == [] or new == {}:
        return old
    conflicts = conflicts if conflicts is not None else []
    if isinstance(old, dict) and isinstance(new, dict):
        merged = dict(old)
        for field, value in new.items():
            if value is None or value == "" or value == [] or value == {}:
                continue
            merged[field] = _merge_nonempty_json(
                merged.get(field), value, f"{path}.{field}" if path else str(field),
                conflicts, incoming_source, incoming_source_url, observed_at,
            )
        return merged
    if isinstance(old, list) and isinstance(new, list):
        merged = list(old)
        identity_fields = {"postmatch_player_stats", "player_rows", "players", "starting_xi", "expected_starting_xi", "substitutes"}
        if path.rsplit(".", 1)[-1] in identity_fields:
            for item in new:
                if not isinstance(item, dict):
                    if item not in merged:
                        merged.append(item)
                    continue
                identity = item.get("player_id") or item.get("id") or item.get("player")
                found = next((
                    index for index, previous in enumerate(merged)
                    if isinstance(previous, dict)
                    and identity not in (None, "")
                    and str(previous.get("player_id") or previous.get("id") or previous.get("player") or "") == str(identity)
                ), None)
                if found is None:
                    if item not in merged:
                        merged.append(item)
                else:
                    merged[found] = _merge_nonempty_json(
                        merged[found], item, f"{path}[{identity}]", conflicts,
                        incoming_source, incoming_source_url, observed_at,
                    )
            return merged
        for item in new:
            if item not in merged:
                merged.append(item)
        return merged
    if old != new:
        conflict = {
            "field": path or "raw_record",
            "existing_value": old,
            "incoming_value": new,
            "incoming_source": incoming_source,
            "incoming_source_url": incoming_source_url,
            "observed_at": observed_at,
            "resolution": "existing_value_retained_pending_independent_verification",
        }
        if conflict not in conflicts:
            conflicts.append(conflict)
    return old



def _persist_identity_verified_partial(
    db: Any,
    league_key: str,
    dataset_key: str,
    crawler: Any,
    payload: dict[str, Any],
    canonical_key: str,
    home: str,
    away: str,
    home_id: str,
    away_id: str,
    kickoff: datetime | None,
    existing: Any = None,
    reason: str = "strict_training_evidence_pending",
) -> bool:
    """Save identity-verified fixture evidence before result/feature gates.

    This is an audit mirror only: it never admits a row to training and never
    invents a kickoff or score. A later corroborated pass upgrades the same
    canonical row in place.
    """
    if (
        not getattr(crawler, "canonical_identity_checked", False)
        or not canonical_key or not home or not away
        or not home_id or not away_id or home_id == away_id
        or payload.get("is_adult_competition") is not True
    ):
        return False

    provider_id = "crawler:" + hashlib.sha256(
        canonical_key.encode("utf-8")
    ).hexdigest()[:56]
    if existing is None:
        existing = db.scalar(select(HistoricalMatchRecord).where(
            HistoricalMatchRecord.league_key == league_key,
            HistoricalMatchRecord.provider_match_id == provider_id,
        ))

    observations = [
        item for item in (payload.get("_source_observations") or [])
        if isinstance(item, dict)
    ]
    partial_raw = {
        "canonical_match_key": canonical_key,
        "crawler_record_id": crawler.id,
        "identity_verified": True,
        "partial_evidence": True,
        "kickoff_precision": payload.get("kickoff_precision"),
        "kickoff_source": payload.get("kickoff_source"),
        "source_observations": observations,
        "source_names": sorted({
            str(item.get("source")) for item in observations if item.get("source")
        }),
        "source_urls": sorted({
            str(item.get("source_url")) for item in observations if item.get("source_url")
        }),
        "canonical_data_blocks": payload.get("_block_payloads") or {},
        "data_block_manifest_version": "football-ai-pro-20-block-v1",
        "crawler_payload": payload,
        "field_conflicts": payload.get("_field_conflicts") or [],
        "training_admission_policy": (
            "six mandatory evidence families; partial records are never trainable"
        ),
    }
    old_raw = dict(existing.raw_record or {}) if existing is not None else {}
    conflicts = list(old_raw.get("_field_conflicts") or [])
    latest = max(
        observations,
        key=lambda item: str(item.get("observed_at") or ""),
        default={},
    )
    merged_raw = _merge_nonempty_json(
        old_raw, partial_raw, conflicts=conflicts,
        incoming_source=str(latest.get("source") or crawler.source_name or "public_crawler"),
        incoming_source_url=latest.get("source_url") or crawler.source_url,
        observed_at=str(latest.get("observed_at") or crawler.pulled_at or datetime.now(timezone.utc).isoformat()),
    )
    if conflicts:
        merged_raw["_field_conflicts"] = conflicts

    now = datetime.now(timezone.utc)
    fingerprint = hashlib.sha256(
        (canonical_key + "|identity-verified-partial").encode("utf-8")
    ).hexdigest()
    if existing is None:
        existing = HistoricalMatchRecord(
            league_key=league_key,
            dataset_key=dataset_key,
            provider_match_id=provider_id,
            kickoff_utc=kickoff,
            home_team_id=home_id,
            home_team=home,
            away_team_id=away_id,
            away_team=away,
            home_score=None,
            away_score=None,
            match_status=str(payload.get("match_status") or "unknown").lower(),
            source="public_crawler_multi_source",
            evidence_status="partial_enrichment",
            validation_status="quarantined",
            training_eligible=False,
            quarantine_reasons=[reason],
            record_fingerprint=fingerprint,
            raw_record=merged_raw,
            observed_at=now,
        )
        db.add(existing)
    else:
        existing.raw_record = merged_raw
        existing.kickoff_utc = existing.kickoff_utc or kickoff
        existing.home_team_id = existing.home_team_id or home_id
        existing.home_team = existing.home_team or home
        existing.away_team_id = existing.away_team_id or away_id
        existing.away_team = existing.away_team or away
        existing.match_status = existing.match_status or str(payload.get("match_status") or "unknown").lower()
        existing.training_eligible = bool(existing.training_eligible)
        if existing.validation_status != "accepted":
            existing.validation_status = "quarantined"
        if not existing.evidence_status or existing.evidence_status == "partial_enrichment":
            existing.evidence_status = "partial_enrichment"
        existing.quarantine_reasons = sorted(set(
            list(existing.quarantine_reasons or []) + [reason]
        ))
        existing.record_fingerprint = fingerprint
        existing.observed_at = now
    crawler.reviewed_at = now
    crawler.review_note = "Identity-verified partial evidence saved; result and six-family training gates remain enforced."
    return True

def _verified_archive_quote_timestamp(raw_odds: dict[str, Any], captured_at: datetime, kickoff: datetime) -> str | None:
    """Validate the bookmaker's quote time, not the later archive ingestion time."""
    quote_time = (
        raw_odds.get("source_quote_timestamp")
        or raw_odds.get("source_opening_timestamp")
        or captured_at.isoformat()
    )
    parsed_quote_time = _aware(quote_time)
    if parsed_quote_time is None or parsed_quote_time >= kickoff:
        return None
    return str(quote_time)


def promote_completed_crawler_history(
    league_key: str,
    record_ids: set[int] | list[int] | None = None,
    max_records: int | None = None,
) -> dict[str, int]:
    """Promote touched, result-verified fixtures; preserve optional enrichment evidence."""
    key = league_key.upper()
    league = get_league(key)
    if not league or not league.get("dataset"):
        return {"history_promoted": 0, "history_skipped_quality": 0, "history_skipped_identity": 0, "history_partial_enrichment": 0}
    from app.services.web_crawler import CrawlerRecord, _identity_team, YOUTH_MARKERS

    promoted = skipped_quality = skipped_identity = partial_enrichment = 0
    now = datetime.now(timezone.utc)
    with SessionLocal() as db:
        # Select the bounded quarantine workset first, then fetch only history
        # rows that can match those canonical fixtures. Never materialize every
        # historical row for a league during a complement pass.
        row_query = select(CrawlerRecord.id).where(
            CrawlerRecord.league_key == key,
            CrawlerRecord.status == "quarantined",
            CrawlerRecord.canonical_match_key.is_not(None),
        )
        if record_ids is not None:
            selected_ids = sorted({int(item) for item in record_ids if item is not None})
            if not selected_ids:
                return {"history_promoted": 0, "history_skipped_quality": 0, "history_skipped_identity": 0, "history_partial_enrichment": 0}
            row_query = row_query.where(CrawlerRecord.id.in_(selected_ids))
        else:
            # Drain untouched rows and retry stale partial evidence only.
            retry_cutoff = now - timedelta(hours=6)
            row_query = row_query.where(or_(
                CrawlerRecord.reviewed_at.is_(None),
                CrawlerRecord.reviewed_at < retry_cutoff,
                CrawlerRecord.review_note.like("Evidence remains in quarantine%"),
            ))
            if max_records is not None:
                row_query = row_query.limit(max(1, int(max_records)))
        row_ids = db.scalars(row_query.order_by(CrawlerRecord.id.asc())).all()
        if not row_ids:
            return {"history_promoted": 0, "history_skipped_quality": 0, "history_skipped_identity": 0, "history_partial_enrichment": 0}

        candidate_identity_rows = db.execute(
            select(CrawlerRecord.canonical_match_key, CrawlerRecord.payload)
            .where(CrawlerRecord.id.in_(row_ids))
        ).all()
        candidate_match_keys = sorted({
            str(match_key) for match_key, _payload in candidate_identity_rows if match_key
        })
        legacy_provider_keys = set()
        for match_key, _payload in candidate_identity_rows:
            parts = str(match_key or "").split(":")
            if len(parts) >= 4:
                legacy_provider_keys.add(
                    f"{str(league.get('dataset') or key).lower().replace('_', '-')}:"
                    f"{parts[1]}:{parts[2]}:{parts[3]}"
                )

        history_query = select(
            HistoricalMatchRecord.id,
            HistoricalMatchRecord.home_team_id, HistoricalMatchRecord.home_team,
            HistoricalMatchRecord.away_team_id, HistoricalMatchRecord.away_team,
            HistoricalMatchRecord.provider_match_id,
            HistoricalMatchRecord.validation_status,
            HistoricalMatchRecord.raw_record["canonical_match_key"].as_string().label("canonical_match_key"),
        ).where(
            HistoricalMatchRecord.league_key == key,
            HistoricalMatchRecord.validation_status == "accepted",
            or_(
                HistoricalMatchRecord.provider_match_id.in_(sorted(legacy_provider_keys))
                if legacy_provider_keys else False,
                HistoricalMatchRecord.raw_record["canonical_match_key"].as_string().in_(candidate_match_keys)
                if candidate_match_keys else False,
            ),
        )
        prior_history = db.execute(history_query).all()
        team_ids = {}
        history_by_provider_id = {}
        history_by_canonical_key = {}
        for history_id, home_team_id, home_team, away_team_id, away_team, provider_match_id, validation_status, history_canonical_key in prior_history:
            if home_team and home_team_id:
                team_ids.setdefault(_identity_team(home_team, key), home_team_id)
            if away_team and away_team_id:
                team_ids.setdefault(_identity_team(away_team, key), away_team_id)
            if provider_match_id:
                history_by_provider_id.setdefault(str(provider_match_id), int(history_id))
            if history_canonical_key:
                history_by_canonical_key.setdefault(str(history_canonical_key), int(history_id))
        # Full JSON evidence can be large; process a bounded set of crawler rows
        # and commit each chunk instead of retaining every ORM payload at once.
        for batch_start in range(0, len(row_ids), 25):
            batch_ids = row_ids[batch_start:batch_start + 25]
            rows = db.scalars(
                select(CrawlerRecord).where(CrawlerRecord.id.in_(batch_ids))
                .order_by(CrawlerRecord.id.asc())
            ).all()
            batch_match_keys = sorted({
                str(row.canonical_match_key) for row in rows
                if row.canonical_match_key
            })
            # A fixture may have multiple legacy/source-specific quarantine rows.
            # Load all same-key evidence together, not merely the selected batch:
            # otherwise evidence split across rows or batch boundaries is invisible.
            sibling_rows = db.scalars(select(CrawlerRecord).where(
                CrawlerRecord.league_key == key,
                CrawlerRecord.canonical_match_key.in_(batch_match_keys),
                CrawlerRecord.status.in_(("quarantined", "review_accepted", "training_promoted")),
            ).order_by(CrawlerRecord.id.asc())).all() if batch_match_keys else []
            siblings_by_match: dict[str, list[Any]] = {}
            for sibling in sibling_rows:
                siblings_by_match.setdefault(str(sibling.canonical_match_key), []).append(sibling)
            exact_kickoff_by_match = {}
            for sibling in sibling_rows:
                row_payload = sibling.payload if isinstance(sibling.payload, dict) else {}
                if row_payload.get("kickoff_precision") == "provider_exact":
                    exact_kickoff = _aware(row_payload.get("kickoff_utc"))
                    if exact_kickoff is not None and sibling.canonical_match_key:
                        exact_kickoff_by_match[str(sibling.canonical_match_key)] = exact_kickoff
            odds_by_match: dict[str, list[dict[str, Any]]] = {}
            if batch_match_keys:
                odds_rows = db.scalars(select(OddsMarketSnapshot).where(
                    OddsMarketSnapshot.league_key == key,
                    OddsMarketSnapshot.canonical_match_key.in_(batch_match_keys),
                    OddsMarketSnapshot.quality_status.in_(("accessible", "opening_observed")),
                ).order_by(OddsMarketSnapshot.captured_at.asc())).all()
                for odds_row in odds_rows:
                    if not odds_row.captured_at or not odds_row.kickoff_utc:
                        continue
                    captured_at = _aware(odds_row.captured_at)
                    odds_kickoff = _aware(odds_row.kickoff_utc)
                    match_key = str(odds_row.canonical_match_key)
                    reference_kickoff = exact_kickoff_by_match.get(match_key) or odds_kickoff
                    if captured_at is None or odds_kickoff is None or reference_kickoff is None:
                        continue
                    if abs((reference_kickoff - odds_kickoff).total_seconds()) > 36 * 60 * 60:
                        continue
                    raw_odds = odds_row.raw_payload or {}
                    quote_time = _verified_archive_quote_timestamp(
                        raw_odds, captured_at, reference_kickoff
                    )
                    if quote_time is None:
                        continue
                    quote = {
                        "bookmaker": odds_row.bookmaker,
                        "market_type": odds_row.market_type,
                        "handicap_line": odds_row.handicap_line,
                        "decimal_odds": odds_row.decimal_odds or {},
                        "captured_at": captured_at.isoformat(),
                        "source_quote_timestamp": quote_time,
                        "source_marks_opening": odds_row.snapshot_stage == "opening",
                        "raw": {**raw_odds, "snapshot_stage": odds_row.snapshot_stage, "quality_status": odds_row.quality_status, "source_quote_timestamp": quote_time},
                    }
                    odds_by_match.setdefault(str(odds_row.canonical_match_key), []).append(quote)

            processed_match_keys: set[str] = set()
            for selected_crawler in rows:
                canonical_key = str(selected_crawler.canonical_match_key or "")
                if canonical_key in processed_match_keys:
                    continue
                processed_match_keys.add(canonical_key)
                same_match_rows = siblings_by_match.get(canonical_key, [selected_crawler])
                # Prefer the verified adult first-team result row as the identity
                # anchor; historical-only supplement rows may contribute evidence
                # only after adult/team identity is independently established.
                crawler = next((
                    item for item in same_match_rows
                    if isinstance(item.payload, dict)
                    and item.payload.get("is_adult_competition") is True
                    and item.payload.get("historical_only") is not True
                    and str(item.payload.get("match_status") or "").lower() in COMPLETED
                ), selected_crawler)
                anchor_payload = dict(crawler.payload or {})
                payload = _aggregate_canonical_evidence(
                    anchor_payload, same_match_rows, key
                )
                payload = _materialize_block_evidence(payload)
                if payload.get("is_adult_competition") is not True:
                    crawler.reviewed_at = now
                    crawler.review_note = "Excluded: competition is not verified adult first-team football."
                    continue
                if str(payload.get("match_status") or "").lower() not in COMPLETED:
                    crawler.reviewed_at = now
                    crawler.review_note = "Deferred: fixture does not have a verified completed status."
                    continue
                if YOUTH_MARKERS.search(" ".join(str(payload.get(k) or "") for k in ("competition", "home_team", "away_team"))):
                    crawler.reviewed_at = now
                    crawler.review_note = "Excluded: youth competition or team marker detected."
                    continue
                home, away = str(payload.get("home_team") or "").strip(), str(payload.get("away_team") or "").strip()
                home_key, away_key = _identity_team(home, key), _identity_team(away, key)
                home_id, away_id = team_ids.get(home_key, home_key), team_ids.get(away_key, away_key)
                kickoff = _aware(payload.get("kickoff_utc"))
                label = payload.get("result_label") if isinstance(payload.get("result_label"), dict) else {}
                score = _score_pair(label)
                canonical_parts = str(crawler.canonical_match_key or "").split(":")
                try:
                    match_day = datetime.fromisoformat(canonical_parts[1]).date()
                except (IndexError, ValueError):
                    try:
                        match_day = datetime.fromisoformat(str(payload.get("match_date"))).date()
                    except (TypeError, ValueError):
                        match_day = kickoff.date() if kickoff is not None else None

                # Historical ESPN summaries often carry a calendar date but no
                # kickoff clock. Reuse an already accepted same-league fixture only
                # when date, both teams and final score identify exactly one row.
                # This is an enrichment join, not a fabricated kickoff timestamp.
                canonical = str(crawler.canonical_match_key or "")
                # Prefer the exact canonical fixture key already attached to an
                # accepted history row. Team-ID/date fallback alone can miss the
                # same match when one source has provider IDs and another only
                # has normalized team names.
                existing = None
                existing_id = None
                if match_day and home_key and away_key:
                    # Older history imports encode canonical fixture identity in
                    # provider_match_id (league-slug:date:home:away), not raw_record.
                    # Resolve that established key before slower fuzzy matching.
                    legacy_key = (
                        f"{str(league.get('dataset') or key).lower().replace('_', '-')}:"
                        f"{match_day.isoformat()}:{home_key}:{away_key}"
                    )
                    existing_id = history_by_provider_id.get(legacy_key)
                if existing_id is None and canonical:
                    existing_id = history_by_canonical_key.get(canonical)
                if existing_id is not None:
                    existing = db.get(HistoricalMatchRecord, existing_id)
                if existing is None and home_id and away_id and home_id != away_id and score and match_day:
                    day_start = datetime.combine(match_day, datetime.min.time(), tzinfo=timezone.utc) - timedelta(days=1)
                    day_end = day_start + timedelta(days=3)
                    # Legacy imported history often has no crawler canonical key
                    # and provider team IDs differ across sources. Narrow by league,
                    # date and exact score, then verify both normalized team names.
                    existing_candidates = db.scalars(select(HistoricalMatchRecord).where(
                        HistoricalMatchRecord.league_key == key,
                        HistoricalMatchRecord.kickoff_utc >= day_start,
                        HistoricalMatchRecord.kickoff_utc < day_end,
                        HistoricalMatchRecord.home_score == score[0],
                        HistoricalMatchRecord.away_score == score[1],
                        HistoricalMatchRecord.validation_status == "accepted",
                    ).order_by(HistoricalMatchRecord.id.asc())).all()
                    matching_candidates = [
                        candidate for candidate in existing_candidates
                        if _identity_team(candidate.home_team, key) == home_key
                        and _identity_team(candidate.away_team, key) == away_key
                    ]
                    existing = matching_candidates[0] if len(matching_candidates) == 1 else None
                if kickoff is None and existing is not None:
                    kickoff = existing.kickoff_utc
                elif (
                    existing is not None
                    and kickoff is not None
                    and payload.get("kickoff_precision") == "provider_exact"
                    and existing.kickoff_utc is not None
                    and _aware(existing.kickoff_utc) is not None
                    and abs((kickoff - _aware(existing.kickoff_utc)).total_seconds()) <= 36 * 60 * 60
                ):
                    # Replace only a date-only/placeholder archive time with a
                    # provider-published exact kickoff; never infer a clock time.
                    existing.kickoff_utc = kickoff
                if not (home_id and away_id and home_id != away_id):
                    skipped_identity += 1
                    crawler.reviewed_at = now
                    crawler.review_note = "Held: canonical team identity is missing or conflicting."
                    continue
                if not kickoff or not score:
                    saved_partial = _persist_identity_verified_partial(
                        db, key, str(league["dataset"]), crawler, payload, canonical,
                        home, away, home_id, away_id, kickoff, existing,
                        "verified_kickoff_or_final_score_missing",
                    )
                    if saved_partial:
                        partial_enrichment += 1
                    else:
                        skipped_identity += 1
                        crawler.reviewed_at = now
                        crawler.review_note = "Held: canonical identity has not been independently verified."
                    continue
                existing_score = (
                    (int(existing.home_score), int(existing.away_score))
                    if existing is not None else None
                )
                corroborated_existing = bool(
                    existing_score == score
                    and existing is not None
                    and existing.source != "public_crawler_multi_source"
                )

                observations = [
                    item for item in (payload.get("_source_observations") or [])
                    if isinstance(item, dict) and item.get("source")
                    and str(item.get("provider") or item.get("source") or "").lower() != "football-data.co.uk"
                ]
                source_scores_agree, source_names = _independent_result_sources(observations, score)
                if not (corroborated_existing or source_scores_agree):
                    saved_partial = _persist_identity_verified_partial(
                        db, key, str(league["dataset"]), crawler, payload, canonical,
                        home, away, home_id, away_id, kickoff, existing,
                        "final_result_not_independently_corroborated",
                    )
                    if saved_partial:
                        partial_enrichment += 1
                    else:
                        skipped_identity += 1
                        crawler.reviewed_at = now
                        crawler.review_note = "Held: final result lacks independent corroboration and canonical identity is unverified."
                    continue
                conflicts = payload.get("_field_conflicts") or []
                if _has_material_identity_conflict(conflicts, observations, key, corroborated_existing):
                    skipped_identity += 1
                    crawler.reviewed_at = now
                    crawler.review_note = "Held: material match identity or result conflict remains unresolved."
                    continue

                # Odds live in a normalized table; join exact canonical fixtures only.
                linked_odds = odds_by_match.get(str(crawler.canonical_match_key or ""), [])
                if linked_odds:
                    payload["_odds_quotes"] = list(payload.get("_odds_quotes") or []) + linked_odds
                stats = payload.get("postmatch_team_stats")
                player_stats = _normalized_player_match_stats(payload)
                pre_match_player_form = _validated_pre_match_derived(payload, "derived_player_form", "08_player_form", kickoff)
                pre_match_team_trends = _validated_pre_match_derived(payload, "derived_team_technical_trends", "07_team_technical_trends", kickoff)
                postmatch_stats_complete = _stats_family(stats)
                prematch_trends_complete = _pre_match_technical_family(pre_match_team_trends)
                lineup_timestamp_kind = "provider_publication"
                lineup_raw_time = payload.get("lineup_published_at")
                if not lineup_raw_time:
                    lineup_raw_time = payload.get("lineup_observed_at")
                    lineup_timestamp_kind = "collector_observation"
                lineup_time = _aware(lineup_raw_time)
                lineup_time_evidence_valid = (
                    lineup_timestamp_kind == "provider_publication"
                    or payload.get("lineup_source_status")
                    == "third_party_complete_team_sheets_observed_before_kickoff"
                )
                official_lineup = payload.get("postmatch_official_lineup") or payload.get("official_match_report_lineup") or {}
                official_lineup_status = str(
                    official_lineup.get("source_status") or official_lineup.get("lineup_source_status") or ""
                ).lower() if isinstance(official_lineup, dict) else ""
                official_lineup_valid = (
                    isinstance(official_lineup, dict)
                    and official_lineup_status in {"official_confirmed", "official_match_report", "official_postmatch_report"}
                    and bool(official_lineup.get("source_url") or official_lineup.get("official_source_url"))
                    and _has_complete_starting_xi(official_lineup.get("starting_xi"))
                )
                verified_lineup = official_lineup_valid or (
                    payload.get("lineup_confirmed") is True
                    and lineup_time is not None
                    and lineup_time_evidence_valid
                    and lineup_time < kickoff
                    and _has_complete_starting_xi(payload.get("starting_xi"))
                )
                availability_report = payload.get("availability_report") or {}
                availability_time = _aware(availability_report.get("observed_at"))
                availability_teams = availability_report.get("teams") or {}
                pre_match_availability_complete = (
                    availability_report.get("source_status") == "third_party_reported"
                    and isinstance(availability_teams, dict)
                    and all(
                        isinstance(availability_teams.get(side), dict)
                        and availability_teams[side].get("status") == "third_party_reported"
                        and (
                            _aware(availability_teams[side].get("observed_at")) or availability_time
                        ) is not None
                        and (
                            _aware(availability_teams[side].get("observed_at")) or availability_time
                        ) < kickoff
                        for side in ("home", "away")
                    )
                )
                feature_families = {
                    "team_stats_minimum_package": postmatch_stats_complete,
                    "team_stats_source": (
                        "same_match_postmatch_stats_lagged_for_future_fixtures"
                        if postmatch_stats_complete else "missing"
                    ),
                    "pre_match_technical_trends": prematch_trends_complete,
                    "xg_available": (
                        isinstance(stats, dict) and isinstance(stats.get("xg"), dict)
                        and _present(stats["xg"].get("home")) and _present(stats["xg"].get("away"))
                    ),
                    "verified_pre_match_odds": _verified_odds_family(payload, kickoff),
                    "player_match_stats": _has_complete_player_match_stats(player_stats),
                    "pre_match_player_form": _has_player_form(pre_match_player_form),
                    "player_state_evidence": (
                        _has_player_form(pre_match_player_form)
                        or _has_complete_player_match_stats(player_stats)
                    ),
                    "player_state_evidence_source": (
                        "verified_pre_match_form"
                        if _has_player_form(pre_match_player_form)
                        else "same_match_postmatch_performance_label"
                        if _has_complete_player_match_stats(player_stats)
                        else "missing"
                    ),
                    "pre_match_lineup": verified_lineup,
                    "pre_match_availability": pre_match_availability_complete,
                }
                feature_families["strict_training_eligible"] = all((
                    feature_families["team_stats_minimum_package"],
                    feature_families["player_match_stats"],
                    feature_families["player_state_evidence"],
                    feature_families["pre_match_lineup"],
                    feature_families["pre_match_availability"],
                    feature_families["verified_pre_match_odds"],
                ))
                strict_eligible = bool(feature_families["strict_training_eligible"])
                if not strict_eligible:
                    # Persist useful partial enrichment into history, but keep the
                    # match quarantined until all six evidence families pass.
                    pass

                provider_id = "crawler:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:56]
                if existing is None:
                    existing = db.scalar(select(HistoricalMatchRecord).where(
                        HistoricalMatchRecord.league_key == key,
                        HistoricalMatchRecord.provider_match_id == provider_id,
                    ))
                source_names = sorted(set(source_names))
                pre_match_lineup = {
                    field: payload.get(field) for field in (
                        "lineup_confirmed", "lineup_published_at", "lineup_observed_at",
                        "lineup_source_status", "lineup_observation_status", "formation",
                        "starting_xi", "substitutes", "absent_players",
                        "injury_suspension_list", "expected_starting_xi",
                    ) if _present(payload.get(field))
                } if verified_lineup else {}
                raw = {
                    "canonical_match_key": canonical,
                    "crawler_record_id": crawler.id,
                    "kickoff_precision": payload.get("kickoff_precision"),
                    "kickoff_source": payload.get("kickoff_source"),
                    "source_names": source_names,
                    "source_observations": observations,
                    "source_urls": sorted({str(item.get("source_url")) for item in observations if item.get("source_url")}),
                    # Preserve the complete 20-block evidence package, including
                    # blocks not currently consumed by the six-family training gate.
                    # This lets future collection passes complement history without
                    # losing venue/referee/table/workload/market/event/shot-map data.
                    "canonical_data_blocks": payload.get("_block_payloads") or {},
                    "data_block_manifest_version": "football-ai-pro-20-block-v1",
                    "postmatch_team_stats": stats,
                    "postmatch_player_stats": player_stats,
                    "postmatch_official_lineup": official_lineup if official_lineup_valid else {},
                    "pre_match_player_form": pre_match_player_form,
                    "pre_match_team_technical_trends": pre_match_team_trends,
                    "event_timeline": payload.get("event_timeline") or payload.get("goal_events"),
                    "shot_map": payload.get("shot_map"),
                    "pre_match_odds_quotes": [
                        quote for quote in (payload.get("_odds_quotes") or [])
                        if isinstance(quote, dict) and _verified_odds_family({"_odds_quotes": [quote]}, kickoff)
                    ],
                    "pre_match_lineup": pre_match_lineup,
                    "pre_match_availability": availability_report if pre_match_availability_complete else {},
                    "feature_quality": feature_families,
                    "training_admission_policy": "complete_team_technical_stats AND complete_player_match_stats AND (pre_match_player_form OR same_match_postmatch_player_performance_label) AND verified_pre_match_XI AND pre_match_availability_for_both_teams AND verified_pre_match_odds",
                    "player_state_evidence_source": feature_families["player_state_evidence_source"],
                    "feature_timing_policy": "same_match_postmatch_player_stats_are_labels_only; lagged_for_later_fixtures; never same_match_pre_match_inputs",
                }
                record_values = {
                    "dataset_key": league["dataset"],
                    "kickoff_utc": kickoff,
                    "home_team_id": home_id,
                    "home_team": home,
                    "away_team_id": away_id,
                    "away_team": away,
                    "home_score": score[0],
                    "away_score": score[1],
                    "match_status": str(payload.get("match_status")).lower(),
                    "source": "public_crawler_multi_source",
                    "evidence_status": "result_history_match" if corroborated_existing else "cross_checked",
                    "validation_status": "accepted",
                    "training_eligible": strict_eligible,
                    "quarantine_reasons": [] if strict_eligible else [
                        "missing_training_evidence:" + family
                        for family in (
                            "team_stats_minimum_package", "player_match_stats",
                            "player_state_evidence", "pre_match_lineup",
                            "pre_match_availability", "verified_pre_match_odds",
                        ) if not feature_families.get(family)
                    ],
                    "record_fingerprint": hashlib.sha256(
                        (canonical + "|" + str(score[0]) + "|" + str(score[1])).encode("utf-8")
                    ).hexdigest(),
                    "raw_record": raw,
                    "observed_at": now,
                }
                # Combine all evidence for this exact fixture in memory first.
                # Incomplete historical records must remain in quarantine; only
                # the fully qualified aggregate is written to the history table.
                old_raw = dict(existing.raw_record or {}) if existing is not None else {}
                incoming_observations = raw.get("source_observations") or []
                latest_observation = max(
                    (item for item in incoming_observations if isinstance(item, dict)),
                    key=lambda item: str(item.get("observed_at") or ""),
                    default={},
                )
                merge_conflicts = list(old_raw.get("_field_conflicts") or [])
                for item in (raw.get("_field_conflicts") or []):
                    if item not in merge_conflicts:
                        merge_conflicts.append(item)
                merged_raw = _merge_nonempty_json(
                    old_raw, raw, conflicts=merge_conflicts,
                    incoming_source=str(latest_observation.get("source") or "public_crawler_multi_source"),
                    incoming_source_url=latest_observation.get("source_url"),
                    observed_at=str(latest_observation.get("observed_at") or now.isoformat()),
                )
                if merge_conflicts:
                    merged_raw["_field_conflicts"] = merge_conflicts
                from types import SimpleNamespace
                from app.services.league_model import _training_data_quality
                if (existing is not None and existing.home_score is not None
                        and existing.away_score is not None
                        and (int(existing.home_score), int(existing.away_score)) != score):
                    skipped_identity += 1
                    crawler.reviewed_at = now
                    crawler.review_note = "Held: existing historical result conflicts with the incoming verified result."
                    continue
                strict_eligible = _training_data_quality(SimpleNamespace(
                    kickoff_utc=(existing.kickoff_utc if existing is not None else None) or kickoff,
                    home_team_id=(existing.home_team_id if existing is not None else None) or home_id,
                    away_team_id=(existing.away_team_id if existing is not None else None) or away_id,
                    home_score=(existing.home_score if existing is not None else None)
                        if (existing is not None and existing.home_score is not None) else score[0],
                    away_score=(existing.away_score if existing is not None else None)
                        if (existing is not None and existing.away_score is not None) else score[1],
                    raw_record=merged_raw,
                ))[0]
                if not strict_eligible:
                    skipped_quality += 1
                    partial_enrichment += 1
                    # Persist verified partial evidence as a non-training history
                    # mirror. The crawler row remains quarantined and the history
                    # marker stays false until all six independent evidence gates
                    # pass. This is what allows later collection passes to build on
                    # previously captured blocks instead of starting from zero.
                    record_values["training_eligible"] = False
                    record_values["raw_record"] = merged_raw
                    record_values["quarantine_reasons"] = record_values["quarantine_reasons"] or [
                        "strict_training_quality_gate_not_passed"
                    ]
                    if existing is None:
                        record_values["validation_status"] = "quarantined"
                        record_values["evidence_status"] = "partial_enrichment"
                        existing = HistoricalMatchRecord(
                            league_key=key, provider_match_id=provider_id, **record_values
                        )
                        db.add(existing)
                    else:
                        existing.raw_record = merged_raw
                        existing.training_eligible = False
                        existing.quarantine_reasons = record_values["quarantine_reasons"]
                        existing.record_fingerprint = record_values["record_fingerprint"]
                        existing.observed_at = now
                        # Preserve an already accepted result identity; only the
                        # training admission remains blocked by missing features.
                        if existing.validation_status != "accepted":
                            existing.validation_status = "quarantined"
                        if existing.evidence_status not in (
                            "official_confirmed", "user_screenshot_confirmed",
                            "independently_cross_checked", "cross_checked",
                            "result_history_match", "independent_result_source_and_accepted_history_match",
                        ):
                            existing.evidence_status = "partial_enrichment"
                    for sibling in same_match_rows:
                        sibling.status = "quarantined"
                        sibling.review_note = "Partial evidence saved to history; fixture remains quarantined until all six strict training evidence families pass."
                        sibling.reviewed_at = now
                    continue
                record_values["training_eligible"] = True
                record_values["quarantine_reasons"] = []
                record_values["raw_record"] = merged_raw
                if existing is None:
                    existing = HistoricalMatchRecord(
                        league_key=key, provider_match_id=provider_id, **record_values
                    )
                    db.add(existing)
                else:
                    # The canonical-key join lets existing history and crawler
                    # evidence complete one another without overwriting populated
                    # fields or weakening source/timestamp validation.
                    existing.raw_record = merged_raw
                    existing.kickoff_utc = existing.kickoff_utc or kickoff
                    existing.home_team_id = existing.home_team_id or home_id
                    existing.away_team_id = existing.away_team_id or away_id
                    existing.home_score = existing.home_score if existing.home_score is not None else score[0]
                    existing.away_score = existing.away_score if existing.away_score is not None else score[1]
                    existing.match_status = str(payload.get("match_status")).lower()
                    existing.source = "public_crawler_multi_source"
                    existing.evidence_status = ("independent_result_source_and_accepted_history_match" if corroborated_existing else "independently_cross_checked")
                    existing.validation_status = "accepted"
                    existing.training_eligible = True
                    existing.quarantine_reasons = []
                    existing.record_fingerprint = record_values["record_fingerprint"]
                    existing.observed_at = now
                for sibling in same_match_rows:
                    sibling.status = "training_promoted"
                    sibling.review_note = "Promoted after canonical aggregation with historical evidence and all six strict training evidence families passed."
                    sibling.reviewed_at = now
                promoted += 1
            db.commit()
            db.expunge_all()
        db.commit()
    return {
        "history_promoted": promoted,
        "history_skipped_quality": skipped_quality,
        "history_skipped_identity": skipped_identity,
        "history_partial_enrichment": partial_enrichment,
    }
