"""Train isolated three-way match outcome models from verified completed matches.

Only official/user-screenshot-confirmed adult men's results enter training.
Features are generated strictly before each match to prevent target leakage.
The model is a fitted multinomial logistic model, not a Poisson score generator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
import numpy as np

from typing import Any

from sqlalchemy import select, text, func
from sqlalchemy.orm import Session

from app.leagues import LEAGUES, get_league
from app.models_history import HistoricalMatchRecord
from app.models_trained import LeagueModelArtifact
from app.services.crawler_training_bridge import (
    _aware as _evidence_aware,
    _has_complete_player_match_stats,
    _has_complete_starting_xi,
    _has_player_form,
    _stats_family,
    _verified_odds_family,
)
from app.services.model_challenger import (
    build_challenger_rows,
    compare_challenger_walk_forward,
    challenger_features_for_prediction,
    combine_draw_probability,
    _fit_weighted_draw_head,
    _weighted_draw_probability,
    _apply_platt_to_distribution,
    _fit_nonlinear,
    _nonlinear_probabilities,
    DRAW_POSITIVE_CLASS_WEIGHT,
    FEATURE_ORDER as CHALLENGER_FEATURE_ORDER,
)

MIN_TRAINING_MATCHES = 100
MIN_RETRAIN_BATCH_MATCHES = 100
MIN_TEAMS = 8
MODEL_VERSION = "fapro-nonlinear-mlp-2.3-strict-evidence-gate"
FEATURE_COUNT = 4


@dataclass(slots=True)
class _TrainingRecord:
    """Compact projection of verified history used by the training pipeline."""

    id: int
    provider_match_id: str | None
    kickoff_utc: datetime | None
    home_team_id: str | None
    away_team_id: str | None
    home_score: int | None
    away_score: int | None
    observed_at: datetime
    imported_at: datetime | None
    half_time_home_score: int | None
    half_time_away_score: int | None
    raw_record: dict[str, Any]


def _quality_snapshot(raw: dict[str, Any], field: str, kickoff: datetime | None) -> dict[str, Any]:
    value = raw.get(field)
    if not isinstance(value, dict):
        return {}
    target = kickoff.date() if kickoff is not None else None
    try:
        max_day = datetime.fromisoformat(str(value.get("_derived_max_input_match_date"))).date()
        as_of_day = datetime.fromisoformat(str(value.get("_derived_as_of_match_date"))).date()
    except (TypeError, ValueError):
        return {}
    if target is None or max_day >= target or as_of_day > target:
        return {}
    return value


def _materialize_training_evidence(raw: Any) -> dict[str, Any]:
    """Read existing normalized fields and legacy 20-block payloads without fetching new data.

    This is a lossless field adapter only: it never invents timestamps, XI,
    availability, bookmaker quotes, player identities, or pre-match status.
    """
    if not isinstance(raw, dict):
        return {}
    result = dict(raw)
    blocks = result.get("canonical_data_blocks") or result.get("_block_payloads") or {}
    if not isinstance(blocks, dict):
        blocks = {}

    def fill_dict(target_name: str, source: Any, excluded: set[str] | None = None) -> None:
        if not isinstance(source, dict):
            return
        target = dict(result.get(target_name) or {})
        for name, value in source.items():
            if name in (excluded or set()) or value in (None, "", [], {}):
                continue
            old_value = target.get(name)
            if old_value in (None, "", [], {}):
                target[name] = value
            elif isinstance(old_value, dict) and isinstance(value, dict):
                target[name] = {**value, **old_value}
        if target:
            result[target_name] = target

    # Team statistics are post-match evidence and are safe only as lagged
    # historical features; all four bilateral minimum metrics are still checked.
    fill_dict("postmatch_team_stats", blocks.get("16_postmatch_team_stats"), {
        "pulled_at", "available_at", "source_name", "quality_status", "update_status",
    })

    # Merge the root snapshot and its canonical block counterpart. Older
    # persisted records may keep the date guards beside the derived snapshot
    # rather than inside it; copy only those observed guards, never synthesize
    # dates. The quality gate still rejects missing or post-kickoff dates.
    for target_name, block_name in (
        ("pre_match_player_form", "08_player_form"),
        ("pre_match_team_technical_trends", "07_team_technical_trends"),
    ):
        block_value = blocks.get(block_name)
        if isinstance(block_value, dict):
            fill_dict(target_name, block_value)
        snapshot = result.get(target_name)
        if isinstance(snapshot, dict):
            snapshot = dict(snapshot)
            if not snapshot.get("_derived_max_input_match_date") and result.get("derived_max_input_match_date"):
                snapshot["_derived_max_input_match_date"] = result["derived_max_input_match_date"]
            if not snapshot.get("_derived_as_of_match_date") and result.get("derived_as_of_match_date"):
                snapshot["_derived_as_of_match_date"] = result["derived_as_of_match_date"]
            result[target_name] = snapshot

    # Older bridge versions stored the derived player snapshot under its
    # canonical feature name. Adapt it only when the normalized field is absent.
    if not result.get("pre_match_player_form") and isinstance(result.get("derived_player_form"), dict):
        snapshot = dict(result["derived_player_form"])
        if result.get("derived_max_input_match_date") and not snapshot.get("_derived_max_input_match_date"):
            snapshot["_derived_max_input_match_date"] = result["derived_max_input_match_date"]
        if result.get("derived_as_of_match_date") and not snapshot.get("_derived_as_of_match_date"):
            snapshot["_derived_as_of_match_date"] = result["derived_as_of_match_date"]
        result["pre_match_player_form"] = snapshot

    # Player rows are accepted only when the stored block already contains
    # identifiable row objects. Metric-only arrays are not reinterpreted.
    player_block = blocks.get("17_postmatch_player_stats")
    if not result.get("postmatch_player_stats") and isinstance(player_block, dict):
        rows = player_block.get("player_rows") or player_block.get("players")
        if isinstance(rows, list):
            result["postmatch_player_stats"] = rows

    lineup_block = blocks.get("10_lineup")
    if isinstance(lineup_block, dict):
        fill_dict("pre_match_lineup", lineup_block)
        if not result.get("pre_match_availability") and isinstance(lineup_block.get("availability_report"), dict):
            result["pre_match_availability"] = lineup_block["availability_report"]

    odds_block = blocks.get("14_odds")
    if isinstance(odds_block, dict) and not result.get("pre_match_odds_quotes"):
        quotes = (
            odds_block.get("verified_quotes")
            or odds_block.get("odds_quotes")
            or odds_block.get("pre_match_odds_quotes")
            or odds_block.get("european_1x2_odds")
        )
        if isinstance(quotes, list):
            normalized = []
            for quote in quotes:
                if not isinstance(quote, dict):
                    continue
                item = dict(quote)
                # The block key itself identifies the 1X2 market; retain the
                # quote's own timestamp and source fields for strict validation.
                if "european_1x2_odds" in odds_block and not item.get("market_type"):
                    item["market_type"] = "european_1x2"
                if item.get("captured_at") and not item.get("source_quote_timestamp"):
                    item["source_quote_timestamp"] = item["captured_at"]
                normalized.append(item)
            result["pre_match_odds_quotes"] = normalized

    return result


def _compact_training_raw_record(raw: Any) -> dict[str, Any]:
    """Keep bounded model evidence after adapting already-stored legacy block layouts."""
    if not isinstance(raw, dict):
        return {}
    raw = _materialize_training_evidence(raw)
    allowed = (
        "half_time_home_score", "half_time_away_score",
        "postmatch_team_stats", "postmatch_player_stats",
        "pre_match_team_technical_trends", "pre_match_player_form",
        "pre_match_odds_quotes", "pre_match_lineup", "pre_match_availability",
    )
    compact = {}
    for field in allowed:
        value = raw.get(field)
        if isinstance(value, (dict, list)) and value:
            compact[field] = value
        elif field in {"half_time_home_score", "half_time_away_score"} and value is not None:
            compact[field] = value
    return compact


def _training_data_quality(record: Any) -> tuple[bool, int]:
    """Require all mandatory evidence families before admitting a historical match."""
    kickoff = getattr(record, "kickoff_utc", None)
    if kickoff is not None and kickoff.tzinfo is None:
        return False, 0
    home_id = getattr(record, "home_team_id", None)
    away_id = getattr(record, "away_team_id", None)
    if not home_id or not away_id or str(home_id) == str(away_id) or kickoff is None:
        return False, 0
    home_score = _coerce_nonnegative_int(getattr(record, "home_score", None))
    away_score = _coerce_nonnegative_int(getattr(record, "away_score", None))
    if home_score is None or away_score is None:
        return False, 0

    raw = getattr(record, "raw_record", {}) or {}
    raw = raw if isinstance(raw, dict) else {}
    technical_stats_complete = _stats_family(raw.get("postmatch_team_stats"))
    player_form = _quality_snapshot(raw, "pre_match_player_form", kickoff)
    player_form_complete = _has_player_form(player_form or {})
    player_match_stats_complete = _has_complete_player_match_stats(raw.get("postmatch_player_stats"))

    lineup = raw.get("pre_match_lineup") or {}
    lineup_time = _evidence_aware(
        lineup.get("lineup_published_at") or lineup.get("lineup_observed_at")
    ) if isinstance(lineup, dict) else None
    lineup_time_status_valid = (
        isinstance(lineup, dict)
        and (
            bool(lineup.get("lineup_published_at"))
            or lineup.get("lineup_source_status")
            == "third_party_complete_team_sheets_observed_before_kickoff"
        )
    )
    lineup_complete = (
        isinstance(lineup, dict)
        and lineup.get("lineup_confirmed") is True
        and lineup_time is not None
        and lineup_time < kickoff
        and lineup_time_status_valid
        and _has_complete_starting_xi(lineup.get("starting_xi"))
    )

    availability = raw.get("pre_match_availability") or {}
    availability_time = _evidence_aware(availability.get("observed_at")) if isinstance(availability, dict) else None
    availability_teams = availability.get("teams") if isinstance(availability, dict) else {}
    availability_complete = (
        isinstance(availability, dict)
        and availability.get("source_status") == "third_party_reported"
        and isinstance(availability_teams, dict)
        and all(
            isinstance(availability_teams.get(side), dict)
            and availability_teams[side].get("status") == "third_party_reported"
            and (
                _evidence_aware(availability_teams[side].get("observed_at")) or availability_time
            ) is not None
            and (
                _evidence_aware(availability_teams[side].get("observed_at")) or availability_time
            ) < kickoff
            for side in ("home", "away")
        )
    )

    odds_complete = _verified_odds_family(
        {"_odds_quotes": raw.get("pre_match_odds_quotes") or []}, kickoff
    )
    families = (
        technical_stats_complete, player_match_stats_complete, player_form_complete,
        lineup_complete, availability_complete, odds_complete,
    )
    return all(families), sum(int(item) for item in families)


def count_training_eligible_matches(db: Session, league_key: str) -> int:
    """Count unique rows previously admitted by the exact six-family promotion gate.

    The indexed eligibility marker prevents repeatedly deserializing every large
    historical JSON record just to discover that result-only rows are incomplete.
    Each marked row is still revalidated in Python before it is counted.
    """
    key = str(league_key or "").strip().upper()
    if not get_league(key):
        return 0
    query = select(
        HistoricalMatchRecord.id.label("id"),
        HistoricalMatchRecord.provider_match_id.label("provider_match_id"),
        HistoricalMatchRecord.kickoff_utc.label("kickoff_utc"),
        HistoricalMatchRecord.home_team_id.label("home_team_id"),
        HistoricalMatchRecord.away_team_id.label("away_team_id"),
        HistoricalMatchRecord.home_score.label("home_score"),
        HistoricalMatchRecord.away_score.label("away_score"),
        HistoricalMatchRecord.raw_record.label("raw_record"),
    ).where(
        HistoricalMatchRecord.league_key == key,
        HistoricalMatchRecord.validation_status == "accepted",
        HistoricalMatchRecord.evidence_status.in_((
            "official_confirmed", "user_screenshot_confirmed",
            "independently_cross_checked", "cross_checked",
            "result_history_match", "independent_result_source_and_accepted_history_match",
        )),
        HistoricalMatchRecord.match_status.in_(("closed", "ended", "finished")),
    )
    try:
        storage_dialect = db.get_bind().dialect.name
    except Exception:
        storage_dialect = None
    eligible_keys: set[str] = set()
    stream = db.execute(query.execution_options(stream_results=True, yield_per=64))
    for row in stream:
        kickoff = row.kickoff_utc
        if kickoff is not None and kickoff.tzinfo is None and storage_dialect == "sqlite":
            kickoff = kickoff.replace(tzinfo=timezone.utc)
        record = _TrainingRecord(
            id=row.id,
            provider_match_id=row.provider_match_id,
            kickoff_utc=kickoff,
            home_team_id=row.home_team_id,
            away_team_id=row.away_team_id,
            home_score=row.home_score,
            away_score=row.away_score,
            observed_at=datetime.now(timezone.utc),
            imported_at=None,
            half_time_home_score=None,
            half_time_away_score=None,
            raw_record=_compact_training_raw_record(row.raw_record),
        )
        if _training_data_quality(record)[0]:
            eligible_keys.add(record.provider_match_id or f"row:{record.id}")
    return len(eligible_keys)


def _strict_evidence_candidate_counts(db: Session, league_key: str) -> tuple[int, int]:
    """Return verified result count and exact, revalidated strict training count."""
    key = str(league_key or "").strip().upper()
    if not get_league(key):
        return 0, 0
    result_filters = (
        HistoricalMatchRecord.league_key == key,
        HistoricalMatchRecord.validation_status == "accepted",
        HistoricalMatchRecord.evidence_status.in_((
            "official_confirmed", "user_screenshot_confirmed",
            "independently_cross_checked", "cross_checked",
            "result_history_match", "independent_result_source_and_accepted_history_match",
        )),
        HistoricalMatchRecord.match_status.in_(("closed", "ended", "finished")),
        HistoricalMatchRecord.kickoff_utc.is_not(None),
        HistoricalMatchRecord.home_score.is_not(None),
        HistoricalMatchRecord.away_score.is_not(None),
        HistoricalMatchRecord.home_team_id.is_not(None),
        HistoricalMatchRecord.away_team_id.is_not(None),
    )
    verified_results = db.scalar(
        select(func.count(HistoricalMatchRecord.id)).where(*result_filters)
    ) or 0
    strict_eligible = count_training_eligible_matches(db, key)
    return int(verified_results), int(strict_eligible)

def _strict_evidence_candidate_counts(db: Session, league_key: str) -> tuple[int, int]:
    """Count result rows and strict-evidence candidates cheaply before model fitting."""
    dialect = db.get_bind().dialect.name
    if dialect == "postgresql":
        sql = """
            SELECT
                COUNT(*) AS verified_results,
                COUNT(*) FILTER (WHERE
                    jsonb_typeof(raw_record::jsonb->'postmatch_team_stats') = 'object'
                    AND jsonb_typeof(raw_record::jsonb->'postmatch_team_stats'->'shots') = 'object'
                    AND raw_record::jsonb->'postmatch_team_stats'->'shots'->>'home' IS NOT NULL
                    AND raw_record::jsonb->'postmatch_team_stats'->'shots'->>'away' IS NOT NULL
                    AND jsonb_typeof(raw_record::jsonb->'postmatch_team_stats'->'shots_on_target') = 'object'
                    AND raw_record::jsonb->'postmatch_team_stats'->'shots_on_target'->>'home' IS NOT NULL
                    AND raw_record::jsonb->'postmatch_team_stats'->'shots_on_target'->>'away' IS NOT NULL
                    AND jsonb_typeof(raw_record::jsonb->'postmatch_team_stats'->'corners') = 'object'
                    AND raw_record::jsonb->'postmatch_team_stats'->'corners'->>'home' IS NOT NULL
                    AND raw_record::jsonb->'postmatch_team_stats'->'corners'->>'away' IS NOT NULL
                    AND jsonb_typeof(raw_record::jsonb->'postmatch_team_stats'->'possession') = 'object'
                    AND raw_record::jsonb->'postmatch_team_stats'->'possession'->>'home' IS NOT NULL
                    AND raw_record::jsonb->'postmatch_team_stats'->'possession'->>'away' IS NOT NULL
                    AND CASE WHEN jsonb_typeof(raw_record::jsonb->'postmatch_player_stats') = 'array'
                             THEN jsonb_array_length(raw_record::jsonb->'postmatch_player_stats') >= 18
                             ELSE FALSE END
                    AND jsonb_typeof(raw_record::jsonb->'pre_match_player_form'->'player_last10_appearances') = 'object'
                    AND CASE WHEN jsonb_typeof(raw_record::jsonb->'pre_match_player_form'->'player_last10_appearances'->'home') = 'array'
                             THEN jsonb_array_length(raw_record::jsonb->'pre_match_player_form'->'player_last10_appearances'->'home') >= 8
                             ELSE FALSE END
                    AND CASE WHEN jsonb_typeof(raw_record::jsonb->'pre_match_player_form'->'player_last10_appearances'->'away') = 'array'
                             THEN jsonb_array_length(raw_record::jsonb->'pre_match_player_form'->'player_last10_appearances'->'away') >= 8
                             ELSE FALSE END
                    AND raw_record::jsonb->'pre_match_lineup'->>'lineup_confirmed' = 'true'
                    AND jsonb_typeof(raw_record::jsonb->'pre_match_lineup'->'starting_xi'->'home') = 'array'
                    AND CASE WHEN jsonb_typeof(raw_record::jsonb->'pre_match_lineup'->'starting_xi'->'home') = 'array'
                             THEN jsonb_array_length(raw_record::jsonb->'pre_match_lineup'->'starting_xi'->'home') >= 11
                             ELSE FALSE END
                    AND CASE WHEN jsonb_typeof(raw_record::jsonb->'pre_match_lineup'->'starting_xi'->'away') = 'array'
                             THEN jsonb_array_length(raw_record::jsonb->'pre_match_lineup'->'starting_xi'->'away') >= 11
                             ELSE FALSE END
                    AND COALESCE(
                        raw_record::jsonb->'pre_match_lineup'->>'lineup_published_at',
                        raw_record::jsonb->'pre_match_lineup'->>'lineup_observed_at'
                    ) IS NOT NULL
                    AND jsonb_typeof(raw_record::jsonb->'pre_match_availability') = 'object'
                    AND raw_record::jsonb->'pre_match_availability'->>'source_status' = 'third_party_reported'
                    AND raw_record::jsonb->'pre_match_availability'->'teams'->'home'->>'status' = 'third_party_reported'
                    AND raw_record::jsonb->'pre_match_availability'->'teams'->'away'->>'status' = 'third_party_reported'
                    AND jsonb_typeof(raw_record::jsonb->'pre_match_odds_quotes') = 'array'
                    AND CASE WHEN jsonb_typeof(raw_record::jsonb->'pre_match_odds_quotes') = 'array'
                             THEN jsonb_array_length(raw_record::jsonb->'pre_match_odds_quotes') > 0
                             ELSE FALSE END
                ) AS strict_candidates
            FROM historical_match_records
            WHERE league_key = :league
              AND validation_status = 'accepted'
              AND evidence_status IN (
                  'official_confirmed', 'user_screenshot_confirmed',
                  'independently_cross_checked', 'cross_checked',
                  'result_history_match',
                  'independent_result_source_and_accepted_history_match'
              )
              AND match_status IN ('closed', 'ended', 'finished')
              AND kickoff_utc IS NOT NULL
              AND home_score IS NOT NULL AND away_score IS NOT NULL
              AND home_team_id IS NOT NULL AND away_team_id IS NOT NULL
        """
    elif dialect == "sqlite":
        sql = """
            SELECT
                COUNT(*) AS verified_results,
                SUM(CASE WHEN
                    json_type(raw_record, '$.postmatch_team_stats.shots') = 'object'
                    AND json_extract(raw_record, '$.postmatch_team_stats.shots.home') IS NOT NULL
                    AND json_extract(raw_record, '$.postmatch_team_stats.shots.away') IS NOT NULL
                    AND json_type(raw_record, '$.postmatch_team_stats.shots_on_target') = 'object'
                    AND json_extract(raw_record, '$.postmatch_team_stats.shots_on_target.home') IS NOT NULL
                    AND json_extract(raw_record, '$.postmatch_team_stats.shots_on_target.away') IS NOT NULL
                    AND json_type(raw_record, '$.postmatch_team_stats.corners') = 'object'
                    AND json_extract(raw_record, '$.postmatch_team_stats.corners.home') IS NOT NULL
                    AND json_extract(raw_record, '$.postmatch_team_stats.corners.away') IS NOT NULL
                    AND json_type(raw_record, '$.postmatch_team_stats.possession') = 'object'
                    AND json_extract(raw_record, '$.postmatch_team_stats.possession.home') IS NOT NULL
                    AND json_extract(raw_record, '$.postmatch_team_stats.possession.away') IS NOT NULL
                    AND json_type(raw_record, '$.postmatch_player_stats') = 'array'
                    AND json_array_length(raw_record, '$.postmatch_player_stats') >= 18
                    AND json_type(raw_record, '$.pre_match_player_form.player_last10_appearances.home') = 'array'
                    AND json_array_length(raw_record, '$.pre_match_player_form.player_last10_appearances.home') >= 8
                    AND json_type(raw_record, '$.pre_match_player_form.player_last10_appearances.away') = 'array'
                    AND json_array_length(raw_record, '$.pre_match_player_form.player_last10_appearances.away') >= 8
                    AND json_extract(raw_record, '$.pre_match_lineup.lineup_confirmed') = 1
                    AND json_type(raw_record, '$.pre_match_lineup.starting_xi.home') = 'array'
                    AND json_array_length(raw_record, '$.pre_match_lineup.starting_xi.home') >= 11
                    AND json_type(raw_record, '$.pre_match_lineup.starting_xi.away') = 'array'
                    AND json_array_length(raw_record, '$.pre_match_lineup.starting_xi.away') >= 11
                    AND COALESCE(
                        json_extract(raw_record, '$.pre_match_lineup.lineup_published_at'),
                        json_extract(raw_record, '$.pre_match_lineup.lineup_observed_at')
                    ) IS NOT NULL
                    AND json_extract(raw_record, '$.pre_match_availability.source_status') = 'third_party_reported'
                    AND json_extract(raw_record, '$.pre_match_availability.teams.home.status') = 'third_party_reported'
                    AND json_extract(raw_record, '$.pre_match_availability.teams.away.status') = 'third_party_reported'
                    AND json_type(raw_record, '$.pre_match_odds_quotes') = 'array'
                    AND json_array_length(raw_record, '$.pre_match_odds_quotes') > 0
                THEN 1 ELSE 0 END) AS strict_candidates
            FROM historical_match_records
            WHERE league_key = :league
              AND validation_status = 'accepted'
              AND evidence_status IN (
                  'official_confirmed', 'user_screenshot_confirmed',
                  'independently_cross_checked', 'cross_checked',
                  'result_history_match',
                  'independent_result_source_and_accepted_history_match'
              )
              AND match_status IN ('closed', 'ended', 'finished')
              AND kickoff_utc IS NOT NULL
              AND home_score IS NOT NULL AND away_score IS NOT NULL
              AND home_team_id IS NOT NULL AND away_team_id IS NOT NULL
        """
    else:
        return 0, 0
    row = db.execute(text(sql), {"league": league_key.upper()}).one()
    return int(row[0] or 0), int(row[1] or 0)


def _coerce_nonnegative_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or numeric < 0 or not numeric.is_integer():
        return None
    return int(numeric)
CLASS_NAMES = ["home_win", "draw", "away_win"]
MARGIN_CLASS_NAMES = ["away_3plus", "away_2", "away_1", "level", "home_1", "home_2", "home_3plus"]


def _sigmoid_expected(diff: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))


def _features(home_id: str, away_id: str, ratings: dict[str, float], form: dict[str, list[tuple[int, int]]]) -> list[float]:
    home_rating = ratings.get(home_id, 1500.0)
    away_rating = ratings.get(away_id, 1500.0)
    home_form = form.get(home_id, [])[-5:]
    away_form = form.get(away_id, [])[-5:]

    def summary(rows: list[tuple[int, int]]) -> tuple[float, float]:
        if not rows:
            return 0.0, 0.0
        points = sum(p for p, _ in rows) / len(rows)
        goal_diff = sum(g for _, g in rows) / len(rows)
        return points, goal_diff

    hp, hg = summary(home_form)
    ap, ag = summary(away_form)
    return [1.0, (home_rating - away_rating) / 400.0, (hp - ap) / 3.0, (hg - ag) / 3.0]


def _softmax(scores: list[float]) -> list[float]:
    peak = max(scores)
    values = [math.exp(max(-40.0, min(40.0, score - peak))) for score in scores]
    total = sum(values)
    return [value / total for value in values]


def _log_loss(weights: list[list[float]], rows: list[tuple[list[float], int]]) -> float:
    if not rows:
        return 0.0
    total = 0.0
    for features, label in rows:
        probabilities = _softmax([sum(w * x for w, x in zip(class_weights, features)) for class_weights in weights])
        total -= math.log(max(1e-12, probabilities[label]))
    return total / len(rows)



def _draw_bias_probabilities(weights: list[list[float]], features: list[float], bias: float) -> list[float]:
    """Apply an experimental draw-logit offset; never used by production prediction."""
    logits = [sum(w * x for w, x in zip(class_weights, features)) for class_weights in weights]
    logits[1] += bias
    return _softmax(logits)


def _select_nested_draw_bias(
    train_rows: list[tuple[list[float], int]],
    calibration_rows: list[tuple[list[float], int]],
) -> float | None:
    """Choose a draw offset on a later inner holdout, isolated from outer validation."""
    if len(train_rows) < 30 or len(calibration_rows) < 20:
        return None
    draw_count = sum(label == 1 for _, label in calibration_rows)
    non_draw_count = len(calibration_rows) - draw_count
    if draw_count < 2 or non_draw_count < 2:
        return None
    weights = _fit(train_rows)
    best_bias: float | None = None
    best_loss = float("inf")
    for step in range(-15, 16):
        bias = step / 10.0
        loss = 0.0
        for features, label in calibration_rows:
            probabilities = _draw_bias_probabilities(weights, features, bias)
            loss -= math.log(max(1e-12, probabilities[label]))
        loss /= len(calibration_rows)
        if loss < best_loss - 1e-12 or (
            abs(loss - best_loss) <= 1e-12 and (best_bias is None or abs(bias) < abs(best_bias))
        ):
            best_loss = loss
            best_bias = bias
    return best_bias


def _multiclass_metrics(weights: list[list[float]], rows: list[tuple[list[float], int]]) -> dict[str, float | int | None]:
    """Evaluate a multiclass head on its chronological holdout without refitting."""
    if not rows:
        return {"validation_matches": 0, "validation_accuracy": None, "validation_brier_score": None, "validation_log_loss": None}
    correct = 0
    brier_sum = 0.0
    loss_sum = 0.0
    for features, label in rows:
        probs = _softmax([
            sum(w * x for w, x in zip(class_weights, features))
            for class_weights in weights
        ])
        correct += int(max(range(len(probs)), key=lambda i: probs[i]) == label)
        brier_sum += sum(
            (probs[i] - (1.0 if i == label else 0.0)) ** 2
            for i in range(len(probs))
        )
        loss_sum -= math.log(max(1e-12, probs[label]))
    count = len(rows)
    return {
        "validation_matches": count,
        "validation_accuracy": correct / count,
        "validation_brier_score": brier_sum / count,
        "validation_log_loss": loss_sum / count,
    }


def _group_boundaries(group_keys: list[Any]) -> list[int]:
    """Return row boundaries without ever splitting a shared kickoff-time group."""
    if not group_keys:
        return [0]
    boundaries = [0]
    for index in range(1, len(group_keys)):
        if group_keys[index] != group_keys[index - 1]:
            boundaries.append(index)
    boundaries.append(len(group_keys))
    return boundaries


def _chronological_split_index(group_keys: list[Any], train_fraction: float = 0.8) -> int:
    """Choose a train/validation boundary between kickoff groups, never within one."""
    boundaries = _group_boundaries(group_keys)
    group_count = len(boundaries) - 1
    if group_count < 2:
        return 0
    train_groups = min(group_count - 1, max(1, int(group_count * train_fraction)))
    return boundaries[train_groups]


def _walk_forward_validation(
    rows: list[tuple[list[float], int]],
    *,
    group_keys: list[Any] | None = None,
    folds: int = 4,
    initial_train_fraction: float = 0.60,
) -> dict[str, Any]:
    """Expanding-window validation on whole kickoff-time groups only."""
    count = len(rows)
    keys = group_keys if group_keys is not None else list(range(count))
    boundaries = _group_boundaries(keys)
    group_count = len(boundaries) - 1
    first_test_group = max(1, int(group_count * initial_train_fraction))
    if folds < 2 or group_count - first_test_group < folds:
        return {
            "fold_count": 0,
            "validation_matches": 0,
            "model_brier_score": None,
            "baseline_brier_score": None,
            "improved_folds": 0,
            "validation_time_groups": 0,
            "fold_details": [],
            "quality_status": "below_or_not_proven_better_than_prevalence_baseline",
        }

    model_brier_total = 0.0
    baseline_brier_total = 0.0
    validation_count = 0
    improved_folds = 0
    completed_folds = 0
    fold_details: list[dict[str, Any]] = []
    calibration_fold_count = 0
    calibration_improved_brier_folds = 0
    calibration_improved_logloss_folds = 0
    calibration_raw_brier_total = 0.0
    calibration_adjusted_brier_total = 0.0
    calibration_raw_logloss_total = 0.0
    calibration_adjusted_logloss_total = 0.0
    calibration_raw_correct = 0
    calibration_adjusted_correct = 0
    calibration_raw_draw_hits = 0
    calibration_adjusted_draw_hits = 0
    calibration_actual_draws = 0
    calibration_adjusted_draw_picks = 0
    class_count = len(CLASS_NAMES)

    for fold in range(folds):
        start_group = first_test_group + ((group_count - first_test_group) * fold // folds)
        end_group = first_test_group + ((group_count - first_test_group) * (fold + 1) // folds)
        start = boundaries[start_group]
        end = boundaries[end_group]
        train_rows = rows[:start]
        validation_rows = rows[start:end]
        if not train_rows or not validation_rows:
            continue

        weights = _fit(train_rows)
        # Nested chronological calibration: choose the draw offset using only
        # an inner holdout from the outer training window, never outer validation.
        inner_keys = keys[:start]
        inner_boundaries = _group_boundaries(inner_keys)
        inner_group_count = len(inner_boundaries) - 1
        inner_cut_group = min(inner_group_count - 1, max(1, int(inner_group_count * 0.8))) if inner_group_count >= 2 else 0
        inner_cut = inner_boundaries[inner_cut_group] if inner_cut_group else 0
        nested_draw_bias = (
            _select_nested_draw_bias(train_rows[:inner_cut], train_rows[inner_cut:])
            if inner_cut > 0 else None
        )
        class_rates = [
            sum(1 for _, label in train_rows if label == class_index) / len(train_rows)
            for class_index in range(class_count)
        ]
        fold_model_brier = 0.0
        fold_baseline_brier = 0.0
        fold_log_loss = 0.0
        fold_correct = 0
        baseline_correct = 0
        validation_class_counts = [0] * class_count
        predicted_class_counts = [0] * class_count
        confusion = [[0] * class_count for _ in range(class_count)]
        adjusted_brier = 0.0
        adjusted_log_loss = 0.0
        adjusted_correct = 0
        adjusted_draw_hits = 0
        adjusted_draw_picks = 0
        raw_draw_hits = 0
        raw_draw_picks = 0
        actual_draws = 0
        for features, label in validation_rows:
            validation_class_counts[label] += 1
            probabilities = _softmax([
                sum(weight * value for weight, value in zip(class_weights, features))
                for class_weights in weights
            ])
            predicted_label = max(range(class_count), key=lambda index: probabilities[index])
            if label == 1:
                actual_draws += 1
                raw_draw_hits += int(predicted_label == 1)
            raw_draw_picks += int(predicted_label == 1)
            if nested_draw_bias is not None:
                adjusted_probabilities = _draw_bias_probabilities(weights, features, nested_draw_bias)
                adjusted_label = max(range(class_count), key=lambda index: adjusted_probabilities[index])
                adjusted_correct += int(adjusted_label == label)
                adjusted_draw_hits += int(label == 1 and adjusted_label == 1)
                adjusted_draw_picks += int(adjusted_label == 1)
                adjusted_brier += sum(
                    (adjusted_probabilities[index] - (1.0 if label == index else 0.0)) ** 2
                    for index in range(class_count)
                )
                adjusted_log_loss -= math.log(max(1e-12, adjusted_probabilities[label]))
            predicted_class_counts[predicted_label] += 1
            confusion[label][predicted_label] += 1
            fold_correct += int(predicted_label == label)
            baseline_correct += int(class_rates.index(max(class_rates)) == label)
            fold_model_brier += sum(
                (probabilities[index] - (1.0 if label == index else 0.0)) ** 2
                for index in range(class_count)
            )
            fold_baseline_brier += sum(
                (class_rates[index] - (1.0 if label == index else 0.0)) ** 2
                for index in range(class_count)
            )
            fold_log_loss -= math.log(max(1e-12, probabilities[label]))

        fold_size = len(validation_rows)
        class_recall = {
            CLASS_NAMES[index]: (
                round(confusion[index][index] / validation_class_counts[index], 6)
                if validation_class_counts[index] else None
            )
            for index in range(class_count)
        }
        fold_improved = fold_model_brier < fold_baseline_brier
        if nested_draw_bias is not None:
            calibration_fold_count += 1
            raw_fold_brier = fold_model_brier / fold_size
            adjusted_fold_brier = adjusted_brier / fold_size
            raw_fold_logloss = fold_log_loss / fold_size
            adjusted_fold_logloss = adjusted_log_loss / fold_size
            calibration_raw_brier_total += fold_model_brier
            calibration_adjusted_brier_total += adjusted_brier
            calibration_raw_logloss_total += fold_log_loss
            calibration_adjusted_logloss_total += adjusted_log_loss
            calibration_raw_correct += fold_correct
            calibration_adjusted_correct += adjusted_correct
            calibration_raw_draw_hits += raw_draw_hits
            calibration_adjusted_draw_hits += adjusted_draw_hits
            calibration_actual_draws += actual_draws
            calibration_adjusted_draw_picks += adjusted_draw_picks
            calibration_improved_brier_folds += int(adjusted_fold_brier < raw_fold_brier)
            calibration_improved_logloss_folds += int(adjusted_fold_logloss < raw_fold_logloss)
        else:
            raw_fold_brier = None
            adjusted_fold_brier = None
            raw_fold_logloss = None
            adjusted_fold_logloss = None
        fold_details.append({
            "fold": fold + 1,
            "train_matches": len(train_rows),
            "validation_matches": fold_size,
            "validation_start_group": str(keys[start]),
            "validation_end_group": str(keys[end - 1]),
            "validation_class_counts": {
                CLASS_NAMES[index]: validation_class_counts[index]
                for index in range(class_count)
            },
            "predicted_class_counts": {
                CLASS_NAMES[index]: predicted_class_counts[index]
                for index in range(class_count)
            },
            "confusion_matrix_true_by_predicted": {
                CLASS_NAMES[row]: {
                    CLASS_NAMES[column]: confusion[row][column]
                    for column in range(class_count)
                }
                for row in range(class_count)
            },
            "class_recall": class_recall,
            "baseline_accuracy": baseline_correct / fold_size,
            "train_class_rates": {
                CLASS_NAMES[index]: round(class_rates[index], 6)
                for index in range(class_count)
            },
            "model_brier_score": fold_model_brier / fold_size,
            "baseline_brier_score": fold_baseline_brier / fold_size,
            "model_log_loss": fold_log_loss / fold_size,
            "model_accuracy": fold_correct / fold_size,
            "nested_draw_calibration": {
                "status": "evaluated" if nested_draw_bias is not None else "insufficient_inner_chronological_holdout",
                "draw_logit_bias": nested_draw_bias,
                "raw_brier_score": raw_fold_brier,
                "adjusted_brier_score": adjusted_fold_brier,
                "raw_log_loss": raw_fold_logloss,
                "adjusted_log_loss": adjusted_fold_logloss,
                "raw_accuracy": fold_correct / fold_size if nested_draw_bias is not None else None,
                "adjusted_accuracy": adjusted_correct / fold_size if nested_draw_bias is not None else None,
                "raw_draw_recall": raw_draw_hits / actual_draws if actual_draws else None,
                "adjusted_draw_recall": adjusted_draw_hits / actual_draws if actual_draws and nested_draw_bias is not None else None,
                "adjusted_draw_picks": adjusted_draw_picks if nested_draw_bias is not None else None,
            },
            "improved": fold_improved,
        })

        if fold_improved:
            improved_folds += 1
        model_brier_total += fold_model_brier
        baseline_brier_total += fold_baseline_brier
        validation_count += len(validation_rows)
        completed_folds += 1

    model_score = model_brier_total / validation_count if validation_count else None
    baseline_score = baseline_brier_total / validation_count if validation_count else None
    proven = (
        validation_count >= 40
        and completed_folds == folds
        and improved_folds >= folds - 1
        and model_score is not None
        and baseline_score is not None
        and model_score < baseline_score
    )
    aggregate_validation_counts = {
        name: sum(item["validation_class_counts"][name] for item in fold_details)
        for name in CLASS_NAMES
    }
    aggregate_predicted_counts = {
        name: sum(item["predicted_class_counts"][name] for item in fold_details)
        for name in CLASS_NAMES
    }
    aggregate_confusion = {
        actual: {
            predicted: sum(
                item["confusion_matrix_true_by_predicted"][actual][predicted]
                for item in fold_details
            )
            for predicted in CLASS_NAMES
        }
        for actual in CLASS_NAMES
    }
    aggregate_recall = {
        name: (
            round(
                aggregate_confusion[name][name] / aggregate_validation_counts[name],
                6,
            )
            if aggregate_validation_counts[name] else None
        )
        for name in CLASS_NAMES
    }
    draw_direction_status = (
        "no_draw_top_picks_in_walk_forward"
        if aggregate_predicted_counts["draw"] == 0
        else "draw_top_picks_observed_but_not_independently_calibrated"
    )
    calibration_brier = calibration_adjusted_brier_total / (calibration_fold_count and sum(item["validation_matches"] for item in fold_details if item["nested_draw_calibration"]["status"] == "evaluated") or 1)
    calibration_logloss = calibration_adjusted_logloss_total / (calibration_fold_count and sum(item["validation_matches"] for item in fold_details if item["nested_draw_calibration"]["status"] == "evaluated") or 1)
    calibration_matches = sum(item["validation_matches"] for item in fold_details if item["nested_draw_calibration"]["status"] == "evaluated")
    raw_calibration_brier = calibration_raw_brier_total / calibration_matches if calibration_matches else None
    raw_calibration_logloss = calibration_raw_logloss_total / calibration_matches if calibration_matches else None
    raw_draw_recall = calibration_raw_draw_hits / calibration_actual_draws if calibration_actual_draws else None
    adjusted_draw_recall = calibration_adjusted_draw_hits / calibration_actual_draws if calibration_actual_draws else None
    calibration_pass = (
        calibration_fold_count >= max(2, folds - 1)
        and calibration_matches >= 40
        and raw_calibration_brier is not None and calibration_brier < raw_calibration_brier
        and raw_calibration_logloss is not None and calibration_logloss < raw_calibration_logloss
        and raw_draw_recall is not None and adjusted_draw_recall is not None
        and adjusted_draw_recall > raw_draw_recall
        and calibration_adjusted_correct >= calibration_raw_correct
        and calibration_improved_brier_folds >= calibration_fold_count - 1
        and calibration_improved_logloss_folds >= calibration_fold_count - 1
    )
    nested_calibration_summary = {
        "status": "experimental_pass" if calibration_pass else (
            "evaluated_not_passed" if calibration_fold_count else "insufficient_inner_chronological_holdouts"
        ),
        "validation_matches": calibration_matches,
        "evaluated_folds": calibration_fold_count,
        "raw_brier_score": raw_calibration_brier,
        "adjusted_brier_score": calibration_brier if calibration_matches else None,
        "raw_log_loss": raw_calibration_logloss,
        "adjusted_log_loss": calibration_logloss if calibration_matches else None,
        "raw_accuracy": calibration_raw_correct / calibration_matches if calibration_matches else None,
        "adjusted_accuracy": calibration_adjusted_correct / calibration_matches if calibration_matches else None,
        "raw_draw_recall": raw_draw_recall,
        "adjusted_draw_recall": adjusted_draw_recall,
        "improved_brier_folds": calibration_improved_brier_folds,
        "improved_log_loss_folds": calibration_improved_logloss_folds,
        "production_enabled": False,
        "promotion_rule": "Brier and log loss improve, draw recall improves, accuracy does not fall, and both proper scores improve in all but at most one evaluated fold",
    }
    return {
        "fold_count": completed_folds,
        "validation_matches": validation_count,
        "nested_draw_calibration_experiment": nested_calibration_summary,
        "model_brier_score": model_score,
        "baseline_brier_score": baseline_score,
        "improved_folds": improved_folds,
        "validation_time_groups": group_count - first_test_group,
        "fold_details": fold_details,
        "class_diagnostics": {
            "validation_class_counts": aggregate_validation_counts,
            "predicted_class_counts": aggregate_predicted_counts,
            "confusion_matrix_true_by_predicted": aggregate_confusion,
            "class_recall": aggregate_recall,
            "draw_direction_status": draw_direction_status,
        },
        "required_improved_folds": folds - 1,
        "quality_status": (
            "validated_better_than_prevalence_baseline"
            if proven else "below_or_not_proven_better_than_prevalence_baseline"
        ),
    }


TRAINING_EPOCHS = 350


def _fit_softmax(
    rows: list[tuple[list[float], int]],
    class_count: int,
    epochs: int = TRAINING_EPOCHS,
) -> list[list[float]]:
    """Vectorized, deterministic batch-gradient fit for faster large-league training."""
    if not rows:
        return [[0.0] * FEATURE_COUNT for _ in range(class_count)]
    features = np.asarray([item[0] for item in rows], dtype=np.float64)
    labels = np.asarray([item[1] for item in rows], dtype=np.int64)
    weights = np.zeros((class_count, features.shape[1]), dtype=np.float64)
    sample_indices = np.arange(len(labels))
    learning_rate = 0.06
    regularization = 0.002
    sample_scale = 1.0 / len(labels)
    for epoch in range(epochs):
        logits = features @ weights.T
        logits -= np.max(logits, axis=1, keepdims=True)
        np.clip(logits, -60.0, 60.0, out=logits)
        probabilities = np.exp(logits)
        probabilities /= np.sum(probabilities, axis=1, keepdims=True)
        probabilities[sample_indices, labels] -= 1.0
        gradients = (probabilities.T @ features) * sample_scale
        gradients[:, 1:] += regularization * weights[:, 1:]
        rate = learning_rate / (1.0 + epoch / 250.0)
        weights -= rate * gradients
    return weights.tolist()


def _fit(rows: list[tuple[list[float], int]], epochs: int = TRAINING_EPOCHS) -> list[list[float]]:
    return _fit_softmax(rows, 3, epochs)


def _fit_multiclass(
    rows: list[tuple[list[float], int]],
    class_count: int,
    epochs: int = TRAINING_EPOCHS,
) -> list[list[float]]:
    """Fit a league-local softmax classifier for an arbitrary discrete target."""
    return _fit_softmax(rows, class_count, epochs)

def _goal_margin_class(home_score: int, away_score: int) -> int:
    margin = home_score - away_score
    if margin <= -3:
        return 0
    if margin == -2:
        return 1
    if margin == -1:
        return 2
    if margin == 0:
        return 3
    if margin == 1:
        return 4
    if margin == 2:
        return 5
    return 6

def _scoreline_consistency(primary_1x2: dict[str, float], implied_1x2: dict[str, float], tolerance_pp: float = 5.0) -> dict[str, Any]:
    """Compare independent goal-marginal score probabilities with the primary 1X2 head."""
    keys = ("home_win", "draw", "away_win")
    gaps = {
        key: abs(float(primary_1x2[key]) - float(implied_1x2[key]))
        for key in keys
    }
    maximum = max(gaps.values())
    return {
        "status": "close" if maximum <= tolerance_pp else "review_required",
        "max_gap_percentage_points": round(maximum, 2),
        "gaps_percentage_points": {key: round(value, 2) for key, value in gaps.items()},
        "tolerance_percentage_points": tolerance_pp,
    }


def _build_rows(records: list[HistoricalMatchRecord]) -> tuple[list[tuple[list[float], int]], dict[str, float], dict[str, list[list[float]]], set[str]]:
    ratings: dict[str, float] = {}
    form: dict[str, list[tuple[int, int]]] = {}
    rows: list[tuple[list[float], int]] = []
    teams: set[str] = set()

    # All fixtures with the same kickoff timestamp must see identical pre-match
    # team state. Never let one fixture's final score update another simultaneous
    # fixture's features merely because its database row sorts first.
    groups: list[list[HistoricalMatchRecord]] = []
    previous_key: Any = None
    for record in records:
        group_key = record.kickoff_utc if record.kickoff_utc is not None else ("missing", record.id)
        if not groups or group_key != previous_key:
            groups.append([])
            previous_key = group_key
        groups[-1].append(record)

    for group in groups:
        updates: list[tuple[str, str, int, int, int]] = []
        for record in group:
            home_id, away_id = record.home_team_id, record.away_team_id
            if not home_id or not away_id or record.home_score is None or record.away_score is None:
                continue
            features = _features(home_id, away_id, ratings, form)
            label = 0 if record.home_score > record.away_score else 1 if record.home_score == record.away_score else 2
            rows.append((features, label))
            teams.update((home_id, away_id))
            updates.append((home_id, away_id, label, int(record.home_score), int(record.away_score)))

        # Apply every result only after all fixtures in this kickoff group have
        # had their features frozen from the same pre-kickoff state.
        for home_id, away_id, label, home_score, away_score in updates:
            home_rating = ratings.get(home_id, 1500.0)
            away_rating = ratings.get(away_id, 1500.0)
            expected_home = _sigmoid_expected(home_rating + 55.0 - away_rating)
            actual_home = 1.0 if label == 0 else 0.5 if label == 1 else 0.0
            delta = 20.0 * (actual_home - expected_home)
            ratings[home_id] = home_rating + delta
            ratings[away_id] = away_rating - delta

            home_points = 3 if label == 0 else 1 if label == 1 else 0
            away_points = 3 if label == 2 else 1 if label == 1 else 0
            form.setdefault(home_id, []).append((home_points, home_score - away_score))
            form.setdefault(away_id, []).append((away_points, away_score - home_score))

    return rows, ratings, {key: [[p, gd] for p, gd in values[-5:]] for key, values in form.items()}, teams


def _has_half_time_record(record: HistoricalMatchRecord | _TrainingRecord) -> bool:
    if isinstance(record, _TrainingRecord):
        home, away = record.half_time_home_score, record.half_time_away_score
    else:
        raw = record.raw_record if isinstance(record.raw_record, dict) else {}
        home, away = raw.get("half_time_home_score"), raw.get("half_time_away_score")
    return (
        isinstance(home, int) and not isinstance(home, bool) and home >= 0
        and isinstance(away, int) and not isinstance(away, bool) and away >= 0
    )



def _draw_stratum_summary(items: list[tuple[Any, int]]) -> dict[str, Any]:
    count = len(items)
    draws = sum(label == 1 for _, label in items)
    return {
        "matches": count,
        "draws": draws,
        "draw_rate": draws / count if count else None,
        "meets_minimum_5_percent": bool(count and draws / count >= 0.05),
    }


def _draw_data_quality_audit(
    records: list[HistoricalMatchRecord],
    valid_records: list[HistoricalMatchRecord],
    challenger_rows: list[tuple[list[float], int]],
) -> dict[str, Any]:
    """Describe verified-label coverage and natural time/strength strata without synthetic labels."""
    score_labeled = [
        record for record in records
        if record.home_score is not None and record.away_score is not None
    ]
    usable = len(valid_records)
    denominator = len(records)
    dated = [
        (record, 0 if record.home_score > record.away_score else 1 if record.home_score == record.away_score else 2)
        for record in valid_records if record.kickoff_utc is not None
    ]
    latest = max((record.kickoff_utc for record, _ in dated), default=None)
    time_strata: dict[str, Any] = {}
    for months, days in ((3, 90), (6, 180), (12, 365)):
        cutoff = latest - timedelta(days=days) if latest is not None else None
        selected = [
            (record.kickoff_utc, label) for record, label in dated
            if cutoff is not None and record.kickoff_utc >= cutoff
        ]
        time_strata[f"last_{months}_months"] = _draw_stratum_summary(selected)

    strength_strata: dict[str, list[tuple[Any, int]]] = {
        "balanced_strength": [], "home_favored": [], "away_favored": [],
    }
    if len(challenger_rows) == len(valid_records):
        for (features, label), record in zip(challenger_rows, valid_records):
            elo_difference = float(features[1]) if len(features) > 1 else 0.0
            group = "home_favored" if elo_difference >= 0.5 else (
                "away_favored" if elo_difference <= -0.5 else "balanced_strength"
            )
            strength_strata[group].append((record.kickoff_utc, label))
    return {
        "accepted_verified_records_after_deduplication": denominator,
        "score_label_coverage": len(score_labeled) / denominator if denominator else 0.0,
        "model_feature_row_coverage": usable / denominator if denominator else 0.0,
        "score_labeled_records": len(score_labeled),
        "usable_model_rows": usable,
        "draw_count": sum(record.home_score == record.away_score for record in valid_records),
        "label_source_policy": "accepted records with official, user-confirmed or independently corroborated result evidence only",
        "verified_label_sources_only": True,
        "label_derivation": "deterministic full_time_home_score == full_time_away_score",
        "label_accuracy_claim": None,
        "label_accuracy_note": "100% source accuracy is not inferred from deterministic label derivation; independent score-source adjudication is required to claim it.",
        "target_model_row_coverage": 0.95,
        "coverage_target_met": bool(denominator and usable / denominator >= 0.95),
        "time_strata": time_strata,
        "strength_scenario_strata": {
            name: _draw_stratum_summary(values)
            for name, values in strength_strata.items()
        },
        "synthetic_or_weak_labels_added": 0,
        "sampling_policy": "chronological natural-prevalence rows retained; no fabricated/cluster-inferred match outcomes",
    }


def _discrete_mutual_information(values: list[float], labels: list[int], bins: int = 5) -> float:
    if not values or len(values) != len(labels) or len(set(labels)) < 2:
        return 0.0
    low, high = min(values), max(values)
    if high <= low:
        return 0.0
    edges = [low + (high - low) * index / bins for index in range(1, bins)]
    joint: dict[tuple[int, int], int] = {}
    value_counts: dict[int, int] = {}
    label_counts: dict[int, int] = {}
    for value, label in zip(values, labels):
        bucket = sum(value > edge for edge in edges)
        joint[(bucket, label)] = joint.get((bucket, label), 0) + 1
        value_counts[bucket] = value_counts.get(bucket, 0) + 1
        label_counts[label] = label_counts.get(label, 0) + 1
    total = len(values)
    result = 0.0
    for (bucket, label), count in joint.items():
        probability = count / total
        result += probability * math.log(
            probability / ((value_counts[bucket] / total) * (label_counts[label] / total))
        )
    return result


def _feature_separation_diagnostics(rows: list[tuple[list[float], int]]) -> dict[str, Any]:
    if not rows:
        return {"status": "insufficient_training_rows", "features": []}
    labels = [label for _, label in rows]
    draw_binary = [int(label == 1) for label in labels]
    non_draw_indices = [index for index, label in enumerate(labels) if label != 1]
    non_draw_binary = [int(labels[index] == 0) for index in non_draw_indices]
    feature_results = []
    for feature_index in range(1, len(rows[0][0])):
        values = [float(features[feature_index]) for features, _ in rows]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        draw_mi = _discrete_mutual_information(values, draw_binary)
        non_draw_mi = _discrete_mutual_information(
            [values[index] for index in non_draw_indices], non_draw_binary
        )
        feature_results.append({
            "feature": CHALLENGER_FEATURE_ORDER[feature_index],
            "variance": variance,
            "draw_mutual_information": draw_mi,
            "win_loss_mutual_information": non_draw_mi,
            "draw_signal_mi_advantage": draw_mi - non_draw_mi,
        })
    feature_results.sort(key=lambda item: item["draw_signal_mi_advantage"], reverse=True)
    return {
        "status": "diagnostic_only",
        "method": "five equal-width bins; chronological training-window rows only; natural class prevalence",
        "max_draw_signal_mi_advantage": feature_results[0]["draw_signal_mi_advantage"] if feature_results else None,
        "top_draw_discriminators": feature_results[:10],
        "features_with_variance_below_0_05": sum(item["variance"] < 0.05 for item in feature_results),
        "feature_count": len(feature_results),
    }


def train_league_model(db: Session, league_key: str) -> dict[str, Any]:
    key = league_key.upper()
    league = get_league(key)
    if league is None:
        return {"status": "unsupported_league", "league_key": key}

    verified_result_count, strict_candidate_count = _strict_evidence_candidate_counts(db, key)
    training_gate_name = (
        "complete_team_technical_stats AND complete_player_match_stats AND pre_match_player_form "
        "AND verified_pre_match_XI AND pre_match_availability_for_both_teams AND verified_pre_match_odds"
    )
    if strict_candidate_count < MIN_TRAINING_MATCHES:
        return {
            "status": "insufficient_verified_history",
            "league_key": key,
            "verified_match_count": verified_result_count,
            "strict_training_eligible_matches": strict_candidate_count,
            "training_quality_eligible_count": strict_candidate_count,
            "excluded_incomplete_match_count": max(0, verified_result_count - strict_candidate_count),
            "training_data_quality_gate": training_gate_name,
            "model_created": False,
        }

    history_query = select(
        HistoricalMatchRecord.id.label("id"),
        HistoricalMatchRecord.provider_match_id.label("provider_match_id"),
        HistoricalMatchRecord.kickoff_utc.label("kickoff_utc"),
        HistoricalMatchRecord.home_team_id.label("home_team_id"),
        HistoricalMatchRecord.away_team_id.label("away_team_id"),
        HistoricalMatchRecord.home_score.label("home_score"),
        HistoricalMatchRecord.away_score.label("away_score"),
        HistoricalMatchRecord.observed_at.label("observed_at"),
        HistoricalMatchRecord.imported_at.label("imported_at"),
        HistoricalMatchRecord.raw_record["half_time_home_score"].as_string().label("half_time_home_score_raw"),
        HistoricalMatchRecord.raw_record["half_time_away_score"].as_string().label("half_time_away_score_raw"),
        HistoricalMatchRecord.raw_record.label("raw_record"),
    ).where(
        HistoricalMatchRecord.league_key == key,
        HistoricalMatchRecord.validation_status == "accepted",
        HistoricalMatchRecord.evidence_status.in_(["official_confirmed", "user_screenshot_confirmed", "independently_cross_checked", "cross_checked", "result_history_match", "independent_result_source_and_accepted_history_match"]),
        HistoricalMatchRecord.match_status.in_(["closed", "ended", "finished"]),
    ).order_by(HistoricalMatchRecord.kickoff_utc.asc(), HistoricalMatchRecord.id.asc())
    # Stream history in bounded batches and retain only independently verified
    # result labels with stable identities and kickoff. The previous implementation materialized every
    # accepted raw JSON payload (12k+ rows) before discovering that none were
    # eligible, exhausting the Render 512 MiB instance during every retry.
    deduplicated: dict[str, _TrainingRecord] = {}
    seen_event_keys: set[str] = set()
    enhanced_feature_event_keys: set[str] = set()
    result_stream = db.execute(
        history_query.execution_options(stream_results=True, yield_per=128)
    )
    for row in result_stream:
        kickoff_utc = row.kickoff_utc
        # SQLite drops timezone metadata from DateTime(timezone=True); the
        # application stores these test/development timestamps in UTC.
        try:
            storage_dialect = db.get_bind().dialect.name
        except Exception:
            storage_dialect = None
        if kickoff_utc is not None and kickoff_utc.tzinfo is None and storage_dialect == "sqlite":
            kickoff_utc = kickoff_utc.replace(tzinfo=timezone.utc)
        record = _TrainingRecord(
            id=row.id,
            provider_match_id=row.provider_match_id,
            kickoff_utc=kickoff_utc,
            home_team_id=row.home_team_id,
            away_team_id=row.away_team_id,
            home_score=row.home_score,
            away_score=row.away_score,
            observed_at=row.observed_at,
            imported_at=row.imported_at,
            half_time_home_score=_coerce_nonnegative_int(row.half_time_home_score_raw),
            half_time_away_score=_coerce_nonnegative_int(row.half_time_away_score_raw),
            raw_record=_compact_training_raw_record(row.raw_record),
        )
        event_key = record.provider_match_id or f"row:{record.id}"
        seen_event_keys.add(event_key)
        current_quality = _training_data_quality(record)
        if not current_quality[0]:
            # Invalid identity, kickoff or result labels remain excluded.
            continue
        if current_quality[0]:
            # Only fully evidenced rows pass the gate above; count them for
            # eligibility reporting and batch-trigger decisions.
            enhanced_feature_event_keys.add(event_key)

        previous = deduplicated.get(event_key)
        if previous is None:
            deduplicated[event_key] = record
            continue
        previous_quality = _training_data_quality(previous)
        current_rich = (
            int(current_quality[0]), current_quality[1],
            int(_has_half_time_record(record)),
        )
        previous_rich = (
            int(previous_quality[0]), previous_quality[1],
            int(_has_half_time_record(previous)),
        )
        current_time = record.imported_at or record.observed_at
        previous_time = previous.imported_at or previous.observed_at
        if current_rich > previous_rich or (
            current_rich == previous_rich and current_time > previous_time
        ):
            deduplicated[event_key] = record

    records = sorted(
        deduplicated.values(),
        key=lambda item: (
            item.kickoff_utc or datetime.min.replace(tzinfo=timezone.utc),
            item.id,
        ),
    )
    enhanced_feature_eligible_count = len(enhanced_feature_event_keys)
    result_verified_record_count = int(verified_result_count)
    excluded_incomplete_count = max(
        0, result_verified_record_count - enhanced_feature_eligible_count
    )
    del deduplicated, seen_event_keys, enhanced_feature_event_keys, result_stream
    last_training_match_at = records[-1].kickoff_utc if records else None

    rows, ratings, form, teams = _build_rows(records)
    challenger_rows, challenger_team_state, _ = build_challenger_rows(records)
    valid_records = [
        record for record in records
        if record.home_team_id and record.away_team_id
        and record.home_score is not None and record.away_score is not None
    ]
    margin_rows = [
        (features, _goal_margin_class(int(record.home_score), int(record.away_score)))
        for (features, _), record in zip(rows, valid_records)
    ]
    # Additional league-local targets trained only from verified full-time scores.
    home_goal_rows = [(features, min(4, int(record.home_score))) for (features, _), record in zip(rows, valid_records)]
    away_goal_rows = [(features, min(4, int(record.away_score))) for (features, _), record in zip(rows, valid_records)]
    total_goal_rows = [(features, min(6, int(record.home_score) + int(record.away_score))) for (features, _), record in zip(rows, valid_records)]
    half_time_full_time_rows = []
    half_time_full_time_group_keys = []
    for (features, full_time_label), record in zip(rows, valid_records):
        half_home = record.half_time_home_score
        half_away = record.half_time_away_score
        if (
            isinstance(half_home, int) and not isinstance(half_home, bool) and half_home >= 0
            and isinstance(half_away, int) and not isinstance(half_away, bool) and half_away >= 0
            and half_home <= int(record.home_score) and half_away <= int(record.away_score)
        ):
            half_time_label = 0 if half_home > half_away else 1 if half_home == half_away else 2
            half_time_full_time_rows.append((features, half_time_label * 3 + full_time_label))
            half_time_full_time_group_keys.append(
                record.kickoff_utc if record.kickoff_utc is not None else ("missing", record.id)
            )
    if len(rows) < MIN_TRAINING_MATCHES or len(teams) < MIN_TEAMS:
        return {
            "status": "insufficient_verified_history",
            "league_key": key,
            "dataset_key": league["dataset"],
            "verified_match_count": len(rows),
            "training_quality_eligible_count": enhanced_feature_eligible_count,
            "strict_training_eligible_matches": enhanced_feature_eligible_count,
            "result_verified_matches_retained": result_verified_record_count,
            "excluded_incomplete_match_count": excluded_incomplete_count,
            "training_data_quality_gate": "complete_team_technical_stats AND complete_player_match_stats AND pre_match_player_form AND verified_pre_match_XI AND pre_match_availability_for_both_teams AND verified_pre_match_odds",
            "team_count": len(teams),
            "minimum_match_count": MIN_TRAINING_MATCHES,
            "minimum_team_count": MIN_TEAMS,
            "model_created": False,
            "reason": "Not enough verified completed matches to train and evaluate a league-isolated model safely.",
        }

    time_group_keys = [
        record.kickoff_utc if record.kickoff_utc is not None else ("missing", record.id)
        for record in valid_records
    ]
    split = _chronological_split_index(time_group_keys, 0.8)
    if split <= 0 or split >= len(rows):
        return {
            "status": "insufficient_chronological_groups",
            "league_key": key,
            "verified_match_count": len(rows),
            "kickoff_time_groups": len(_group_boundaries(time_group_keys)) - 1,
            "model_created": False,
            "reason": "At least two distinct kickoff-time groups are required for a leakage-safe chronological holdout.",
        }
    train_rows, validation_rows = rows[:split], rows[split:]
    draw_data_audit = _draw_data_quality_audit(records, valid_records, challenger_rows)
    draw_data_audit["accepted_verified_records_after_deduplication"] = result_verified_record_count
    draw_data_audit["score_labeled_records"] = result_verified_record_count
    draw_data_audit["score_label_coverage"] = 1.0 if result_verified_record_count else 0.0
    draw_data_audit["usable_model_rows"] = enhanced_feature_eligible_count
    draw_data_audit["model_feature_row_coverage"] = (
        enhanced_feature_eligible_count / result_verified_record_count
        if result_verified_record_count else 0.0
    )
    draw_data_audit["coverage_target_met"] = bool(
        result_verified_record_count
        and draw_data_audit["model_feature_row_coverage"] >= 0.95
    )
    draw_data_audit["strict_training_eligible_matches"] = enhanced_feature_eligible_count
    draw_data_audit["strict_training_eligible_coverage"] = (
        enhanced_feature_eligible_count / len(valid_records) if valid_records else 0.0
    )
    draw_data_audit["result_verified_matches_retained"] = result_verified_record_count
    draw_data_audit["strict_training_eligible_matches"] = enhanced_feature_eligible_count
    draw_data_audit["strict_training_eligible_coverage"] = (
        enhanced_feature_eligible_count / result_verified_record_count
        if result_verified_record_count else 0.0
    )
    draw_data_audit["training_admission_policy"] = (
        "complete_team_technical_stats AND complete_player_match_stats AND pre_match_player_form "
        "AND verified_pre_match_XI AND pre_match_availability_for_both_teams AND verified_pre_match_odds"
    )
    draw_feature_diagnostics = _feature_separation_diagnostics(challenger_rows[:split])
    # Release source/audit records before the repeated nested walk-forward fits.
    del records, valid_records

    challenger_validation = compare_challenger_walk_forward(rows, challenger_rows, time_group_keys)
    challenger_nonlinear_model = (
        _fit_nonlinear(challenger_rows)
        if challenger_rows and len(challenger_rows) == len(rows) else {}
    )
    challenger_draw_weights = (
        _fit_weighted_draw_head(challenger_rows)
        if challenger_rows and len(challenger_rows) == len(rows) else []
    )
    del challenger_rows
    weights = _fit(train_rows)
    margin_train_rows = margin_rows[:split]
    margin_validation_rows = margin_rows[split:]
    margin_weights = _fit_multiclass(margin_train_rows, len(MARGIN_CLASS_NAMES))
    home_goal_weights = _fit_multiclass(home_goal_rows[:split], 5)
    away_goal_weights = _fit_multiclass(away_goal_rows[:split], 5)
    total_goal_weights = _fit_multiclass(total_goal_rows[:split], 7)
    htft_split = _chronological_split_index(half_time_full_time_group_keys, 0.8)
    htft_weights = (
        _fit_multiclass(half_time_full_time_rows[:htft_split], 9)
        if len(half_time_full_time_rows) >= MIN_TRAINING_MATCHES and 0 < htft_split < len(half_time_full_time_rows) else []
    )
    margin_correct = 0
    margin_brier_sum = 0.0
    for features, label in margin_validation_rows:
        margin_probs = _softmax([
            sum(w * x for w, x in zip(class_weights, features))
            for class_weights in margin_weights
        ])
        margin_correct += int(max(range(len(margin_probs)), key=lambda i: margin_probs[i]) == label)
        margin_brier_sum += sum(
            (margin_probs[i] - (1.0 if i == label else 0.0)) ** 2
            for i in range(len(margin_probs))
        )
    correct = 0
    brier_sum = 0.0
    for features, label in validation_rows:
        probs = _softmax([sum(w * x for w, x in zip(class_weights, features)) for class_weights in weights])
        correct += int(max(range(3), key=lambda i: probs[i]) == label)
        brier_sum += sum((probs[i] - (1.0 if i == label else 0.0)) ** 2 for i in range(3))
    home_goal_metrics = _multiclass_metrics(home_goal_weights, home_goal_rows[split:])
    away_goal_metrics = _multiclass_metrics(away_goal_weights, away_goal_rows[split:])
    total_goal_metrics = _multiclass_metrics(total_goal_weights, total_goal_rows[split:])
    metrics = {
        "training_epochs": TRAINING_EPOCHS,
        "train_matches": len(train_rows),
        "validation_matches": len(validation_rows),
        "validation_accuracy": correct / len(validation_rows) if validation_rows else None,
        "validation_log_loss": _log_loss(weights, validation_rows),
        "validation_brier_score": brier_sum / len(validation_rows) if validation_rows else None,
        "goal_margin_validation_accuracy": margin_correct / len(margin_validation_rows) if margin_validation_rows else None,
        "goal_margin_validation_brier_score": margin_brier_sum / len(margin_validation_rows) if margin_validation_rows else None,
        "home_goal_validation": home_goal_metrics,
        "away_goal_validation": away_goal_metrics,
        "total_goal_validation": total_goal_metrics,
        "temporal_split": "first 80% train, final 20% validation; whole kickoff-time groups",
    }
    # Compare the fitted 1X2 model against a simple training-set prevalence
    # baseline on the exact same chronological holdout. This does not train
    # from future results and makes weak league artifacts visible to callers.
    baseline_probabilities = [
        sum(1 for _, label in train_rows if label == class_index) / len(train_rows)
        for class_index in range(len(CLASS_NAMES))
    ] if train_rows else []
    baseline_brier = (
        sum(
            sum(
                (baseline_probabilities[index] - (1.0 if label == index else 0.0)) ** 2
                for index in range(len(CLASS_NAMES))
            )
            for _, label in validation_rows
        ) / len(validation_rows)
        if validation_rows and baseline_probabilities else None
    )
    model_brier = metrics["validation_brier_score"]
    improves_baseline = (
        model_brier is not None and baseline_brier is not None
        and model_brier < baseline_brier
    )
    metrics["prevalence_baseline_brier_score"] = baseline_brier
    metrics["improves_prevalence_baseline"] = improves_baseline
    # Recommendation eligibility uses repeated expanding-window validation,
    # not a single lucky 20% holdout. Keep the original holdout metrics for audit.
    walk_forward_metrics = _walk_forward_validation(rows, group_keys=time_group_keys)
    metrics["walk_forward_validation"] = walk_forward_metrics
    metrics["single_holdout_quality_status"] = (
        "validated_better_than_prevalence_baseline"
        if improves_baseline and len(validation_rows) >= 20
        else "below_or_not_proven_better_than_prevalence_baseline"
    )
    metrics["quality_status"] = walk_forward_metrics["quality_status"]
    metrics["expanded_feature_challenger"] = challenger_validation
    metrics["draw_data_quality_audit"] = draw_data_audit
    metrics["draw_feature_separation"] = draw_feature_diagnostics

    def add_prevalence_baseline(
        metric: dict[str, Any],
        training_rows: list[tuple[list[float], int]],
        holdout_rows: list[tuple[list[float], int]],
        class_count: int,
        prefix: str,
    ) -> None:
        class_rates = [
            sum(1 for _, label in training_rows if label == class_index) / len(training_rows)
            for class_index in range(class_count)
        ] if training_rows else []
        baseline = (
            sum(
                sum(
                    (class_rates[index] - (1.0 if label == index else 0.0)) ** 2
                    for index in range(class_count)
                )
                for _, label in holdout_rows
            ) / len(holdout_rows)
            if holdout_rows and class_rates else None
        )
        model_score = metric.get("validation_brier_score")
        beats = model_score is not None and baseline is not None and model_score < baseline
        metric["prevalence_baseline_brier_score"] = baseline
        metric["improves_prevalence_baseline"] = beats
        metric["quality_status"] = (
            "validated_better_than_prevalence_baseline"
            if beats and len(holdout_rows) >= 20
            else "below_or_not_proven_better_than_prevalence_baseline"
        )

    margin_metrics = _multiclass_metrics(margin_weights, margin_validation_rows)
    metrics["goal_margin_validation"] = margin_metrics
    add_prevalence_baseline(
        margin_metrics, margin_train_rows, margin_validation_rows,
        len(MARGIN_CLASS_NAMES), "goal_margin",
    )
    add_prevalence_baseline(
        home_goal_metrics, home_goal_rows[:split], home_goal_rows[split:], 5, "home_goal",
    )
    add_prevalence_baseline(
        away_goal_metrics, away_goal_rows[:split], away_goal_rows[split:], 5, "away_goal",
    )
    add_prevalence_baseline(
        total_goal_metrics, total_goal_rows[:split], total_goal_rows[split:], 7, "total_goal",
    )
    artifact = {
        "classes": CLASS_NAMES,
        "goal_margin_classes": MARGIN_CLASS_NAMES,
        "goal_margin_weights": margin_weights,
        "home_goal_weights": home_goal_weights,
        "away_goal_weights": away_goal_weights,
        "total_goal_weights": total_goal_weights,
        "half_time_full_time_weights": htft_weights,
        "half_time_full_time_sample_count": len(half_time_full_time_rows) if htft_weights else 0,
        "half_time_full_time_classes": ["home_home", "home_draw", "home_away", "draw_home", "draw_draw", "draw_away", "away_home", "away_draw", "away_away"],
        "goal_class_names": ["0", "1", "2", "3", "4+"],
        "total_goal_class_names": ["0", "1", "2", "3", "4", "5", "6+"],
        "feature_order": ["intercept", "elo_difference", "recent_points_difference", "recent_goal_difference"],
        "weights": weights,
        "team_ratings": ratings,
        "team_form": form,
        "expanded_feature_challenger": {
            "feature_order": CHALLENGER_FEATURE_ORDER,
            "classifier": "one_hidden_layer_tanh_neural_network",
            "nonlinear_model": challenger_nonlinear_model,
            "draw_weights": challenger_draw_weights,
            "draw_positive_class_weight": DRAW_POSITIVE_CLASS_WEIGHT,
            "draw_calibration": {
                "method": "platt_scaling",
                "a": (challenger_validation.get("draw_decision_policy") or {}).get("platt_a", 1.0),
                "b": (challenger_validation.get("draw_decision_policy") or {}).get("platt_b", 0.0),
            },
            "draw_decision_threshold": (challenger_validation.get("draw_decision_policy") or {}).get("production_threshold"),
            "team_state": challenger_team_state,
            "production_enabled": bool(challenger_validation.get("production_enabled")),
        },
        "trained_through": last_training_match_at.isoformat() if last_training_match_at else None,
    }
    existing = db.scalar(select(LeagueModelArtifact).where(LeagueModelArtifact.league_key == key))
    if existing is None:
        existing = LeagueModelArtifact(league_key=key, model_version=MODEL_VERSION)
        db.add(existing)
    existing.model_version = MODEL_VERSION
    existing.status = "ready"
    existing.sample_count = len(rows)
    existing.team_count = len(teams)
    existing.artifact = artifact
    existing.metrics = metrics
    existing.trained_at = datetime.now(timezone.utc)
    existing.last_training_match_at = last_training_match_at
    db.commit()
    return {
        "status": "trained",
        "league_key": key,
        "dataset_key": league["dataset"],
        "model_version": MODEL_VERSION,
        "sample_count": len(rows),
        "verified_match_count": len(rows),
        "result_verified_matches_retained": result_verified_record_count,
        "training_quality_eligible_count": enhanced_feature_eligible_count,
        "strict_training_eligible_matches": enhanced_feature_eligible_count,
        "excluded_incomplete_match_count": excluded_incomplete_count,
        "training_data_quality_gate": (
            "complete_team_technical_stats AND complete_player_match_stats AND "
            "pre_match_player_form AND verified_pre_match_XI AND "
            "pre_match_availability_for_both_teams AND verified_pre_match_odds"
        ),
        "model_created": True,
        "team_count": len(teams),
        "metrics": metrics,
        "trained_at": existing.trained_at.isoformat() if existing.trained_at else None,
    }


def _draw_validation_gate(metrics: dict[str, Any], challenger_enabled: bool) -> dict[str, Any]:
    """Require draw recall/F1/calibration and verified, sufficiently covered data strata."""
    expanded = (metrics or {}).get("expanded_feature_challenger") or {}
    diagnostics = expanded.get("class_diagnostics") or {}
    selected_name = "challenger" if challenger_enabled else "champion"
    selected = diagnostics.get(selected_name) or {}
    if not challenger_enabled:
        walk = ((metrics or {}).get("walk_forward_validation") or {}).get("class_diagnostics") or {}
        actual = walk.get("validation_class_counts") or {}
        predicted = walk.get("predicted_class_counts") or {}
        confusion = walk.get("confusion_matrix_true_by_predicted") or {}
        draw_hits = int((confusion.get("draw") or {}).get("draw", 0) or 0)
        draw_picks_from_matrix = int(predicted.get("draw", 0) or 0)
        selected = {
            "actual_counts": actual,
            "predicted_counts": predicted,
            "draw_top_picks": draw_picks_from_matrix,
            "draw_recall": (walk.get("class_recall") or {}).get("draw"),
            "draw_precision": draw_hits / draw_picks_from_matrix if draw_picks_from_matrix else None,
        }
    draw_policy = expanded.get("draw_decision_policy") or {}
    actual = selected.get("actual_counts") or {}
    predicted = selected.get("predicted_counts") or {}
    actual_draws = int(actual.get("draw", 0) or 0)
    total_actual = sum(int(value or 0) for value in actual.values())
    draw_prevalence = actual_draws / total_actual if total_actual else 0.0
    draw_top_picks = int(selected.get("draw_top_picks", predicted.get("draw", 0)) or 0)
    recall_value = selected.get("draw_recall", (selected.get("class_recall") or {}).get("draw"))
    precision_value = selected.get("draw_precision", (selected.get("class_precision") or {}).get("draw"))
    draw_recall = float(recall_value or 0.0)
    draw_precision = float(precision_value) if precision_value is not None else None
    draw_f1_value = selected.get("draw_f1")
    draw_f1 = float(draw_f1_value) if draw_f1_value is not None else (
        2 * draw_precision * draw_recall / (draw_precision + draw_recall)
        if draw_precision is not None and draw_precision + draw_recall > 0 else 0.0
    )
    draw_ece_value = selected.get("draw_ece")
    draw_ece = float(draw_ece_value) if draw_ece_value is not None else None

    audit = (metrics or {}).get("draw_data_quality_audit") or {}
    coverage = float(audit.get("model_feature_row_coverage") or 0.0)
    time_strata = audit.get("time_strata") or {}
    strength_strata = audit.get("strength_scenario_strata") or {}
    time_strata_pass = (
        set(time_strata) == {"last_3_months", "last_6_months", "last_12_months"}
        and all(
            int(item.get("matches", 0) or 0) > 0
            and float(item.get("draw_rate") or 0.0) >= 0.05
            for item in time_strata.values()
        )
    )
    strength_strata_pass = (
        set(strength_strata) == {"balanced_strength", "home_favored", "away_favored"}
        and all(
            int(item.get("matches", 0) or 0) > 0
            and float(item.get("draw_rate") or 0.0) >= 0.05
            for item in strength_strata.values()
        )
    )
    verified_labels_pass = audit.get("verified_label_sources_only") is True
    data_quality_pass = (
        coverage >= 0.95
        and time_strata_pass
        and strength_strata_pass
        and verified_labels_pass
        and int(audit.get("synthetic_or_weak_labels_added", 0) or 0) == 0
    )
    feature_diagnostics = (metrics or {}).get("draw_feature_separation") or {}
    mi_advantage_value = feature_diagnostics.get("max_draw_signal_mi_advantage")
    mi_advantage = float(mi_advantage_value) if mi_advantage_value is not None else None
    feature_signal_pass = mi_advantage is not None and mi_advantage >= 0.1

    passed = (
        draw_policy.get("status") == "nested_threshold_candidate"
        and draw_policy.get("production_threshold") is not None
        and draw_top_picks >= 10
        and draw_recall >= 0.75
        and draw_f1 >= 0.85
        and draw_ece is not None and draw_ece < 0.03
        and draw_precision is not None
        and draw_precision > draw_prevalence
        and data_quality_pass
        and feature_signal_pass
    )
    return {
        "status": "passed" if passed else "blocked",
        "selected_model": selected_name,
        "draw_top_picks": draw_top_picks,
        "draw_recall": draw_recall,
        "draw_precision": draw_precision,
        "draw_f1": draw_f1,
        "draw_ece": draw_ece,
        "draw_prevalence": draw_prevalence,
        "data_quality": {
            "model_feature_row_coverage": coverage,
            "coverage_target": 0.95,
            "coverage_pass": coverage >= 0.95,
            "verified_label_sources_only": verified_labels_pass,
            "label_accuracy_claim": audit.get("label_accuracy_claim"),
            "time_strata_pass": time_strata_pass,
            "time_strata": time_strata,
            "strength_strata_pass": strength_strata_pass,
            "strength_scenario_strata": strength_strata,
            "synthetic_or_weak_labels_added": audit.get("synthetic_or_weak_labels_added"),
            "pass": data_quality_pass,
        },
        "feature_signal": {
            "max_draw_signal_mi_advantage": mi_advantage,
            "target_mutual_information_gap": 0.1,
            "pass": feature_signal_pass,
        },
        "targets": {
            "minimum_draw_top_picks": 10,
            "draw_recall": 0.75,
            "draw_f1": 0.85,
            "draw_ece_max_exclusive": 0.03,
            "draw_precision_above_prevalence": True,
            "model_feature_row_coverage": 0.95,
            "time_and_strength_strata_min_draw_rate": 0.05,
            "draw_feature_mi_advantage": 0.1,
        },
        "decision_threshold": draw_policy.get("production_threshold"),
        "nested_threshold_status": draw_policy.get("status", "missing"),
        "reason": None if passed else (
            "平局专项验证未同时达到全部门槛：召回率≥75%、F1≥0.85、ECE<0.03、"
            "平局精确率高于基准占比、样本覆盖率≥95%、时间/强弱分层齐全且平局占比≥5%、"
            "平局特征互信息优势≥0.1。未通过时保持研究状态，不输出正式推荐。"
        ),
    }

def get_league_model_status(db: Session, league_key: str) -> dict[str, Any]:
    key = league_key.upper()
    artifact = db.scalar(select(LeagueModelArtifact).where(LeagueModelArtifact.league_key == key))
    if artifact is None:
        return {"status": "not_trained", "league_key": key, "model_ready": False}
    artifact_data = artifact.artifact or {}
    model_current = artifact.model_version == MODEL_VERSION
    strict_training_count = count_training_eligible_matches(db, key)
    strict_artifact_current = (
        strict_training_count >= MIN_TRAINING_MATCHES
        and int(artifact.sample_count or 0) <= strict_training_count
    )
    multi_market_ready = (
        len(artifact_data.get("home_goal_weights", [])) == 5
        and len(artifact_data.get("away_goal_weights", [])) == 5
        and len(artifact_data.get("total_goal_weights", [])) == 7
    )
    model_ready = artifact.status == "ready" and model_current and strict_artifact_current
    status_metrics = artifact.metrics or {}
    status_challenger_enabled = (
        artifact_data.get("expanded_feature_challenger", {}).get("production_enabled") is True
        and status_metrics.get("expanded_feature_challenger", {}).get("production_enabled") is True
    )
    draw_validation = _draw_validation_gate(status_metrics, status_challenger_enabled)
    overall_quality_pass = (
        status_metrics.get("quality_status") == "validated_better_than_prevalence_baseline"
        or status_challenger_enabled
    )
    return {
        "status": (
            artifact.status if model_ready
            else "blocked_strict_training_evidence" if model_current and not strict_artifact_current
            else "stale_artifact_requires_retraining"
            if not model_current else "blocked_strict_training_evidence"
        ),
        "league_key": key,
        "model_version": artifact.model_version,
        "required_model_version": MODEL_VERSION,
        "model_current": model_current,
        "model_ready": model_ready,
        "strict_training_eligible_matches": strict_training_count,
        "artifact_sample_count_matches_strict_history": strict_artifact_current,
        "multi_market_ready": model_ready and multi_market_ready,
        "draw_validation": draw_validation,
        "recommendation_eligible": model_ready and overall_quality_pass and draw_validation["status"] == "passed",
        "quality_status": (
            "blocked_strict_training_evidence" if not strict_artifact_current
            else "validated_better_than_prevalence_baseline"
            if model_current
            and artifact_data.get("expanded_feature_challenger", {}).get("production_enabled") is True
            and (artifact.metrics or {}).get("expanded_feature_challenger", {}).get("production_enabled") is True
            else (artifact.metrics or {}).get("quality_status", "not_evaluated")
            if model_current else "stale_artifact_requires_retraining"
        ),
        "market_quality": {
            "one_x_two": (
                "blocked_strict_training_evidence" if not model_ready
                else "draw_validation_blocked"
                if draw_validation["status"] != "passed"
                else "validated_better_than_prevalence_baseline"
                if overall_quality_pass
                else status_metrics.get("quality_status", "not_evaluated")
            ),
            "handicap_1x2": ((artifact.metrics or {}).get("goal_margin_validation") or {}).get("quality_status", "not_evaluated") if model_ready else "unavailable_strict_training_evidence",
            "home_goal_bands": ((artifact.metrics or {}).get("home_goal_validation") or {}).get("quality_status", "not_evaluated") if model_ready else "unavailable_strict_training_evidence",
            "away_goal_bands": ((artifact.metrics or {}).get("away_goal_validation") or {}).get("quality_status", "not_evaluated") if model_ready else "unavailable_strict_training_evidence",
            "goal_totals": ((artifact.metrics or {}).get("total_goal_validation") or {}).get("quality_status", "not_evaluated") if model_ready else "unavailable_strict_training_evidence",
        },
        "modules": {
            "one_x_two": (
                "trained_quality_pass"
                if model_ready and overall_quality_pass and draw_validation["status"] == "passed"
                else "trained_quality_warning_draw_validation_blocked"
                if model_ready and draw_validation["status"] != "passed"
                else "trained_quality_warning" if model_ready else "unavailable"
            ),
            "handicap_1x2": (
                "trained_quality_pass"
                if model_ready
                and len(artifact_data.get("goal_margin_weights", [])) == len(MARGIN_CLASS_NAMES)
                and ((artifact.metrics or {}).get("goal_margin_validation") or {}).get("quality_status") == "validated_better_than_prevalence_baseline"
                else "trained_quality_warning"
                if model_ready and len(artifact_data.get("goal_margin_weights", [])) == len(MARGIN_CLASS_NAMES)
                else "unavailable"
            ),
            "exact_score": (
                "trained_quality_pass"
                if multi_market_ready
                and ((artifact.metrics or {}).get("home_goal_validation") or {}).get("quality_status") == "validated_better_than_prevalence_baseline"
                and ((artifact.metrics or {}).get("away_goal_validation") or {}).get("quality_status") == "validated_better_than_prevalence_baseline"
                else "trained_quality_warning" if multi_market_ready else "needs_retraining"
            ),
            "goal_totals": (
                "trained_quality_pass"
                if multi_market_ready
                and ((artifact.metrics or {}).get("total_goal_validation") or {}).get("quality_status") == "validated_better_than_prevalence_baseline"
                else "trained_quality_warning" if multi_market_ready else "needs_retraining"
            ),
            "half_time_full_time": "trained" if model_ready and len(artifact_data.get("half_time_full_time_weights", [])) == 9 else "unavailable_strict_training_evidence" if not model_ready else "unavailable_no_verified_half_time_history",
            "corners": "unavailable_no_verified_corner_history",
            "set_pieces": "unavailable_no_verified_set_piece_history",
            "live_odds": "audit_only_not_model_input",
            "lineups_injuries": "not_in_model_inputs",
        },
        "sample_count": artifact.sample_count,
        "team_count": artifact.team_count,
        "metrics": artifact.metrics,
        "trained_at": artifact.trained_at.isoformat() if artifact.trained_at else None,
    }


def predict_from_league_model(
    db: Session, league_key: str, home_team_id: str, away_team_id: str,
    kickoff_utc: datetime | None = None,
) -> dict[str, Any]:
    key = league_key.upper()
    league = get_league(key)
    if league is None:
        return {"status": "blocked", "reason": "Unsupported league."}
    artifact_row = db.scalar(select(LeagueModelArtifact).where(
        LeagueModelArtifact.league_key == key, LeagueModelArtifact.status == "ready"
    ))
    if artifact_row is None:
        return {"status": "blocked", "reason": "No trained, validated model exists for this league."}
    strict_training_count = count_training_eligible_matches(db, key)
    if (
        strict_training_count < MIN_TRAINING_MATCHES
        or int(artifact_row.sample_count or 0) > strict_training_count
    ):
        return {
            "status": "blocked",
            "reason": "该联赛现有模型工件并非由当前六类完整证据准入的历史样本训练；严格合格样本不足，已阻止使用旧工件。",
            "league_key": key,
            "strict_training_eligible_matches": strict_training_count,
            "stored_artifact_sample_count": int(artifact_row.sample_count or 0),
            "recommendation_eligible": False,
        }
    if artifact_row.model_version != MODEL_VERSION:
        return {
            "status": "blocked",
            "reason": "模型训练版本已过期；当前算法已修复同开赛时间数据泄漏，必须重新训练后才能预测。",
            "stored_model_version": artifact_row.model_version,
            "required_model_version": MODEL_VERSION,
            "recommendation_eligible": False,
        }
    artifact = artifact_row.artifact or {}
    # A trained artifact is not automatically a trustworthy predictor. Refuse
    # to emit a completed forecast unless chronological walk-forward validation
    # proves the 1X2 model beats the prevalence baseline.
    model_metrics = artifact_row.metrics or {}
    model_quality = model_metrics.get("quality_status", "not_evaluated")
    challenger_artifact = artifact.get("expanded_feature_challenger", {})
    nonlinear_model = challenger_artifact.get("nonlinear_model") or {}
    challenger_enabled = (
        challenger_artifact.get("production_enabled") is True
        and nonlinear_model.get("kind") == "tanh_mlp_1x12_softmax"
        and len(nonlinear_model.get("mean", [])) == len(CHALLENGER_FEATURE_ORDER)
        and model_metrics.get("expanded_feature_challenger", {}).get("production_enabled") is True
    )
    if challenger_enabled:
        model_quality = "validated_better_than_prevalence_baseline"
    draw_validation = _draw_validation_gate(model_metrics, challenger_enabled)
    if model_quality != "validated_better_than_prevalence_baseline":
        return {
            "status": "blocked",
            "reason": (
                "该联赛 1X2 模型尚未通过时间顺序滚动回测，不能证明优于简单基准；"
                "为避免把未经验证的概率当作可靠预测，已停止输出正式预测。"
            ),
            "league_key": key,
            "model_version": artifact_row.model_version,
            "model_quality": model_quality,
            "validation_metrics": model_metrics,
            "recommendation_eligible": False,
        }
    ratings = artifact.get("team_ratings", {})
    form_data = artifact.get("team_form", {})
    form = {team_id: [(int(item[0]), int(item[1])) for item in rows] for team_id, rows in form_data.items()}
    features = _features(home_team_id, away_team_id, ratings, form)
    weights = artifact.get("weights", [])
    if len(weights) != 3:
        return {"status": "blocked", "reason": "Stored model artifact is malformed."}
    one_x_two_features = features
    one_x_two_weights = weights
    active_feature_order = ["intercept", "elo_difference", "recent_points_difference", "recent_goal_difference"]
    one_x_two_model_source = "baseline_champion"
    if challenger_enabled:
        one_x_two_features = challenger_features_for_prediction(
            challenger_artifact.get("team_state", {}),
            home_team_id,
            away_team_id,
            kickoff_utc,
        )
        one_x_two_weights = []
        active_feature_order = CHALLENGER_FEATURE_ORDER
        one_x_two_model_source = "expanded_feature_challenger"
    probabilities = (
        _nonlinear_probabilities(nonlinear_model, one_x_two_features)
        if challenger_enabled else _softmax([
            sum(float(w) * x for w, x in zip(class_weights, one_x_two_features))
            for class_weights in one_x_two_weights
        ])
    )
    draw_decision_threshold = challenger_artifact.get("draw_decision_threshold")
    draw_head_applied = False
    if challenger_enabled and draw_decision_threshold is not None:
        draw_weights = challenger_artifact.get("draw_weights", [])
        if len(draw_weights) == 2 and all(len(row) == len(one_x_two_features) for row in draw_weights):
            draw_probability = _weighted_draw_probability(
                draw_weights,
                one_x_two_features,
                float(challenger_artifact.get("draw_positive_class_weight", DRAW_POSITIVE_CLASS_WEIGHT)),
            )
            probabilities = combine_draw_probability(probabilities, draw_probability)
            calibration = challenger_artifact.get("draw_calibration") or {}
            probabilities = _apply_platt_to_distribution(
                probabilities,
                float(calibration.get("a", 1.0)),
                float(calibration.get("b", 0.0)),
            )
            one_x_two_model_source = "expanded_feature_challenger_draw_hybrid_platt"
            draw_head_applied = True
    # The draw threshold is a separate recommendation gate, not a class-mapping
    # override. When no validated threshold exists, report the true 3-way argmax
    # rather than silently forcing every non-home/away result into those two classes.
    preferred_outcome = CLASS_NAMES[max(range(len(probabilities)), key=lambda index: probabilities[index])]
    one_x_two_prediction = {
        "status": "completed" if draw_validation["status"] == "passed" else "research_only",
        "probabilities": {
            "home_win": round(probabilities[0] * 100, 2),
            "draw": round(probabilities[1] * 100, 2),
            "away_win": round(probabilities[2] * 100, 2),
        },
        "preferred_outcome": preferred_outcome,
        "decision_rule": "nested_chronological_draw_threshold" if draw_decision_threshold is not None else "three_way_probability_argmax_without_draw_recommendation_gate",
        "draw_decision_threshold": draw_decision_threshold,
        "draw_head_applied": draw_head_applied,
        "model_source": one_x_two_model_source,
        "recommendation_eligible": draw_validation["status"] == "passed",
        "quality_warning": draw_validation["reason"] if draw_validation["status"] != "passed" else None,
    }
    margin_weights = artifact.get("goal_margin_weights", [])
    handicap_quality_status = (
        ((artifact_row.metrics or {}).get("goal_margin_validation") or {}).get(
            "quality_status", "not_evaluated"
        )
    )
    handicap_prediction = {"status": "unavailable", "reason": "The stored artifact has no trained goal-margin model."}
    if len(margin_weights) == len(MARGIN_CLASS_NAMES):
        margin_probs = _softmax([
            sum(float(w) * x for w, x in zip(class_weights, features))
            for class_weights in margin_weights
        ])
        # This is a model-generated scenario line, not a bookmaker handicap.
        home_handicap = -1 if probabilities[0] >= probabilities[2] else 1
        if home_handicap == -1:
            home_win = sum(margin_probs[5:])
            draw = margin_probs[4]
            home_lose = sum(margin_probs[:4])
        else:
            home_win = sum(margin_probs[3:])
            draw = margin_probs[2]
            home_lose = sum(margin_probs[:2])
        handicap_prediction = {
            "status": "completed",
            "handicap_side": "home",
            "home_handicap": home_handicap,
            "line_source": "model_scenario_not_market_odds",
            "validation_quality": handicap_quality_status,
            "recommendation_eligible": handicap_quality_status == "validated_better_than_prevalence_baseline",
            "quality_warning": (
                None if handicap_quality_status == "validated_better_than_prevalence_baseline"
                else "该联赛让球模型尚未证明优于简单基准；概率仅供研究，不应作为可靠方向推荐。" if draw_validation["status"] != "passed"
                else "该联赛让球模型尚未证明优于简单基准；概率仅供研究，不应作为可靠方向推荐。"
            ),
            "probabilities": {
                "handicap_home_win": round(home_win * 100, 2),
                "handicap_draw": round(draw * 100, 2),
                "handicap_home_lose": round(home_lose * 100, 2),
            },
            "goal_margin_distribution": {
                name: round(value * 100, 2)
                for name, value in zip(MARGIN_CLASS_NAMES, margin_probs)
            },
        }
    def class_probabilities(class_weights: list[list[float]]) -> list[float]:
        return _softmax([
            sum(float(w) * x for w, x in zip(class_weights, features))
            for class_weights in class_weights
        ])

    home_goal_weights = artifact.get("home_goal_weights", [])
    away_goal_weights = artifact.get("away_goal_weights", [])
    total_goal_weights = artifact.get("total_goal_weights", [])
    htft_weights = artifact.get("half_time_full_time_weights", [])
    score_prediction = {"status": "unavailable", "reason": "The league artifact must be retrained with the multi-market model."}
    totals_prediction = {"status": "unavailable", "reason": "The league artifact must be retrained with the multi-market model."}
    if len(home_goal_weights) == 5 and len(away_goal_weights) == 5 and len(total_goal_weights) == 7:
        home_goal_probs = class_probabilities(home_goal_weights)
        away_goal_probs = class_probabilities(away_goal_weights)
        total_goal_probs = class_probabilities(total_goal_weights)
        score_cells = []
        for h, hp in enumerate(home_goal_probs):
            for a, ap in enumerate(away_goal_probs):
                score_cells.append({
                    "home_goals": "4+" if h == 4 else h,
                    "away_goals": "4+" if a == 4 else a,
                    "probability": round(hp * ap * 100, 3),
                    "joint_method": "independent_home_away_goal_marginals",
                })
        exact_scores = sorted(
            [cell for cell in score_cells if isinstance(cell["home_goals"], int) and isinstance(cell["away_goals"], int)],
            key=lambda cell: cell["probability"], reverse=True
        )
        # The 4+ tail is represented as four only for this explicitly approximate
        # scoreline-implied 1X2 cross-check; it is never labelled an exact score.
        implied_home = implied_draw = implied_away = 0.0
        scoreline_implied_over_25 = 0.0
        for h, hp in enumerate(home_goal_probs):
            for a, ap in enumerate(away_goal_probs):
                joint = hp * ap
                if h > a:
                    implied_home += joint
                elif h == a:
                    implied_draw += joint
                else:
                    implied_away += joint
                if h + a >= 3:
                    scoreline_implied_over_25 += joint
        scoreline_implied_1x2 = {
            "home_win": round(implied_home * 100, 2),
            "draw": round(implied_draw * 100, 2),
            "away_win": round(implied_away * 100, 2),
            "tail_assumption": "4+ goals are represented as exactly 4 for comparison only",
        }
        primary_1x2 = {name: round(value * 100, 2) for name, value in zip(CLASS_NAMES, probabilities)}
        consistency = _scoreline_consistency(primary_1x2, scoreline_implied_1x2)
        home_goal_quality = ((artifact_row.metrics or {}).get("home_goal_validation") or {}).get("quality_status", "not_evaluated")
        away_goal_quality = ((artifact_row.metrics or {}).get("away_goal_validation") or {}).get("quality_status", "not_evaluated")
        score_recommendation_eligible = (
            draw_validation["status"] == "passed"
            and consistency["status"] == "close"
            and home_goal_quality == "validated_better_than_prevalence_baseline"
            and away_goal_quality == "validated_better_than_prevalence_baseline"
        )
        score_prediction = {
            "status": "completed",
            "method": "league_local_multiclass_goal_models",
            "joint_distribution_assumption": "home_away_goal_marginals_independent",
            "top_scorelines": exact_scores[:5],
            "scoreline_distribution": score_cells,
            "home_goal_bands": {str(i) if i < 4 else "4+": round(p * 100, 2) for i, p in enumerate(home_goal_probs)},
            "away_goal_bands": {str(i) if i < 4 else "4+": round(p * 100, 2) for i, p in enumerate(away_goal_probs)},
            "scoreline_implied_1x2_approx": scoreline_implied_1x2,
            "consistency_check": consistency,
            "validation_quality": {"home_goal_bands": home_goal_quality, "away_goal_bands": away_goal_quality},
            "recommendation_eligible": score_recommendation_eligible,
            "quality_warning": (
                draw_validation["reason"] if draw_validation["status"] != "passed" else
                None if score_recommendation_eligible else
                "比分模型未同时通过主客队进球分布独立验证及与 1X2 的一致性检查；比分仅供研究，不作为可靠推荐。"
            ),
            "scoreline_total_probability": round(sum(cell["probability"] for cell in score_cells), 2),
        }
        totals_quality_status = (
            ((artifact_row.metrics or {}).get("total_goal_validation") or {}).get(
                "quality_status", "not_evaluated"
            )
        )
        consistency_difference = abs(sum(total_goal_probs[3:]) - scoreline_implied_over_25)
        consistency_status = "close" if consistency_difference <= 0.05 else "review_required"
        totals_recommendation_eligible = (
            totals_quality_status == "validated_better_than_prevalence_baseline"
            and consistency_status == "close"
        )
        totals_prediction = {
            "status": "completed",
            "method": "league_local_multiclass_total_goals",
            "distribution": {str(i) if i < 6 else "6+": round(p * 100, 2) for i, p in enumerate(total_goal_probs)},
            "under_2_5": round(sum(total_goal_probs[:3]) * 100, 2),
            "over_2_5": round(sum(total_goal_probs[3:]) * 100, 2),
            "over_2_5_line_source": "trained_historical_total_goal_classifier",
            "validation_quality": totals_quality_status,
            "consistency_status": consistency_status,
            "consistency_difference_percentage_points": round(consistency_difference * 100, 2),
            "scoreline_implied_over_2_5": round(scoreline_implied_over_25 * 100, 2),
            "recommendation_eligible": totals_recommendation_eligible,
            "quality_warning": (
                None if totals_recommendation_eligible else
                "大小球模型未同时通过独立历史验证和比分分布一致性检查；概率仅供研究，不作为可靠推荐。"
            ),
        }

    htft_prediction = {"status": "unavailable", "reason": "No sufficient verified half-time score history; this league requires at least 100 verified HT/FT records."}
    if len(htft_weights) == 9:
        htft_probs = class_probabilities(htft_weights)
        htft_names = artifact.get("half_time_full_time_classes", [
            "home_home", "home_draw", "home_away", "draw_home", "draw_draw", "draw_away",
            "away_home", "away_draw", "away_away",
        ])
        htft_prediction = {
            "status": "completed",
            "sample_count": artifact.get("half_time_full_time_sample_count", 0),
            "distribution": {name: round(value * 100, 2) for name, value in zip(htft_names, htft_probs)},
            "class_order": "half_time_result_then_full_time_result",
        }

    return {
        "status": "completed",
        "league_key": key,
        "model_version": artifact_row.model_version,
        "training_sample_count": artifact_row.sample_count,
        "prediction_scope": "league_isolated_current_model_1x2_with_research_only_modules_as_available",
        "recommendation_eligible": draw_validation["status"] == "passed",
        "draw_validation": draw_validation,
        "one_x_two_prediction": one_x_two_prediction,
        "handicap_prediction": handicap_prediction,
        "score_prediction": score_prediction,
        "totals_prediction": totals_prediction,
        "half_time_full_time_prediction": htft_prediction,
        "market_module_status": {
            "one_x_two": "trained_quality_pass" if draw_validation["status"] == "passed" else "blocked_draw_validation",
            "handicap_1x2": (
                "trained_quality_pass"
                if handicap_prediction.get("status") == "completed"
                and handicap_quality_status == "validated_better_than_prevalence_baseline"
                else "trained_quality_warning"
                if handicap_prediction.get("status") == "completed"
                else "unavailable"
            ),
            "exact_score": (
                "trained_quality_pass" if score_prediction.get("recommendation_eligible") is True
                else "trained_quality_warning" if score_prediction.get("status") == "completed"
                else score_prediction.get("status")
            ),
            "goal_totals": (
                "trained_quality_pass" if totals_prediction.get("recommendation_eligible") is True
                else "trained_quality_warning" if totals_prediction.get("status") == "completed"
                else totals_prediction.get("status")
            ),
            "half_time_full_time": "trained" if len(htft_weights) == 9 else "unavailable_no_verified_half_time_history",
            "corners": "unavailable_no_verified_corner_history",
            "set_pieces": "unavailable_no_verified_set_piece_history",
            "live_odds": "audit_only_not_model_input",
            "lineups_injuries": "not_in_model_inputs",
        },
        "model_version": artifact_row.model_version,
        "league_key": key,
        "home_team_id": home_team_id,
        "away_team_id": away_team_id,
        "probabilities": {name: round(value * 100, 2) for name, value in zip(CLASS_NAMES, probabilities)},
        "training_sample_count": artifact_row.sample_count,
        "validation_metrics": artifact_row.metrics,
        "model_quality": (
            "validated_better_than_prevalence_baseline"
            if one_x_two_model_source == "expanded_feature_challenger"
            else (artifact_row.metrics or {}).get("quality_status", "not_evaluated")
        ),
        "one_x_two_model_source": one_x_two_model_source,
        "draw_validation": draw_validation,
        "market_quality": {
            "one_x_two": "draw_validation_blocked" if draw_validation["status"] != "passed" else (artifact_row.metrics or {}).get("quality_status", "not_evaluated"),
            "handicap_1x2": ((artifact_row.metrics or {}).get("goal_margin_validation") or {}).get("quality_status", "not_evaluated"),
            "home_goal_bands": ((artifact_row.metrics or {}).get("home_goal_validation") or {}).get("quality_status", "not_evaluated"),
            "away_goal_bands": ((artifact_row.metrics or {}).get("away_goal_validation") or {}).get("quality_status", "not_evaluated"),
            "goal_totals": ((artifact_row.metrics or {}).get("total_goal_validation") or {}).get("quality_status", "not_evaluated"),
        },
        "trained_through": artifact.get("trained_through"),
        "feature_values": dict(zip(active_feature_order, one_x_two_features)),
        "prediction_scope": "league-isolated historical multi-market baseline: 1X2, goal-margin handicap, exact-score bands and totals; exact score joint distribution assumes independent home/away goal marginals; HT/FT only when at least 100 verified period-score records exist; current injuries, official lineups, market odds, weather, corners and set-piece events are not model inputs",
    }


def resolve_team_ids(db: Session, league_key: str, home_name: str, away_name: str) -> tuple[str | None, str | None]:
    """Resolve exact team names to one provider ID each; refuse ambiguous aliases."""
    key = league_key.upper()
    # Only fetch identity columns; the Championship archive contains many
    # large raw provider payloads that are irrelevant to team-ID resolution.
    rows = db.execute(select(
        HistoricalMatchRecord.home_team, HistoricalMatchRecord.home_team_id,
        HistoricalMatchRecord.away_team, HistoricalMatchRecord.away_team_id,
    ).where(
        HistoricalMatchRecord.league_key == key,
        HistoricalMatchRecord.validation_status == "accepted",
    )).all()
    def resolve(name: str) -> str | None:
        needle = " ".join(name.casefold().split())
        matches = set()
        for home_team, home_id, away_team, away_id in rows:
            if home_team and " ".join(home_team.casefold().split()) == needle and home_id:
                matches.add(home_id)
            if away_team and " ".join(away_team.casefold().split()) == needle and away_id:
                matches.add(away_id)
        return next(iter(matches)) if len(matches) == 1 else None
    return resolve(home_name), resolve(away_name)
