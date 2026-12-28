"""Offline, league-isolated evaluation of pre-match 1X2 odds fusion.

This module never changes production predictions. It only pairs a completed,
pre-kickoff ModelRun with a no-vig market snapshot that was already available
when that run started, then evaluates market blending on expanding time folds.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from math import log
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session
from fastapi import APIRouter, Depends

from app.database import get_db

from app.models import Match, ModelRun, OddsMarketSnapshot
from app.services.web_crawler import canonical_match_key
from app.models_history import HistoricalMatchRecord

router = APIRouter()

OUTCOMES = ("home_win", "draw", "away_win")
MARKET_KEYS = ("home", "draw", "away")
MIN_OBSERVATIONS = 60
ALLOWED_LEAGUES = {"EPL", "EFL_CHAMPIONSHIP", "LALIGA", "SERIE_A", "BUNDESLIGA", "LIGUE_1", "J_LEAGUE", "A_LEAGUE_MEN"}
FOLD_COUNT = 4
BLEND_WEIGHTS = tuple(round(i / 20, 2) for i in range(21))


def _utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _probabilities(raw: Any, keys: tuple[str, str, str]) -> list[float] | None:
    if not isinstance(raw, dict):
        return None
    try:
        values = [float(raw[key]) for key in keys]
    except (KeyError, TypeError, ValueError):
        return None
    # Persisted probabilities are percentages. Reject malformed or partial data.
    if any(value < 0 or value > 100 for value in values):
        return None
    total = sum(values)
    if not 99.0 <= total <= 101.0:
        return None
    return [value / total for value in values]


def _result_label(home: int, away: int) -> int:
    return 0 if home > away else 1 if home == away else 2


def _log_loss(probabilities: list[float], label: int) -> float:
    return -log(max(1e-15, probabilities[label]))


def _brier(probabilities: list[float], label: int) -> float:
    return sum((p - (1.0 if index == label else 0.0)) ** 2 for index, p in enumerate(probabilities))


def _blend(model: list[float], market: list[float], market_weight: float) -> list[float]:
    values = [
        (1.0 - market_weight) * model[index] + market_weight * market[index]
        for index in range(3)
    ]
    total = sum(values)
    return [value / total for value in values]


def _metrics(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    if not rows:
        return {"matches": 0, "brier_score": None, "log_loss": None, "accuracy": None}
    brier = sum(_brier(row[field], row["label"]) for row in rows) / len(rows)
    loss = sum(_log_loss(row[field], row["label"]) for row in rows) / len(rows)
    accuracy = sum(int(max(range(3), key=lambda i: row[field][i]) == row["label"]) for row in rows) / len(rows)
    return {
        "matches": len(rows),
        "brier_score": round(brier, 6),
        "log_loss": round(loss, 6),
        "accuracy": round(accuracy, 6),
    }


def _best_weight(training_rows: list[dict[str, Any]]) -> float:
    """Tune blend weight on prior data only; ties prefer less market dependence."""
    best_weight = 0.0
    best_loss = float("inf")
    for weight in BLEND_WEIGHTS:
        loss = sum(
            _log_loss(_blend(row["model"], row["market"], weight), row["label"])
            for row in training_rows
        ) / len(training_rows)
        if loss < best_loss - 1e-12:
            best_loss, best_weight = loss, weight
    return best_weight


def evaluate_league(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Run an expanding-window, chronological evaluation within one league."""
    ordered = sorted(rows, key=lambda row: (row["kickoff"], row["match_id"]))
    count = len(ordered)
    if count < MIN_OBSERVATIONS:
        return {
            "status": "insufficient_paired_history",
            "sample_count": count,
            "minimum_required": MIN_OBSERVATIONS,
            "production_enabled": False,
        }

    # Keep fixtures sharing a kickoff timestamp in the same validation fold.
    groups: list[list[dict[str, Any]]] = []
    for row in ordered:
        if not groups or groups[-1][0]["kickoff"] != row["kickoff"]:
            groups.append([])
        groups[-1].append(row)
    group_count = len(groups)
    first_test_group = max(1, group_count // 2)
    if group_count - first_test_group < FOLD_COUNT:
        return {
            "status": "insufficient_time_groups",
            "sample_count": count,
            "time_groups": group_count,
            "production_enabled": False,
        }

    fold_reports = []
    evaluated: list[dict[str, Any]] = []
    for fold in range(FOLD_COUNT):
        start_group = first_test_group + ((group_count - first_test_group) * fold // FOLD_COUNT)
        end_group = first_test_group + ((group_count - first_test_group) * (fold + 1) // FOLD_COUNT)
        training = [row for group in groups[:start_group] for row in group]
        testing = [row for group in groups[start_group:end_group] for row in group]
        if len(training) < 20 or not testing:
            continue
        weight = _best_weight(training)
        scored = []
        for row in testing:
            scored.append({
                **row,
                "model_only": row["model"],
                "market_only": row["market"],
                "blended": _blend(row["model"], row["market"], weight),
            })
        evaluated.extend(scored)
        fold_reports.append({
            "fold": fold + 1,
            "train_matches": len(training),
            "test_matches": len(testing),
            "market_weight_selected_on_train_only": weight,
            "model_only": _metrics(scored, "model_only"),
            "market_only": _metrics(scored, "market_only"),
            "blended": _metrics(scored, "blended"),
        })

    if len(fold_reports) != FOLD_COUNT:
        return {
            "status": "insufficient_complete_folds",
            "sample_count": count,
            "completed_folds": len(fold_reports),
            "production_enabled": False,
        }

    model_metrics = _metrics(evaluated, "model_only")
    market_metrics = _metrics(evaluated, "market_only")
    blended_metrics = _metrics(evaluated, "blended")
    # A conservative research gate: blended must beat model-only on both
    # proper scoring rules, in at least 3/4 folds, with at least 40 OOS games.
    improved_folds = sum(
        fold["blended"]["brier_score"] < fold["model_only"]["brier_score"]
        and fold["blended"]["log_loss"] < fold["model_only"]["log_loss"]
        for fold in fold_reports
    )
    eligible = (
        len(evaluated) >= 40
        and improved_folds >= 3
        and blended_metrics["brier_score"] < model_metrics["brier_score"]
        and blended_metrics["log_loss"] < model_metrics["log_loss"]
    )
    return {
        "status": "research_gate_passed" if eligible else "no_proven_fusion_gain",
        "sample_count": count,
        "out_of_sample_matches": len(evaluated),
        "fold_count": len(fold_reports),
        "folds_improved_on_both_metrics": improved_folds,
        "model_only": model_metrics,
        "market_only": market_metrics,
        "blended_walk_forward": blended_metrics,
        "folds": fold_reports,
        "production_enabled": False,
        "production_gate": (
            "Candidate may proceed to independent review; this report never enables production."
            if eligible else
            "Keep market odds audit-only; no reliable out-of-sample gain has been demonstrated."
        ),
    }


def collect_paired_observations(db: Session) -> dict[str, Any]:
    """Join same-fixture, verified result, model run and independent public-source pre-run odds snapshot."""
    matches = list(db.scalars(select(Match).where(
        Match.is_adult_competition.is_(True),
        Match.league_key.in_(ALLOWED_LEAGUES),
    )))
    match_by_id = {match.id: match for match in matches}
    event_to_match = {
        match.provider_match_id: match
        for match in matches
        if match.provider_match_id
    }

    if not match_by_id:
        return {
            "league_reports": {league: evaluate_league([]) for league in sorted(ALLOWED_LEAGUES)},
            "paired_observations_by_league": {league: 0 for league in sorted(ALLOWED_LEAGUES)},
            "total_paired_observations": 0,
            "excluded": {},
            "methodology": {"production_effect": "none; feature remains disabled"},
        }
    match_ids = list(match_by_id)
    history_rows = list(db.scalars(select(HistoricalMatchRecord).where(
        HistoricalMatchRecord.league_key.in_(ALLOWED_LEAGUES),
        HistoricalMatchRecord.validation_status == "accepted",
        HistoricalMatchRecord.evidence_status.in_(["official_confirmed", "user_screenshot_confirmed"]),
        HistoricalMatchRecord.match_status.in_(["closed", "ended", "finished"]),
        HistoricalMatchRecord.home_score.is_not(None),
        HistoricalMatchRecord.away_score.is_not(None),
        HistoricalMatchRecord.provider_match_id.is_not(None),
        HistoricalMatchRecord.kickoff_utc.is_not(None),
    )))
    outcomes: dict[str, HistoricalMatchRecord] = {}
    for record in history_rows:
        key = record.provider_match_id
        previous = outcomes.get(key)
        if previous is None or (record.imported_at or record.observed_at) > (previous.imported_at or previous.observed_at):
            outcomes[key] = record

    runs_by_match: dict[int, list[ModelRun]] = defaultdict(list)
    for run in db.scalars(select(ModelRun).where(
        ModelRun.match_id.in_(match_ids), ModelRun.status == "completed"
    )):
        if run.match_id in match_by_id:
            runs_by_match[run.match_id].append(run)

    canonical_to_match: dict[str, int] = {}
    for match in matches:
        key = canonical_match_key(match.league_key, {
            "home_team": match.home_team, "away_team": match.away_team,
            "kickoff_utc": match.kickoff_utc.isoformat() if match.kickoff_utc else None,
        })
        if key:
            canonical_to_match[key] = match.id
    odds_by_match: dict[int, list[OddsMarketSnapshot]] = defaultdict(list)
    for snapshot in db.scalars(select(OddsMarketSnapshot).where(
        OddsMarketSnapshot.league_key.in_(ALLOWED_LEAGUES),
        OddsMarketSnapshot.market_type == "european_1x2",
        OddsMarketSnapshot.is_pre_kickoff.is_(True),
        OddsMarketSnapshot.quality_status.in_(["accessible", "verified"]),
    )):
        match_id_for_odds = canonical_to_match.get(snapshot.canonical_match_key)
        if match_id_for_odds is not None:
            odds_by_match[match_id_for_odds].append(snapshot)

    observations: dict[str, list[dict[str, Any]]] = defaultdict(list, {league: [] for league in ALLOWED_LEAGUES})
    exclusions = defaultdict(int)
    for match_id, match in match_by_id.items():
        if not match.provider_match_id or match.provider_match_id not in outcomes:
            continue
        result_record = outcomes[match.provider_match_id]
        if result_record.league_key != match.league_key:
            exclusions["league_identity_mismatch"] += 1
            continue
        kickoff = _utc(match.kickoff_utc or result_record.kickoff_utc)
        if kickoff is None:
            exclusions["missing_kickoff"] += 1
            continue
        label = _result_label(int(result_record.home_score), int(result_record.away_score))
        candidates = []
        for run in runs_by_match.get(match_id, []):
            run_at = _utc(run.started_at)
            result = run.result if isinstance(run.result, dict) else {}
            model_prob = _probabilities(result.get("probabilities"), OUTCOMES)
            if run_at is None or run_at >= kickoff or model_prob is None:
                continue
            candidates.append((run, run_at, model_prob))
        if not candidates:
            exclusions["no_valid_pre_kickoff_model_run"] += 1
            continue
        run, run_at, model_prob = max(candidates, key=lambda item: item[1])

        latest_by_bookmaker: dict[str, tuple[datetime, list[float]]] = {}
        for snapshot in odds_by_match.get(match_id, []):
            captured = _utc(snapshot.captured_at)
            if captured is None or captured > run_at or captured >= kickoff:
                continue
            raw_prob = snapshot.no_vig_probabilities if isinstance(snapshot.no_vig_probabilities, dict) else {}
            try:
                values = [float(raw_prob[key]) for key in MARKET_KEYS]
            except (KeyError, TypeError, ValueError):
                continue
            if any(value < 0 or value > 1 for value in values) or not 0.99 <= sum(values) <= 1.01:
                continue
            previous = latest_by_bookmaker.get(snapshot.bookmaker)
            if previous is None or captured > previous[0]:
                latest_by_bookmaker[snapshot.bookmaker] = (captured, values)
        if len(latest_by_bookmaker) < 1:
            exclusions["no_fresh_pre_run_no_vig_market"] += 1
            continue
        bookmaker_values = list(latest_by_bookmaker.values())
        market_prob = [
            sorted(values[index] for _, values in bookmaker_values)[len(bookmaker_values) // 2]
            if len(bookmaker_values) % 2 else
            (sorted(values[index] for _, values in bookmaker_values)[len(bookmaker_values) // 2 - 1] +
             sorted(values[index] for _, values in bookmaker_values)[len(bookmaker_values) // 2]) / 2
            for index in range(3)
        ]
        total_market = sum(market_prob)
        market_prob = [value / total_market for value in market_prob]
        captured = max(value[0] for value in bookmaker_values)
        book_count = len(bookmaker_values)
        observations[match.league_key].append({
            "match_id": match.id,
            "kickoff": kickoff,
            "model_run_id": run.id,
            "model_run_at": run_at,
            "odds_snapshot_at": captured,
            "bookmaker_count": book_count,\n            "single_bookmaker_only": book_count == 1,
            "model": model_prob,
            "market": market_prob,
            "label": label,
        })

    return {
        "league_reports": {
            league: evaluate_league(rows)
            for league, rows in sorted(observations.items())
        },
        "paired_observations_by_league": {league: len(rows) for league, rows in sorted(observations.items())},
        "total_paired_observations": sum(len(rows) for rows in observations.values()),
        "excluded": dict(exclusions),
        "methodology": {
            "scope": "adult professional leagues only; league-isolated evaluation",
            "result_evidence": "accepted official or user-screenshot-confirmed final results",
            "timing_guard": "odds snapshot captured_at <= model_run.started_at < kickoff",
            "market_input": "per-bookmaker de-vig median; single-bookmaker rows are retained but explicitly flagged and remain research-only",
            "tuning": "market blend weight selected only on earlier training folds; 0.00-1.00 in 0.05 increments",
            "metrics": ["multiclass Brier score", "log loss", "accuracy"],
            "minimum_sample": MIN_OBSERVATIONS,
            "production_effect": "none; feature remains disabled",
        },
    }


@router.get("/v1/research/odds-fusion/report")
def odds_fusion_research_report(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Read-only report; does not mutate artifacts or production prediction behavior."""
    return collect_paired_observations(db)
