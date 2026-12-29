"""Leakage-safe expanded pre-match feature challenger for 1X2.

The challenger uses only verified prior full-time results. It is evaluated
head-to-head against the current champion on identical chronological folds.
It is never promoted unless it beats the champion on both Brier and log loss,
beats the prevalence baseline, and wins at least three of four fold Brier tests.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
import math
import numpy as np

FEATURE_ORDER = [
    "intercept",
    "elo_difference",
    "recent_points_difference",
    "recent_goal_difference",
    "recent_goals_for_difference",
    "recent_goals_against_advantage",
    "home_vs_away_points_difference",
    "home_vs_away_goal_difference",
    "rest_days_difference",
    "absolute_elo_gap",
    "absolute_recent_points_gap",
    "absolute_recent_goal_difference_gap",
    "home_recent_draw_rate",
    "away_recent_draw_rate",
    "combined_recent_goals_for",
    "combined_recent_goals_against",
    "home_recent_draw_rate_last10",
    "away_recent_draw_rate_last10",
    "home_venue_draw_rate",
    "away_venue_draw_rate",
    "head_to_head_draw_rate_last5",
    "head_to_head_goals_total_last5",
    "absolute_venue_points_gap",
    "combined_venue_goals_for",
    "combined_venue_goals_against",
    "home_recent_goal_difference_volatility",
    "away_recent_goal_difference_volatility",
    "absolute_goal_difference_volatility_gap",
    "combined_recent_total_goals_volatility",
    "absolute_recent_goals_for_gap",
    "absolute_recent_goals_against_gap",
    "absolute_recent_total_goals_gap",
    "points_gap_x_combined_draw_rate",
    "goal_difference_gap_x_head_to_head_draw_rate",
    "recent_draw_rate_gap",
    "home_recent_xg_for",
    "away_recent_xg_for",
    "home_recent_xg_against",
    "away_recent_xg_against",
    "home_recent_shots_for",
    "away_recent_shots_for",
    "home_recent_shots_against",
    "away_recent_shots_against",
    "home_recent_sot_for",
    "away_recent_sot_for",
    "home_recent_corners_for",
    "away_recent_corners_for",
    "home_recent_possession",
    "away_recent_possession",
    "home_recent_market_win_probability",
    "away_recent_market_win_probability",
    "combined_recent_market_draw_probability",
    "home_recent_player_xg",
    "away_recent_player_xg",
    "home_recent_player_goal_contributions",
    "away_recent_player_goal_contributions",
    "home_recent_player_key_passes",
    "away_recent_player_key_passes",
    "home_recent_player_defensive_actions",
    "away_recent_player_defensive_actions",
    "home_recent_player_rating",
    "away_recent_player_rating",
    "home_recent_xg_data_coverage",
    "away_recent_xg_data_coverage",
    "home_recent_odds_data_coverage",
    "away_recent_odds_data_coverage",
    "home_recent_player_data_coverage",
    "away_recent_player_data_coverage",
    "home_recent_confirmed_lineup_coverage",
    "away_recent_confirmed_lineup_coverage",
    "home_recent_starter_count",
    "away_recent_starter_count",
    "home_recent_absent_player_count",
    "away_recent_absent_player_count",
]

DRAW_TARGET_RECALL = 0.75
DRAW_TARGET_F1 = 0.85




DRAW_POSITIVE_CLASS_WEIGHT = 2.5


def _fit_nonlinear(
    rows: list[tuple[list[float], int]],
    hidden_units: int = 12,
    epochs: int = 32,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Fit a compact one-hidden-layer tanh network; all preprocessing is fold-local."""
    if not rows:
        return {}
    features = np.asarray([item[0] for item in rows], dtype=np.float64)
    labels = np.asarray([item[1] for item in rows], dtype=np.int64)
    mean = np.mean(features, axis=0)
    scale = np.std(features, axis=0)
    scale[scale < 1e-6] = 1.0
    x = np.clip((features - mean) / scale, -6.0, 6.0)
    rng = np.random.default_rng(20261229)
    input_count = x.shape[1]
    w1 = rng.normal(0.0, math.sqrt(2.0 / input_count), (input_count, hidden_units))
    b1 = np.zeros(hidden_units, dtype=np.float64)
    w2 = rng.normal(0.0, math.sqrt(2.0 / hidden_units), (hidden_units, 3))
    b2 = np.zeros(3, dtype=np.float64)
    targets = np.eye(3, dtype=np.float64)[labels]
    for epoch in range(epochs):
        order = rng.permutation(len(labels))
        rate = 0.025 / (1.0 + epoch / 45.0)
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            xb, yb = x[indices], targets[indices]
            hidden = np.tanh(xb @ w1 + b1)
            logits = hidden @ w2 + b2
            logits -= np.max(logits, axis=1, keepdims=True)
            probs = np.exp(np.clip(logits, -40.0, 40.0))
            probs /= np.sum(probs, axis=1, keepdims=True)
            error = (probs - yb) / max(1, len(indices))
            grad_w2 = hidden.T @ error + 0.001 * w2
            grad_b2 = np.sum(error, axis=0)
            hidden_error = (error @ w2.T) * (1.0 - hidden * hidden)
            grad_w1 = xb.T @ hidden_error + 0.001 * w1
            grad_b1 = np.sum(hidden_error, axis=0)
            w2 -= rate * grad_w2
            b2 -= rate * grad_b2
            w1 -= rate * grad_w1
            b1 -= rate * grad_b1
    return {
        "kind": "tanh_mlp_1x12_softmax",
        "mean": mean.tolist(), "scale": scale.tolist(),
        "w1": w1.tolist(), "b1": b1.tolist(),
        "w2": w2.tolist(), "b2": b2.tolist(),
    }


def _nonlinear_probabilities(model: dict[str, Any], features: list[float]) -> list[float]:
    if not model or model.get("kind") != "tanh_mlp_1x12_softmax":
        raise ValueError("Invalid nonlinear challenger artifact.")
    x = np.asarray(features, dtype=np.float64)
    mean = np.asarray(model["mean"], dtype=np.float64)
    scale = np.asarray(model["scale"], dtype=np.float64)
    w1 = np.asarray(model["w1"], dtype=np.float64)
    b1 = np.asarray(model["b1"], dtype=np.float64)
    w2 = np.asarray(model["w2"], dtype=np.float64)
    b2 = np.asarray(model["b2"], dtype=np.float64)
    normalized = np.clip((x - mean) / scale, -6.0, 6.0)
    hidden = np.tanh(normalized @ w1 + b1)
    logits = hidden @ w2 + b2
    logits -= np.max(logits)
    values = np.exp(np.clip(logits, -40.0, 40.0))
    values /= np.sum(values)
    return values.tolist()


def _fit_weighted_draw_head(
    rows: list[tuple[list[float], int]],
    positive_class_weight: float = DRAW_POSITIVE_CLASS_WEIGHT,
    epochs: int = 350,
) -> list[list[float]]:
    """Fit a binary draw head with weighted cross-entropy, using train rows only."""
    if not rows:
        return []
    features = np.asarray([item[0] for item in rows], dtype=np.float64)
    labels = np.asarray([1 if item[1] == 1 else 0 for item in rows], dtype=np.int64)
    weights = np.zeros((2, features.shape[1]), dtype=np.float64)
    sample_weights = np.where(labels == 1, float(positive_class_weight), 1.0)
    sample_scale = 1.0 / float(np.sum(sample_weights))
    sample_indices = np.arange(len(labels))
    for epoch in range(epochs):
        logits = features @ weights.T
        logits -= np.max(logits, axis=1, keepdims=True)
        np.clip(logits, -60.0, 60.0, out=logits)
        probabilities = np.exp(logits)
        probabilities /= np.sum(probabilities, axis=1, keepdims=True)
        probabilities[sample_indices, labels] -= 1.0
        probabilities *= sample_weights[:, None]
        gradients = (probabilities.T @ features) * sample_scale
        gradients[:, 1:] += 0.002 * weights[:, 1:]
        rate = 0.06 / (1.0 + epoch / 250.0)
        weights -= rate * gradients
    return weights.tolist()


def _weighted_draw_probability(
    weights: list[list[float]],
    features: list[float],
    positive_class_weight: float = DRAW_POSITIVE_CLASS_WEIGHT,
) -> float:
    """Undo the class-prior shift introduced by weighted binary cross-entropy."""
    logits = [sum(float(w) * float(x) for w, x in zip(row, features)) for row in weights]
    if len(logits) != 2:
        raise ValueError("Expected a two-class draw head.")
    logits[1] -= math.log(max(1e-9, float(positive_class_weight)))
    peak = max(logits)
    values = [math.exp(max(-40.0, min(40.0, value - peak))) for value in logits]
    return values[1] / sum(values)



def _fit_platt_calibration(
    probabilities: list[float],
    labels: list[int],
) -> tuple[float, float]:
    """Fit monotonic Platt scaling on chronological calibration probabilities."""
    if len(probabilities) != len(labels) or len(set(labels)) < 2 or not probabilities:
        return 1.0, 0.0
    logits = [
        math.log(max(1e-6, min(1.0 - 1e-6, float(value))) /
                 (1.0 - max(1e-6, min(1.0 - 1e-6, float(value)))))
        for value in probabilities
    ]
    a, b = 1.0, 0.0
    for _ in range(100):
        predictions = []
        for value in logits:
            z = max(-30.0, min(30.0, a * value + b))
            predictions.append(1.0 / (1.0 + math.exp(-z)))
        gradient_a = sum((p - y) * x for p, y, x in zip(predictions, labels, logits)) + 1e-3 * (a - 1.0)
        gradient_b = sum(p - y for p, y in zip(predictions, labels)) + 1e-3 * b
        h_aa = sum(p * (1.0 - p) * x * x for p, x in zip(predictions, logits)) + 1e-3
        h_ab = sum(p * (1.0 - p) * x for p, x in zip(predictions, logits))
        h_bb = sum(p * (1.0 - p) for p in predictions) + 1e-3
        determinant = h_aa * h_bb - h_ab * h_ab
        if determinant <= 1e-12:
            break
        delta_a = (h_bb * gradient_a - h_ab * gradient_b) / determinant
        delta_b = (-h_ab * gradient_a + h_aa * gradient_b) / determinant
        a = max(0.01, min(10.0, a - delta_a))
        b = max(-10.0, min(10.0, b - delta_b))
        if abs(delta_a) + abs(delta_b) < 1e-7:
            break
    return float(a), float(b)


def _apply_platt_to_distribution(
    probabilities: list[float],
    platt_a: float,
    platt_b: float,
) -> list[float]:
    """Calibrate draw probability and proportionally preserve home/away mass."""
    if len(probabilities) != 3:
        raise ValueError("Expected home/draw/away probabilities.")
    raw_draw = max(1e-6, min(1.0 - 1e-6, float(probabilities[1])))
    logit = math.log(raw_draw / (1.0 - raw_draw))
    z = max(-30.0, min(30.0, float(platt_a) * logit + float(platt_b)))
    calibrated_draw = 1.0 / (1.0 + math.exp(-z))
    non_draw_mass = float(probabilities[0]) + float(probabilities[2])
    if non_draw_mass <= 1e-12:
        return [(1.0 - calibrated_draw) / 2.0, calibrated_draw, (1.0 - calibrated_draw) / 2.0]
    remaining = 1.0 - calibrated_draw
    return [
        remaining * float(probabilities[0]) / non_draw_mass,
        calibrated_draw,
        remaining * float(probabilities[2]) / non_draw_mass,
    ]


def _validated_challenger_probabilities(
    base_probabilities: list[float],
    draw_probability: float,
    threshold_selection: dict[str, Any],
) -> list[float]:
    """Use the draw head only when its threshold and calibration passed inner validation.

    A failed threshold search must not apply an unvalidated Platt transform:
    that transform can collapse the draw marginal and silently erase draw picks.
    The safe fallback is the original three-class challenger distribution.
    """
    if threshold_selection.get("status") != "selected" or threshold_selection.get("threshold") is None:
        return [float(value) for value in base_probabilities]
    combined = combine_draw_probability(base_probabilities, draw_probability)
    return _apply_platt_to_distribution(
        combined,
        float(threshold_selection.get("platt_a", 1.0)),
        float(threshold_selection.get("platt_b", 0.0)),
    )


def _utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _avg(rows: list[dict[str, Any]], field: str) -> float:
    return sum(float(row.get(field, 0.0)) for row in rows) / len(rows) if rows else 0.0


def _variance(values: list[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return sum((value - mean) ** 2 for value in values) / len(values)


def _team_features(
    home_id: str,
    away_id: str,
    ratings: dict[str, float],
    histories: dict[str, list[dict[str, Any]]],
    kickoff: datetime | None,
    pair_histories: dict[str, list[dict[str, Any]]] | None = None,
    current_context: dict[str, dict[str, float]] | None = None,
) -> list[float]:
    home = histories.get(home_id, [])
    away = histories.get(away_id, [])
    home_recent, away_recent = home[-5:], away[-5:]
    home_recent10, away_recent10 = home[-10:], away[-10:]
    pair_key = f"{min(home_id, away_id)}|{max(home_id, away_id)}"
    head_to_head = (pair_histories or {}).get(pair_key, [])[-5:]
    home_at_home = [row for row in home if row["venue"] == "home"][-5:]
    away_away = [row for row in away if row["venue"] == "away"][-5:]

    home_rating = ratings.get(home_id, 1500.0)
    away_rating = ratings.get(away_id, 1500.0)
    home_points, away_points = _avg(home_recent, "points"), _avg(away_recent, "points")
    home_gd, away_gd = _avg(home_recent, "goal_difference"), _avg(away_recent, "goal_difference")
    home_gf, away_gf = _avg(home_recent, "goals_for"), _avg(away_recent, "goals_for")
    home_ga, away_ga = _avg(home_recent, "goals_against"), _avg(away_recent, "goals_against")
    home_draw_rate = _avg(home_recent, "is_draw")
    away_draw_rate = _avg(away_recent, "is_draw")
    home_draw_rate10 = _avg(home_recent10, "is_draw")
    away_draw_rate10 = _avg(away_recent10, "is_draw")
    home_venue_draw_rate = _avg(home_at_home, "is_draw")
    away_venue_draw_rate = _avg(away_away, "is_draw")
    h2h_draw_rate = _avg(head_to_head, "is_draw")
    h2h_goals_total = _avg(head_to_head, "total_goals")

    home_goal_diff_volatility = _variance([float(row.get("goal_difference", 0.0)) for row in home_recent])
    away_goal_diff_volatility = _variance([float(row.get("goal_difference", 0.0)) for row in away_recent])
    home_recent_total_goals = [float(row.get("goals_for", 0.0)) + float(row.get("goals_against", 0.0)) for row in home_recent]
    away_recent_total_goals = [float(row.get("goals_for", 0.0)) + float(row.get("goals_against", 0.0)) for row in away_recent]
    combined_total_goals_volatility = _variance(home_recent_total_goals + away_recent_total_goals)
    combined_draw_rate = (home_draw_rate + away_draw_rate) / 2.0

    home_venue_points = _avg(home_at_home, "points")
    away_venue_points = _avg(away_away, "points")
    home_venue_gd = _avg(home_at_home, "goal_difference")
    away_venue_gd = _avg(away_away, "goal_difference")
    home_venue_gf = _avg(home_at_home, "goals_for")
    away_venue_gf = _avg(away_away, "goals_for")
    home_venue_ga = _avg(home_at_home, "goals_against")
    away_venue_ga = _avg(away_away, "goals_against")

    def recent_metric(rows, field, side=None):
        current = (current_context or {}).get(side or "", {})
        if field in current:
            return float(current[field])
        return _avg(rows[-5:], field)

    rest_difference = 0.0
    target = _utc(kickoff)
    if target is not None:
        home_last = _utc(datetime.fromisoformat(home[-1]["kickoff"])) if home and home[-1].get("kickoff") else None
        away_last = _utc(datetime.fromisoformat(away[-1]["kickoff"])) if away and away[-1].get("kickoff") else None
        home_rest = max(0.0, (target - home_last).total_seconds() / 86400.0) if home_last else 7.0
        away_rest = max(0.0, (target - away_last).total_seconds() / 86400.0) if away_last else 7.0
        rest_difference = max(-14.0, min(14.0, home_rest - away_rest)) / 7.0

    return [
        1.0,
        (home_rating - away_rating) / 400.0,
        (home_points - away_points) / 3.0,
        (home_gd - away_gd) / 3.0,
        (home_gf - away_gf) / 3.0,
        (away_ga - home_ga) / 3.0,
        (home_venue_points - away_venue_points) / 3.0,
        (home_venue_gd - away_venue_gd) / 3.0,
        rest_difference,
        abs(home_rating - away_rating) / 400.0,
        abs(home_points - away_points) / 3.0,
        abs(home_gd - away_gd) / 3.0,
        home_draw_rate,
        away_draw_rate,
        (home_gf + away_gf) / 4.0,
        (home_ga + away_ga) / 4.0,
        home_draw_rate10,
        away_draw_rate10,
        home_venue_draw_rate,
        away_venue_draw_rate,
        h2h_draw_rate,
        h2h_goals_total / 3.0,
        abs(home_venue_points - away_venue_points) / 3.0,
        (home_venue_gf + away_venue_gf) / 4.0,
        (home_venue_ga + away_venue_ga) / 4.0,
        home_goal_diff_volatility / 4.0,
        away_goal_diff_volatility / 4.0,
        abs(home_goal_diff_volatility - away_goal_diff_volatility) / 4.0,
        combined_total_goals_volatility / 4.0,
        abs(home_gf - away_gf) / 3.0,
        abs(home_ga - away_ga) / 3.0,
        abs(_avg(home_recent, "goals_for") + _avg(home_recent, "goals_against") - _avg(away_recent, "goals_for") - _avg(away_recent, "goals_against")) / 4.0,
        abs(home_points - away_points) / 3.0 * combined_draw_rate,
        abs(home_gd - away_gd) / 3.0 * h2h_draw_rate,
        abs(home_draw_rate - away_draw_rate),
        recent_metric(home_recent, "xg_for", "home") / 2.0,
        recent_metric(away_recent, "xg_for", "away") / 2.0,
        recent_metric(home_recent, "xg_against", "home") / 2.0,
        recent_metric(away_recent, "xg_against", "away") / 2.0,
        recent_metric(home_recent, "shots_for", "home") / 20.0,
        recent_metric(away_recent, "shots_for", "away") / 20.0,
        recent_metric(home_recent, "shots_against", "home") / 20.0,
        recent_metric(away_recent, "shots_against", "away") / 20.0,
        recent_metric(home_recent, "sot_for", "home") / 10.0,
        recent_metric(away_recent, "sot_for", "away") / 10.0,
        recent_metric(home_recent, "corners_for", "home") / 12.0,
        recent_metric(away_recent, "corners_for", "away") / 12.0,
        recent_metric(home_recent, "possession_for", "home") / 100.0,
        recent_metric(away_recent, "possession_for", "away") / 100.0,
        recent_metric(home_recent, "market_team_win_probability"),
        recent_metric(away_recent, "market_team_win_probability"),
        (recent_metric(home_recent, "market_draw_probability")
         + recent_metric(away_recent, "market_draw_probability")) / 2.0,
        recent_metric(home_recent, "player_xg", "home") / 4.0,
        recent_metric(away_recent, "player_xg", "away") / 4.0,
        recent_metric(home_recent, "player_goal_contributions", "home") / 3.0,
        recent_metric(away_recent, "player_goal_contributions", "away") / 3.0,
        recent_metric(home_recent, "player_key_passes", "home") / 10.0,
        recent_metric(away_recent, "player_key_passes", "away") / 10.0,
        recent_metric(home_recent, "player_defensive_actions", "home") / 30.0,
        recent_metric(away_recent, "player_defensive_actions", "away") / 30.0,
        recent_metric(home_recent, "player_rating", "home") / 10.0,
        recent_metric(away_recent, "player_rating", "away") / 10.0,
        recent_metric(home_recent, "xg_data_available", "home"),
        recent_metric(away_recent, "xg_data_available", "away"),
        recent_metric(home_recent, "odds_data_available"),
        recent_metric(away_recent, "odds_data_available"),
        recent_metric(home_recent, "player_data_available", "home"),
        recent_metric(away_recent, "player_data_available", "away"),
        recent_metric(home_recent, "lineup_confirmed"),
        recent_metric(away_recent, "lineup_confirmed"),
        recent_metric(home_recent, "starter_count") / 11.0,
        recent_metric(away_recent, "starter_count") / 11.0,
        recent_metric(home_recent, "absent_player_count") / 8.0,
        recent_metric(away_recent, "absent_player_count") / 8.0,
    ]


def _pre_match_feature_context(raw_record: dict[str, Any], kickoff: datetime | None) -> dict[str, dict[str, float]]:
    """Extract only pre-kickoff, date-validated technical and player form snapshots."""
    if not isinstance(raw_record, dict) or kickoff is None:
        return {}
    target_day = _utc(kickoff).date()
    context: dict[str, dict[str, float]] = {}

    def validated_snapshot(field: str) -> dict[str, Any]:
        value = raw_record.get(field)
        if not isinstance(value, dict):
            return {}
        try:
            max_day = datetime.fromisoformat(str(value.get("_derived_max_input_match_date"))).date()
            as_of_day = datetime.fromisoformat(str(value.get("_derived_as_of_match_date"))).date()
        except (TypeError, ValueError):
            return {}
        if max_day >= target_day or as_of_day > target_day:
            return {}
        return value

    trends = validated_snapshot("pre_match_team_technical_trends")
    if trends:
        for side, team_id in (("home", None), ("away", None)):
            values: dict[str, float] = {}
            mapping = {
                "xg_for": "xg", "shots_for": "shots",
                "sot_for": "shots_on_target", "corners_for": "corners",
                "possession_for": "rolling_possession",
            }
            for feature, source in mapping.items():
                pair = trends.get(source)
                if isinstance(pair, dict):
                    value = pair.get(side)
                    if value is not None:
                        try:
                            parsed = float(value)
                            if math.isfinite(parsed):
                                values[feature] = parsed
                        except (TypeError, ValueError):
                            pass
            context[side] = values
        if "xg_for" in context.get("home", {}):
            context["home"]["xg_data_available"] = 1.0
        if "xg_for" in context.get("away", {}):
            context["away"]["xg_data_available"] = 1.0
        if "shots_for" in context.get("away", {}):
            context.setdefault("home", {})["shots_against"] = context["away"]["shots_for"]
        if "shots_for" in context.get("home", {}):
            context.setdefault("away", {})["shots_against"] = context["home"]["shots_for"]
        if "xg_for" in context.get("away", {}):
            context.setdefault("home", {})["xg_against"] = context["away"]["xg_for"]
        if "xg_for" in context.get("home", {}):
            context.setdefault("away", {})["xg_against"] = context["home"]["xg_for"]

    players = validated_snapshot("pre_match_player_form")
    appearances = players.get("player_last10_appearances") if players else None
    if isinstance(appearances, dict):
        for side in ("home", "away"):
            player_rows = appearances.get(side)
            per_player: list[dict[str, float]] = []
            if isinstance(player_rows, list):
                for player_history in player_rows:
                    if not isinstance(player_history, list):
                        continue
                    valid_rows = [item for item in player_history if isinstance(item, dict)]
                    if not valid_rows:
                        continue
                    metrics: dict[str, float] = {}
                    fields = {
                        "xg": ("xg",), "goals_assists": ("goals", "assists"),
                        "key_passes": ("key_passes",), "defensive_actions": ("tackles", "interceptions", "clearances", "blocks"),
                        "rating": ("rating",), "shots": ("shots",),
                        "minutes": ("minutes",), "starts": ("starter",),
                        "cards": ("yellow", "red"), "saves": ("saves",),
                    }
                    for metric, source_fields in fields.items():
                        field_means = []
                        for source in source_fields:
                            values = []
                            for item in valid_rows:
                                value = item.get(source)
                                if isinstance(value, bool):
                                    value = int(value)
                                try:
                                    number = float(value)
                                except (TypeError, ValueError):
                                    continue
                                if math.isfinite(number):
                                    values.append(number)
                            if values:
                                field_means.append(sum(values) / len(values))
                        if field_means:
                            # Count additive production/defensive actions by summing
                            # each field's per-appearance mean; ratings remain a mean.
                            metrics[metric] = (
                                sum(field_means) if metric in {"goals_assists", "defensive_actions", "cards"}
                                else field_means[0] if metric != "rating"
                                else sum(field_means) / len(field_means)
                            )
                    if metrics:
                        per_player.append(metrics)
            target = context.setdefault(side, {})
            if per_player:
                target["player_xg"] = sum(row.get("xg", 0.0) for row in per_player)
                target["player_goal_contributions"] = sum(row.get("goals_assists", 0.0) for row in per_player)
                target["player_key_passes"] = sum(row.get("key_passes", 0.0) for row in per_player)
                target["player_defensive_actions"] = sum(row.get("defensive_actions", 0.0) for row in per_player)
                ratings = [row["rating"] for row in per_player if "rating" in row]
                target["player_rating"] = sum(ratings) / len(ratings) if ratings else 0.0
                target["player_data_available"] = 1.0
    return context


def build_challenger_rows(records: list[Any]) -> tuple[list[tuple[list[float], int]], dict[str, Any], list[Any]]:
    """Build strictly pre-kickoff feature rows; simultaneous fixtures share state."""
    ratings: dict[str, float] = {}
    histories: dict[str, list[dict[str, Any]]] = {}
    pair_histories: dict[str, list[dict[str, Any]]] = {}
    rows: list[tuple[list[float], int]] = []
    group_keys: list[Any] = []

    valid = [
        row for row in records
        if row.home_team_id and row.away_team_id
        and row.home_score is not None and row.away_score is not None
    ]

    groups: list[list[Any]] = []
    last_key: Any = None
    for record in valid:
        key = _utc(record.kickoff_utc) if record.kickoff_utc is not None else ("missing", record.id)
        if not groups or key != last_key:
            groups.append([])
            last_key = key
        groups[-1].append(record)

    for group in groups:
        pending: list[tuple[Any, int, int, int, int]] = []
        kickoff = _utc(group[0].kickoff_utc)
        for record in group:
            home_id, away_id = str(record.home_team_id), str(record.away_team_id)
            home_score, away_score = int(record.home_score), int(record.away_score)
            label = 0 if home_score > away_score else 1 if home_score == away_score else 2
            raw_record = getattr(record, "raw_record", {}) or {}
            current_context = _pre_match_feature_context(raw_record, kickoff)
            rows.append((_team_features(
                home_id, away_id, ratings, histories, kickoff, pair_histories,
                current_context=current_context,
            ), label))
            group_keys.append(kickoff)
            pending.append((record, label, home_score, away_score, 0))

        # Do not update team histories until every fixture at this kickoff has
        # had its feature vector frozen.
        for record, label, home_score, away_score, _ in pending:
            home_id, away_id = str(record.home_team_id), str(record.away_team_id)
            home_rating = ratings.get(home_id, 1500.0)
            away_rating = ratings.get(away_id, 1500.0)
            expected_home = 1.0 / (1.0 + 10.0 ** (-(home_rating + 55.0 - away_rating) / 400.0))
            actual_home = 1.0 if label == 0 else 0.5 if label == 1 else 0.0
            delta = 20.0 * (actual_home - expected_home)
            ratings[home_id] = home_rating + delta
            ratings[away_id] = away_rating - delta
            home_points = 3 if label == 0 else 1 if label == 1 else 0
            away_points = 3 if label == 2 else 1 if label == 1 else 0
            kickoff_value = _utc(record.kickoff_utc)
            kickoff_text = kickoff_value.isoformat() if kickoff_value else None
            raw_record = getattr(record, "raw_record", {}) or {}
            stats = raw_record.get("postmatch_team_stats") if isinstance(raw_record, dict) else {}
            stats = stats if isinstance(stats, dict) else {}

            def pair_metric(name):
                values = stats.get(name)
                if isinstance(values, dict):
                    return values.get("home"), values.get("away")
                home_values = stats.get("home") or stats.get("home_team") or {}
                away_values = stats.get("away") or stats.get("away_team") or {}
                if isinstance(home_values, dict) and isinstance(away_values, dict):
                    return home_values.get(name), away_values.get(name)
                return None, None

            def number(value):
                try:
                    parsed = float(value)
                    return parsed if math.isfinite(parsed) else 0.0
                except (TypeError, ValueError):
                    return 0.0

            xg_home, xg_away = pair_metric("xg")
            shots_home, shots_away = pair_metric("shots")
            player_stats = raw_record.get("postmatch_player_stats", []) if isinstance(raw_record, dict) else []
            player_totals = {"home": {}, "away": {}}
            player_counts = {"home": 0, "away": 0}
            lineup = raw_record.get("pre_match_lineup", {}) if isinstance(raw_record, dict) else {}
            lineup = lineup if isinstance(lineup, dict) else {}
            def side_count(field, side):
                values = lineup.get(field)
                if isinstance(values, dict):
                    selected = values.get(side, values.get("h" if side == "home" else "a", []))
                    return len(selected) if isinstance(selected, list) else (1 if selected else 0)
                if isinstance(values, list):
                    selected = [
                        item for item in values
                        if isinstance(item, dict)
                        and str(item.get("side") or item.get("team_side") or "").lower()
                        in ({side, "h", "1"} if side == "home" else {side, "a", "2"})
                    ]
                    return len(selected)
                return 0
            confirmed_lineup = 1.0 if lineup.get("lineup_confirmed") is True else 0.0
            for player in player_stats if isinstance(player_stats, list) else []:
                if not isinstance(player, dict):
                    continue
                side = str(player.get("side") or "").strip().lower()
                side = {"h": "home", "home": "home", "1": "home",
                        "a": "away", "away": "away", "2": "away"}.get(side)
                if side not in player_totals:
                    continue
                bucket = player_totals[side]
                player_counts[side] += 1
                for field in ("xg", "goals", "assists", "key_passes", "tackles", "interceptions", "clearances", "blocks", "rating"):
                    try:
                        value = float(player.get(field))
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(value):
                        bucket[field] = bucket.get(field, 0.0) + value
            def player_value(side, fields):
                return sum(player_totals[side].get(field, 0.0) for field in fields)
            sot_home, sot_away = pair_metric("shots_on_target")
            corners_home, corners_away = pair_metric("corners")
            possession_home, possession_away = pair_metric("possession")
            odds_home = odds_draw = odds_away = None
            for quote in raw_record.get("pre_match_odds_quotes", []) if isinstance(raw_record, dict) else []:
                if not isinstance(quote, dict):
                    continue
                odds = quote.get("decimal_odds") or {}
                if not all(odds.get(side) for side in ("home", "draw", "away")):
                    continue
                try:
                    inv = [1.0 / float(odds[side]) for side in ("home", "draw", "away")]
                    total = sum(inv)
                    if total > 0:
                        odds_home, odds_draw, odds_away = [value / total for value in inv]
                        break
                except (TypeError, ValueError, ZeroDivisionError):
                    continue

            histories.setdefault(home_id, []).append({
                "kickoff": kickoff_text, "venue": "home", "points": home_points,
                "goals_for": home_score, "goals_against": away_score,
                "goal_difference": home_score - away_score,
                "total_goals": float(home_score + away_score),
                "is_draw": 1.0 if label == 1 else 0.0,
                "xg_for": number(xg_home), "xg_against": number(xg_away),
                "shots_for": number(shots_home), "shots_against": number(shots_away),
                "sot_for": number(sot_home), "corners_for": number(corners_home),
                "possession_for": number(possession_home),
                "market_team_win_probability": number(odds_home),
                "market_draw_probability": number(odds_draw),
                "player_xg": player_value("home", ("xg",)),
                "player_goal_contributions": player_value("home", ("goals", "assists")),
                "player_key_passes": player_value("home", ("key_passes",)),
                "player_defensive_actions": player_value("home", ("tackles", "interceptions", "clearances", "blocks")),
                "player_rating": player_value("home", ("rating",)),
                "xg_data_available": 1.0 if xg_home is not None else 0.0,
                "odds_data_available": 1.0 if odds_home is not None else 0.0,
                "player_data_available": 1.0 if player_counts["home"] > 0 else 0.0,
                "lineup_confirmed": confirmed_lineup,
                "starter_count": side_count("starting_xi", "home"),
                "absent_player_count": side_count("absent_players", "home") + side_count("injury_suspension_list", "home"),
            })
            histories.setdefault(away_id, []).append({
                "kickoff": kickoff_text, "venue": "away", "points": away_points,
                "goals_for": away_score, "goals_against": home_score,
                "goal_difference": away_score - home_score,
                "total_goals": float(home_score + away_score),
                "is_draw": 1.0 if label == 1 else 0.0,
                "xg_for": number(xg_away), "xg_against": number(xg_home),
                "shots_for": number(shots_away), "shots_against": number(shots_home),
                "sot_for": number(sot_away), "corners_for": number(corners_away),
                "possession_for": number(possession_away),
                "market_team_win_probability": number(odds_away),
                "market_draw_probability": number(odds_draw),
                "player_xg": player_value("away", ("xg",)),
                "player_goal_contributions": player_value("away", ("goals", "assists")),
                "player_key_passes": player_value("away", ("key_passes",)),
                "player_defensive_actions": player_value("away", ("tackles", "interceptions", "clearances", "blocks")),
                "player_rating": player_value("away", ("rating",)),
                "xg_data_available": 1.0 if xg_away is not None else 0.0,
                "odds_data_available": 1.0 if odds_away is not None else 0.0,
                "player_data_available": 1.0 if player_counts["away"] > 0 else 0.0,
                "lineup_confirmed": confirmed_lineup,
                "starter_count": side_count("starting_xi", "away"),
                "absent_player_count": side_count("absent_players", "away") + side_count("injury_suspension_list", "away"),
            })
            pair_key = f"{min(home_id, away_id)}|{max(home_id, away_id)}"
            pair_histories.setdefault(pair_key, []).append({
                "is_draw": 1.0 if label == 1 else 0.0,
                "total_goals": float(home_score + away_score),
            })

    state = {
        "team_ratings": ratings,
        "team_histories": {team: history[-30:] for team, history in histories.items()},
        "pair_histories": {pair: history[-5:] for pair, history in pair_histories.items()},
        "feature_order": FEATURE_ORDER,
    }
    return rows, state, group_keys


def challenger_features_for_prediction(
    state: dict[str, Any],
    home_team_id: str,
    away_team_id: str,
    kickoff: datetime | None,
) -> list[float]:
    ratings = state.get("team_ratings", {})
    histories = state.get("team_histories", {})
    pair_histories = state.get("pair_histories", {})
    return _team_features(home_team_id, away_team_id, ratings, histories, kickoff, pair_histories)



def combine_draw_probability(class_probabilities: list[float], draw_probability: float) -> list[float]:
    """Replace the multiclass draw marginal with a separately trained binary draw head."""
    if len(class_probabilities) != 3:
        raise ValueError("Expected home/draw/away probabilities.")
    draw_probability = max(0.0, min(1.0, float(draw_probability)))
    non_draw = max(1e-12, float(class_probabilities[0]) + float(class_probabilities[2]))
    remaining = 1.0 - draw_probability
    return [
        remaining * float(class_probabilities[0]) / non_draw,
        draw_probability,
        remaining * float(class_probabilities[2]) / non_draw,
    ]



def _select_nested_draw_threshold(
    train_rows: list[tuple[list[float], int]],
    train_group_keys: list[Any],
) -> dict[str, Any]:
    """Choose a draw decision threshold using only an inner chronological calibration split."""
    from app.services.league_model import _fit, _fit_multiclass, _group_boundaries, _softmax

    if len(train_rows) != len(train_group_keys) or len(train_rows) < 80:
        return {"status": "insufficient_inner_calibration", "threshold": None}
    boundaries = _group_boundaries(train_group_keys)
    group_count = len(boundaries) - 1
    if group_count < 5:
        return {"status": "insufficient_inner_time_groups", "threshold": None}
    split_group = max(1, int(group_count * 0.80))
    if split_group >= group_count:
        return {"status": "insufficient_inner_calibration", "threshold": None}
    split = boundaries[split_group]
    fit_rows, calibration_rows = train_rows[:split], train_rows[split:]
    if len(fit_rows) < 40 or len(calibration_rows) < 20:
        return {"status": "insufficient_inner_calibration", "threshold": None}

    multiclass_model = _fit_nonlinear(fit_rows)
    draw_weights = _fit_weighted_draw_head(fit_rows)
    raw_calibration = []
    actual_draws = 0
    for features, label in calibration_rows:
        base_probabilities = _nonlinear_probabilities(multiclass_model, features)
        draw_probability = _weighted_draw_probability(draw_weights, features)
        probabilities = combine_draw_probability(base_probabilities, draw_probability)
        actual_draws += int(label == 1)
        raw_calibration.append((probabilities, label))

    if not actual_draws:
        return {"status": "no_inner_draw_examples", "threshold": None}
    platt_a, platt_b = _fit_platt_calibration(
        [probabilities[1] for probabilities, _ in raw_calibration],
        [int(label == 1) for _, label in raw_calibration],
    )
    calibration = [
        (_apply_platt_to_distribution(probabilities, platt_a, platt_b), label)
        for probabilities, label in raw_calibration
    ]
    argmax_correct = sum(
        int(max(range(3), key=lambda index: probabilities[index]) == label)
        for probabilities, label in calibration
    )
    draw_prevalence = actual_draws / len(calibration_rows)
    argmax_accuracy = argmax_correct / len(calibration_rows)
    candidates = [round(0.15 + index * 0.005, 3) for index in range(71)]
    best = None
    best_observed = None
    for threshold in candidates:
        correct = draw_hits = draw_picks = 0
        for probabilities, label in calibration:
            predicted = (
                1 if probabilities[1] >= threshold
                else max((0, 2), key=lambda index: probabilities[index])
            )
            correct += int(predicted == label)
            draw_hits += int(label == 1 and predicted == 1)
            draw_picks += int(predicted == 1)
        accuracy = correct / len(calibration_rows)
        recall = draw_hits / actual_draws
        precision = draw_hits / draw_picks if draw_picks else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        observed = {
            "threshold": threshold, "accuracy": accuracy,
            "argmax_accuracy": argmax_accuracy,
            "draw_precision": precision, "draw_recall": recall,
            "draw_f1": f1, "draw_picks": draw_picks,
            "draw_prevalence": draw_prevalence,
        }
        if best_observed is None or (f1, recall, accuracy) > (
            best_observed["draw_f1"], best_observed["draw_recall"], best_observed["accuracy"]
        ):
            best_observed = observed
        if (
            draw_picks < 10
            or recall < DRAW_TARGET_RECALL
            or f1 < DRAW_TARGET_F1
            or precision <= draw_prevalence
            or accuracy < argmax_accuracy - 0.015
        ):
            continue
        score = (f1, recall, accuracy, -abs(threshold - 0.30))
        if best is None or score > best["score"]:
            best = {
                "score": score,
                "threshold": threshold,
                "accuracy": accuracy,
                "argmax_accuracy": argmax_accuracy,
                "draw_precision": precision,
                "draw_recall": recall,
                "draw_picks": draw_picks,
                "draw_prevalence": draw_prevalence,
            }
    if best is None:
        return {
            "status": "draw_recall_targets_not_met",
            "threshold": None,
            "target_draw_recall": DRAW_TARGET_RECALL,
            "target_draw_f1": DRAW_TARGET_F1,
            "best_observed_candidate": best_observed,
            "argmax_accuracy": argmax_accuracy,
            "draw_prevalence": draw_prevalence,
            "platt_a": platt_a,
            "platt_b": platt_b,
            "calibration_method": "platt_scaling",
            # The outer validation fold must use the exact model that generated
            # these calibration scores. Re-fitting on all outer-train rows here
            # would silently apply an inner-model calibrator to different weights.
            "multiclass_model": multiclass_model,
            "draw_weights": draw_weights,
        }
    best.pop("score", None)
    return {
        "status": "selected", **best,
        "platt_a": platt_a, "platt_b": platt_b,
        "calibration_method": "platt_scaling",
        "multiclass_model": multiclass_model,
        "draw_weights": draw_weights,
    }


def compare_challenger_walk_forward(
    champion_rows: list[tuple[list[float], int]],
    challenger_rows: list[tuple[list[float], int]],
    group_keys: list[Any],
    *,
    folds: int = 4,
    initial_train_fraction: float = 0.60,
) -> dict[str, Any]:
    """Compare champion/challenger/baseline on exactly the same chronological rows."""
    from app.services.league_model import _fit, _fit_multiclass, _group_boundaries, _softmax

    if not (len(champion_rows) == len(challenger_rows) == len(group_keys)):
        return {"status": "blocked_row_alignment_mismatch", "production_enabled": False}
    boundaries = _group_boundaries(group_keys)
    group_count = len(boundaries) - 1
    first_test_group = max(1, int(group_count * initial_train_fraction))
    if folds < 2 or group_count - first_test_group < folds:
        return {
            "status": "insufficient_chronological_folds",
            "fold_count": 0,
            "validation_matches": 0,
            "production_enabled": False,
        }

    totals = {
        name: {"brier": 0.0, "log_loss": 0.0, "correct": 0}
        for name in ("champion", "challenger", "prevalence")
    }
    validation_matches = 0
    fold_wins = 0
    fold_details = []
    draw_probability_observations = {"champion": [], "challenger": []}
    class_counts = {
        name: {
            "actual": [0, 0, 0],
            "predicted": [0, 0, 0],
            "hits": [0, 0, 0],
            "probability_sums_by_actual": [[0.0, 0.0, 0.0] for _ in range(3)],
        }
        for name in ("champion", "challenger", "prevalence")
    }
    draw_thresholds = tuple(round(0.15 + index * 0.01, 2) for index in range(36))
    threshold_counts = {
        name: {
            threshold: {"correct": 0, "actual_draws": 0, "draw_hits": 0, "draw_picks": 0}
            for threshold in draw_thresholds
        }
        for name in ("champion", "challenger")
    }
    for fold in range(folds):
        start_group = first_test_group + ((group_count - first_test_group) * fold // folds)
        end_group = first_test_group + ((group_count - first_test_group) * (fold + 1) // folds)
        start, end = boundaries[start_group], boundaries[end_group]
        if start >= end:
            continue
        champion_train, challenger_train = champion_rows[:start], challenger_rows[:start]
        champion_test, challenger_test = champion_rows[start:end], challenger_rows[start:end]
        champion_weights = _fit(champion_train)
        threshold_selection = _select_nested_draw_threshold(challenger_train, group_keys[:start])
        # Use the same inner-fit weights that produced the held-out calibration
        # probabilities. Do not refit on the full outer training window and then
        # reuse calibration parameters fitted against a different score scale.
        challenger_model = threshold_selection.get("multiclass_model") or _fit_nonlinear(challenger_train)
        challenger_draw_weights = threshold_selection.get("draw_weights") or _fit_weighted_draw_head(challenger_train)
        selected_draw_threshold = threshold_selection.get("threshold")
        rates = [
            sum(1 for _, label in challenger_train if label == class_index) / len(challenger_train)
            for class_index in range(3)
        ]
        fold_scores = {
            name: {"brier": 0.0, "log_loss": 0.0, "correct": 0}
            for name in ("champion", "challenger", "prevalence")
        }
        for (champ_features, label), (chall_features, chall_label) in zip(champion_test, challenger_test):
            if label != chall_label:
                return {"status": "blocked_label_alignment_mismatch", "production_enabled": False}
            champion_prob = _softmax([
                sum(w * x for w, x in zip(class_weights, champ_features))
                for class_weights in champion_weights
            ])
            challenger_base_prob = _nonlinear_probabilities(challenger_model, chall_features)
            challenger_draw_prob = _weighted_draw_probability(challenger_draw_weights, chall_features)
            challenger_prob = _validated_challenger_probabilities(
                challenger_base_prob, challenger_draw_prob, threshold_selection
            )
            for name, probs in (("champion", champion_prob), ("challenger", challenger_prob), ("prevalence", rates)):
                if name in draw_probability_observations:
                    draw_probability_observations[name].append((float(probs[1]), int(label == 1)))
                fold_scores[name]["brier"] += sum(
                    (probs[i] - (1.0 if label == i else 0.0)) ** 2 for i in range(3)
                )
                import math
                fold_scores[name]["log_loss"] -= math.log(max(1e-12, probs[label]))
                if name == "challenger" and selected_draw_threshold is not None:
                    predicted_label = (
                        1 if probs[1] >= selected_draw_threshold
                        else max((0, 2), key=lambda index: probs[index])
                    )
                else:
                    predicted_label = max(range(3), key=lambda i: probs[i])
                fold_scores[name]["correct"] += int(predicted_label == label)
                class_counts[name]["actual"][label] += 1
                class_counts[name]["predicted"][predicted_label] += 1
                for probability_index, probability in enumerate(probs):
                    class_counts[name]["probability_sums_by_actual"][label][probability_index] += float(probability)
                if predicted_label == label:
                    class_counts[name]["hits"][label] += 1
                if name in threshold_counts:
                    for threshold in draw_thresholds:
                        threshold_prediction = (
                            1 if probs[1] >= threshold
                            else max((0, 2), key=lambda index: probs[index])
                        )
                        stats = threshold_counts[name][threshold]
                        stats["correct"] += int(threshold_prediction == label)
                        stats["actual_draws"] += int(label == 1)
                        stats["draw_hits"] += int(label == 1 and threshold_prediction == 1)
                        stats["draw_picks"] += int(threshold_prediction == 1)
        fold_size = end - start
        for name in fold_scores:
            for metric in ("brier", "log_loss", "correct"):
                fold_scores[name][metric] /= fold_size
                totals[name][metric] += fold_scores[name][metric] * fold_size
        challenger_wins = fold_scores["challenger"]["brier"] < fold_scores["champion"]["brier"]
        fold_wins += int(challenger_wins)
        fold_details.append({
            "fold": fold + 1,
            "train_matches": start,
            "validation_matches": fold_size,
            "champion_brier": fold_scores["champion"]["brier"],
            "challenger_brier": fold_scores["challenger"]["brier"],
            "prevalence_brier": fold_scores["prevalence"]["brier"],
            "challenger_log_loss": fold_scores["challenger"]["log_loss"],
            "champion_log_loss": fold_scores["champion"]["log_loss"],
            "challenger_brier_win": challenger_wins,
            "draw_decision_threshold": selected_draw_threshold,
            "draw_head_applied": threshold_selection.get("status") == "selected" and selected_draw_threshold is not None,
            "draw_probability_fallback": (
                None if selected_draw_threshold is not None
                else "multiclass_base_no_validated_threshold"
            ),
            "draw_platt_a": threshold_selection.get("platt_a"),
            "draw_platt_b": threshold_selection.get("platt_b"),
            "inner_draw_threshold_selection": threshold_selection,
        })
        validation_matches += fold_size

    if validation_matches == 0:
        return {"status": "empty_validation", "production_enabled": False}
    summary = {
        name: {metric: value / validation_matches for metric, value in values.items()}
        for name, values in totals.items()
    }
    passed = (
        validation_matches >= 40
        and len(fold_details) == folds
        and fold_wins >= folds - 1
        and summary["challenger"]["brier"] < summary["champion"]["brier"]
        and summary["challenger"]["log_loss"] < summary["champion"]["log_loss"]
        and summary["challenger"]["brier"] < summary["prevalence"]["brier"]
    )
    class_diagnostics = {}
    class_names = ("home_win", "draw", "away_win")
    for name, counts in class_counts.items():
        actual = counts["actual"]
        predicted = counts["predicted"]
        hits = counts["hits"]
        recall = {
            class_names[index]: (hits[index] / actual[index] if actual[index] else None)
            for index in range(3)
        }
        precision = {
            class_names[index]: (hits[index] / predicted[index] if predicted[index] else None)
            for index in range(3)
        }
        probability_sums = counts["probability_sums_by_actual"]
        mean_probabilities_by_actual = {
            class_names[actual_index]: {
                class_names[predicted_index]: (
                    probability_sums[actual_index][predicted_index] / actual[actual_index]
                    if actual[actual_index] else None
                )
                for predicted_index in range(3)
            }
            for actual_index in range(3)
        }
        class_diagnostics[name] = {
            "actual_counts": {class_names[index]: actual[index] for index in range(3)},
            "predicted_counts": {class_names[index]: predicted[index] for index in range(3)},
            "class_recall": recall,
            "class_precision": precision,
            "draw_recall": recall["draw"],
            "draw_precision": precision["draw"],
            "draw_top_picks": predicted[1],
            "draw_f1": (
                2 * (hits[1] / predicted[1]) * (hits[1] / actual[1]) /
                ((hits[1] / predicted[1]) + (hits[1] / actual[1]))
                if predicted[1] and actual[1] and (hits[1] / predicted[1]) + (hits[1] / actual[1]) else 0.0
            ),
            "mean_probabilities_by_actual_class": mean_probabilities_by_actual,
        }
    # Binary draw expected calibration error on untouched outer validation.
    for model_name, observations in draw_probability_observations.items():
        if observations:
            ece = 0.0
            for bin_index in range(10):
                lower, upper = bin_index / 10.0, (bin_index + 1) / 10.0
                bucket = [item for item in observations if lower <= item[0] < upper or (bin_index == 9 and item[0] == 1.0)]
                if bucket:
                    mean_probability = sum(item[0] for item in bucket) / len(bucket)
                    observed_rate = sum(item[1] for item in bucket) / len(bucket)
                    ece += len(bucket) / len(observations) * abs(mean_probability - observed_rate)
            class_diagnostics[model_name]["draw_ece"] = ece
            class_diagnostics[model_name]["draw_probability_validation_samples"] = len(observations)
        else:
            class_diagnostics[model_name]["draw_ece"] = None
            class_diagnostics[model_name]["draw_probability_validation_samples"] = 0
    selected_thresholds = sorted(
        float(item["draw_decision_threshold"])
        for item in fold_details
        if item.get("draw_decision_threshold") is not None
    )
    minimum_threshold_folds = max(2, folds - 1)
    production_threshold = None
    if len(selected_thresholds) >= minimum_threshold_folds:
        middle = len(selected_thresholds) // 2
        production_threshold = (
            selected_thresholds[middle]
            if len(selected_thresholds) % 2
            else (selected_thresholds[middle - 1] + selected_thresholds[middle]) / 2.0
        )
    calibration_folds = [
        item for item in fold_details
        if item.get("draw_platt_a") is not None and item.get("draw_platt_b") is not None
    ]
    platt_a_values = sorted(float(item["draw_platt_a"]) for item in calibration_folds)
    platt_b_values = sorted(float(item["draw_platt_b"]) for item in calibration_folds)
    def _median(values: list[float]) -> float:
        if not values:
            return 1.0 if values is platt_a_values else 0.0
        middle = len(values) // 2
        return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2.0
    draw_decision_policy = {
        "status": "nested_threshold_candidate" if production_threshold is not None else "no_nested_threshold_candidate",
        "threshold_by_fold": [item.get("draw_decision_threshold") for item in fold_details],
        "selected_fold_count": len(selected_thresholds),
        "required_selected_fold_count": minimum_threshold_folds,
        "production_threshold": production_threshold,
        "calibration_method": "platt_scaling",
        "platt_a": _median(platt_a_values) if platt_a_values else 1.0,
        "platt_b": _median(platt_b_values) if platt_b_values else 0.0,
        "calibration_fold_count": len(calibration_folds),
        "outer_validation_accuracy": summary["challenger"]["correct"] if validation_matches else None,
    }
    draw_threshold_sweep = {}
    for name, thresholds in threshold_counts.items():
        draw_threshold_sweep[name] = {}
        for threshold, stats in thresholds.items():
            draw_threshold_sweep[name][f"{threshold:.2f}"] = {
                "accuracy": stats["correct"] / validation_matches,
                "draw_recall": stats["draw_hits"] / stats["actual_draws"] if stats["actual_draws"] else None,
                "draw_precision": stats["draw_hits"] / stats["draw_picks"] if stats["draw_picks"] else None,
                "draw_f1": (
                    2 * (stats["draw_hits"] / stats["draw_picks"]) * (stats["draw_hits"] / stats["actual_draws"]) /
                    ((stats["draw_hits"] / stats["draw_picks"]) + (stats["draw_hits"] / stats["actual_draws"]))
                    if stats["draw_picks"] and stats["actual_draws"] and stats["draw_hits"] else 0.0
                ),
                "draw_picks": stats["draw_picks"],
                "actual_draws": stats["actual_draws"],
            }
    return {
        "status": "validated_challenger_pass" if passed else "challenger_not_proven_better",
        "fold_count": len(fold_details),
        "validation_matches": validation_matches,
        "fold_brier_wins": fold_wins,
        "metrics": summary,
        "class_diagnostics": class_diagnostics,
        "draw_decision_policy": draw_decision_policy,
        "draw_threshold_sweep": {
            "status": "diagnostic_only_not_production",
            "thresholds_are_not_promoted": True,
            "results": draw_threshold_sweep,
        },
        "fold_details": fold_details,
        "promotion_rule": (
            "same fixtures and chronological folds; at least 40 validation matches; "
            "challenger Brier and log loss beat champion; challenger Brier beats prevalence; "
            "challenger Brier wins at least 3 of 4 folds"
        ),
        "production_enabled": passed,
    }
