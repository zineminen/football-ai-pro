from datetime import datetime, timedelta, timezone

from app.services.odds_fusion_experiment import (
    _blend,
    _probabilities,
    evaluate_league,
)


def _rows(count=80):
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    rows = []
    for index in range(count):
        # Deterministic synthetic fixture: used only to test mechanics, not report model skill.
        label = index % 3
        model = [0.70, 0.15, 0.15]
        if label == 1:
            model = [0.15, 0.70, 0.15]
        elif label == 2:
            model = [0.15, 0.15, 0.70]
        market = [0.34, 0.33, 0.33]
        rows.append({
            "match_id": index + 1,
            "kickoff": start + timedelta(days=index),
            "model": model,
            "market": market,
            "label": label,
        })
    return rows


def test_probability_parser_rejects_incomplete_or_invalid_probabilities():
    assert _probabilities({"home_win": 50, "draw": 30, "away_win": 20},
                          ("home_win", "draw", "away_win")) == [0.5, 0.3, 0.2]
    assert _probabilities({"home_win": 50, "draw": 30},
                          ("home_win", "draw", "away_win")) is None
    assert _probabilities({"home_win": 80, "draw": 30, "away_win": 10},
                          ("home_win", "draw", "away_win")) is None


def test_blend_is_normalized_and_zero_weight_preserves_model():
    model = [0.5, 0.3, 0.2]
    market = [0.2, 0.3, 0.5]
    assert _blend(model, market, 0.0) == model
    blended = _blend(model, market, 0.25)
    assert abs(sum(blended) - 1.0) < 1e-12
    assert blended[0] < model[0]
    assert blended[2] > model[2]


def test_insufficient_history_never_enables_production():
    report = evaluate_league(_rows(40))
    assert report["status"] == "insufficient_paired_history"
    assert report["production_enabled"] is False


def test_walk_forward_report_is_chronological_and_production_stays_disabled():
    report = evaluate_league(_rows(80))
    assert report["fold_count"] == 4
    assert report["out_of_sample_matches"] > 0
    assert report["model_only"]["matches"] == report["blended_walk_forward"]["matches"]
    assert report["production_enabled"] is False
    assert len(report["folds"]) == 4
