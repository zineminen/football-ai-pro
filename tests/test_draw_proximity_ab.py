from scripts.evaluate_draw_proximity_ab import _summarize


def test_summarize_uses_match_weighted_fold_metrics_and_draw_diagnostics():
    result = {
        "fold_details": [
            {
                "fold": 1, "train_matches": 6, "validation_matches": 10, "model_accuracy": 0.5, "model_log_loss": 1.0,
                "validation_class_counts": {"home_win": 4, "draw": 3, "away_win": 3},
                "predicted_class_counts": {"home_win": 6, "draw": 2, "away_win": 2},
                "class_recall": {"draw": 0.333333},
                "draw_probability_calibration_bins": [{"lower_bound": 0.2, "upper_bound": 0.3, "matches": 10, "mean_predicted_draw_probability": 0.25, "observed_draw_rate": 0.3}],
                "nested_draw_calibration": {
                    "status": "evaluated", "draw_logit_bias": 0.2,
                    "raw_brier_score": 0.62, "adjusted_brier_score": 0.59,
                    "raw_log_loss": 1.05, "adjusted_log_loss": 0.98,
                    "raw_draw_recall": 0.1, "adjusted_draw_recall": 0.2,
                    "adjusted_draw_picks": 2,
                },
            },
            {
                "fold": 2, "train_matches": 16, "validation_matches": 30, "model_accuracy": 0.6, "model_log_loss": 0.8,
                "validation_class_counts": {"home_win": 10, "draw": 10, "away_win": 10},
                "predicted_class_counts": {"home_win": 15, "draw": 5, "away_win": 10},
                "class_recall": {"draw": 0.2},
                "nested_draw_calibration": {
                    "status": "insufficient_inner_chronological_holdout", "draw_logit_bias": None,
                    "raw_brier_score": None, "adjusted_brier_score": None,
                    "raw_log_loss": None, "adjusted_log_loss": None,
                    "raw_draw_recall": 0.0, "adjusted_draw_recall": None,
                    "adjusted_draw_picks": None,
                },
            },
        ],
        "model_brier_score": 0.61,
        "class_diagnostics": {
            "class_recall": {"draw": 0.125},
            "predicted_class_counts": {"draw": 4},
            "confusion_matrix_true_by_predicted": {
                "draw": {"draw": 2}
            },
        },
        "improved_folds": 1,
        "nested_draw_calibration_experiment": {"status": "evaluated_not_passed", "raw_draw_recall": 0.1, "adjusted_draw_recall": 0.2},
    }

    summary = _summarize(result)

    assert summary["validation_matches"] == 40
    assert summary["accuracy"] == 0.575
    assert summary["log_loss"] == 0.85
    assert summary["brier_score"] == 0.61
    assert summary["draw_recall"] == 0.125
    assert summary["draw_precision"] == 0.5
    assert summary["draw_f1"] == 0.2
    assert summary["draw_top_picks"] == 4
    assert summary["fold_count"] == 2
    assert summary["nested_draw_calibration_experiment"]["status"] == "evaluated_not_passed"
    assert summary["nested_draw_calibration_experiment"]["adjusted_draw_recall"] == 0.2
    assert len(summary["fold_details"]) == 2
    first_fold = summary["fold_details"][0]
    assert first_fold["fold"] == 1
    assert first_fold["train_matches"] == 6
    assert first_fold["validation_draw_count"] == 3
    assert first_fold["validation_draw_rate"] == 0.3
    assert first_fold["draw_sample_status"] == "low_draw_sample"
    assert first_fold["validation_class_counts"]["draw"] == 3
    assert first_fold["predicted_class_counts"]["draw"] == 2
    assert first_fold["class_recall"]["draw"] == 0.333333
    assert first_fold["draw_probability_calibration_bins"][0]["mean_predicted_draw_probability"] == 0.25
    assert first_fold["nested_draw_calibration"]["draw_logit_bias"] == 0.2
    assert first_fold["nested_draw_calibration"]["adjusted_brier_score"] == 0.59
    assert summary["fold_details"][1]["nested_draw_calibration"]["status"] == "insufficient_inner_chronological_holdout"


def test_summarize_marks_empty_validation_as_unavailable():
    summary = _summarize({"fold_details": [], "class_diagnostics": {}})

    assert summary["validation_matches"] == 0
    assert summary["accuracy"] is None
    assert summary["brier_score"] is None
    assert summary["log_loss"] is None
    assert summary["draw_recall"] is None
    assert summary["draw_precision"] is None
    assert summary["draw_f1"] is None
    assert summary["draw_top_picks"] == 0
