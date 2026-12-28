from scripts.evaluate_draw_proximity_ab import _summarize


def test_summarize_uses_match_weighted_fold_metrics_and_draw_diagnostics():
    result = {
        "fold_details": [
            {"validation_matches": 10, "model_accuracy": 0.5, "model_log_loss": 1.0},
            {"validation_matches": 30, "model_accuracy": 0.6, "model_log_loss": 0.8},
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
