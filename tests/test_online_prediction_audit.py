from datetime import datetime, timezone

from scripts.audit_online_predictions import build_report, summarize_predictions


def sample_row(run_id, league, version, home_score, away_score, probabilities):
    return {
        "run_id": run_id,
        "league_key": league,
        "model_version": version,
        "provider_match_id": f"event-{run_id}",
        "home_team": "Home",
        "away_team": "Away",
        "kickoff_utc": datetime(2026, 12, 1, tzinfo=timezone.utc),
        "started_at": datetime(2026, 12, 1, 1, tzinfo=timezone.utc),
        "home_score": home_score,
        "away_score": away_score,
        "evidence_status": "official_confirmed",
        "result_source": "test-fixture",
        "result": {"probabilities": probabilities} if probabilities is not None else {},
    }


def test_audit_metrics_use_normalized_three_way_probabilities_and_draw_metrics():
    rows = [
        sample_row(1, "EPL", "v1", 2, 0, {"home_win": 70, "draw": 20, "away_win": 10}),
        sample_row(2, "EPL", "v1", 1, 1, {"home_win": 20, "draw": 60, "away_win": 20}),
        sample_row(3, "EPL", "v1", 0, 1, {"home_win": 30, "draw": 20, "away_win": 50}),
        sample_row(4, "EPL", "v1", 0, 0, None),
    ]

    metrics = summarize_predictions(rows)

    assert metrics["prediction_count"] == 3
    assert metrics["accuracy"] == 1.0
    assert metrics["draw_precision"] == 1.0
    assert metrics["draw_recall"] == 1.0
    assert metrics["draw_f1"] == 1.0
    assert metrics["draw_actual_count"] == 1
    assert metrics["draw_top_picks"] == 1
    assert metrics["excluded_missing_probabilities"] == 1
    assert metrics["brier_score"] > 0
    assert metrics["log_loss"] > 0


def test_audit_report_keeps_leagues_and_model_versions_separate():
    rows = [
        sample_row(1, "EPL", "v1", 1, 0, {"home_win": 50, "draw": 30, "away_win": 20}),
        sample_row(2, "EPL", "v2", 0, 1, {"home_win": 20, "draw": 30, "away_win": 50}),
        sample_row(3, "A_LEAGUE_MEN", "v1", 0, 0, {"home_win": 25, "draw": 50, "away_win": 25}),
    ]

    report = build_report(rows)

    assert report["deduplicated_event_version_count"] == 3
    assert set(report["groups"]) == {
        "EPL::v1", "EPL::v2", "A_LEAGUE_MEN::v1"
    }
    assert report["database_read_only"] is True
    assert report["production_artifacts_written"] is False


def test_empty_audit_reports_unavailable_metrics_not_zero_accuracy():
    metrics = summarize_predictions([])
    assert metrics["prediction_count"] == 0
    assert metrics["accuracy"] is None
    assert metrics["brier_score"] is None
    assert metrics["log_loss"] is None
    assert metrics["draw_recall"] is None


def test_market_reference_is_scored_separately_from_model_probabilities():
    from scripts.audit_online_predictions import summarize_market_predictions

    rows = [
        {
            **sample_row(10, "EPL", "v1", 1, 3, {"home_win": 27.9, "draw": 23.5, "away_win": 48.6}),
            "market_consensus": {
                "status": "calculated",
                "home": 18.28,
                "draw": 22.82,
                "away": 58.90,
                "bookmaker_count": 6,
            },
        },
        {
            **sample_row(11, "EPL", "v1", 2, 0, {"home_win": 28.47, "draw": 23.84, "away_win": 47.68}),
            "market_consensus": {
                "status": "calculated",
                "home": 46.29,
                "draw": 26.12,
                "away": 27.59,
                "bookmaker_count": 6,
            },
        },
        {
            **sample_row(12, "EPL", "v1", 0, 0, {"home_win": 30, "draw": 40, "away_win": 30}),
            "market_consensus": {
                "status": "unavailable",
                "bookmaker_count": 0,
            },
        },
    ]

    market = summarize_market_predictions(rows)

    assert market["prediction_count"] == 2
    assert market["accuracy"] == 1.0
    assert market["draw_actual_count"] == 0
    assert market["draw_top_picks"] == 0
    assert market["brier_score"] > 0
    assert market["log_loss"] > 0


def test_report_marks_market_as_reference_only_and_reports_coverage():
    rows = [
        {
            **sample_row(20, "EPL", "v1", 0, 1, {"home_win": 30, "draw": 20, "away_win": 50}),
            "market_consensus": {"status": "calculated", "home": 20, "draw": 25, "away": 55},
            "market_captured_at": datetime(2026, 12, 1, tzinfo=timezone.utc),
            "market_count": "6",
        },
        {
            **sample_row(21, "EPL", "v1", 1, 1, {"home_win": 30, "draw": 40, "away_win": 30}),
            "market_consensus": {"status": "unavailable", "bookmaker_count": 0},
            "market_captured_at": datetime(2026, 12, 1, tzinfo=timezone.utc),
            "market_count": "0",
        },
    ]

    report = build_report(rows)
    group = report["groups"]["EPL::v1"]
    reference = group["market_reference"]

    assert group["model_on_market_covered_subset"]["prediction_count"] == 1
    assert group["model_on_market_covered_subset"]["same_events_as_market_reference"] is True
    assert reference["reference_only_not_model_input"] is True
    assert "no later than the model prediction timestamp" in reference["timestamp_policy"]
    assert reference["snapshot_present_count"] == 2
    assert reference["calculated_snapshot_count"] == 1
    assert reference["prediction_count"] == 1


def test_market_probabilities_normalize_percentages_and_reject_unavailable_quotes():
    from scripts.audit_online_predictions import _market_probabilities

    row = {
        "market_consensus": {
            "status": "calculated",
            "home": 46.0,
            "draw": 26.0,
            "away": 28.0,
        }
    }
    normalized = _market_probabilities(row)
    assert normalized == {
        "home_win": 0.46,
        "draw": 0.26,
        "away_win": 0.28,
    }
    assert _market_probabilities({
        "market_consensus": {"status": "unavailable", "bookmaker_count": 0}
    }) is None
