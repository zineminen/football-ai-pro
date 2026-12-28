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
