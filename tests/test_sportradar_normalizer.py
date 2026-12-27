from datetime import datetime, timezone

from app.providers.sportradar_normalizer import normalize_sportradar_summary


def summary_payload():
    return {
        "generated_at": "2026-12-26T22:00:00Z",
        "sport_event": {
            "id": "sr:sport_event:123",
            "start_time": "2026-12-20T16:30:00Z",
            "sport_event_context": {
                "competition": {"id": "sr:competition:17", "name": "Premier League"}
            },
            "competitors": [
                {"id": "sr:competitor:1", "name": "Home FC", "qualifier": "home"},
                {"id": "sr:competitor:2", "name": "Away FC", "qualifier": "away"},
            ],
        },
        "sport_event_status": {
            "status": "closed",
            "home_score": 2,
            "away_score": 1,
        },
    }


def test_normalizes_completed_match_to_accepted_history_record():
    result = normalize_sportradar_summary(
        "EPL", summary_payload(),
        observed_at=datetime(2026, 12, 27, tzinfo=timezone.utc),
    )
    assert result["status"] == "accepted"
    assert result["record"]["dataset_key"] == "epl"
    assert result["record"]["home_score"] == 2
    assert result["record"]["away_score"] == 1
    assert result["record"]["source_competition_id"] == "sr:competition:17"


def test_quarantines_summary_without_final_score():
    payload = summary_payload()
    del payload["sport_event_status"]["home_score"]
    result = normalize_sportradar_summary("EPL", payload)
    assert result["status"] == "quarantined"
    assert "invalid_home_score" in result["reasons"]


def test_quarantines_non_completed_summary():
    payload = summary_payload()
    payload["sport_event_status"]["status"] = "live"
    result = normalize_sportradar_summary("EPL", payload)
    assert result["status"] == "quarantined"
    assert "match_not_confirmed_completed" in result["reasons"]


def test_quarantines_unconfigured_competition():
    result = normalize_sportradar_summary("UNKNOWN", summary_payload())
    assert result["status"] == "quarantined"
    assert "unsupported_league" in result["reasons"]
    assert "not_confirmed_adult_competition" in result["reasons"]


def test_normalizes_verified_first_period_scores_for_half_time_training():
    payload = summary_payload()
    payload["sport_event_status"]["period_scores"] = [
        {"period_number": 1, "home_score": 1, "away_score": 0},
        {"period_number": 2, "home_score": 1, "away_score": 1},
    ]
    result = normalize_sportradar_summary(
        "EPL", payload,
        observed_at=datetime(2026, 12, 27, tzinfo=timezone.utc),
    )
    assert result["status"] == "accepted"
    assert result["record"]["half_time_home_score"] == 1
    assert result["record"]["half_time_away_score"] == 0


def test_preserves_verified_team_statistics_and_coverage_for_future_training():
    payload = summary_payload()
    payload["sport_event"]["coverage"] = {"sport_event_properties": {
        "basic_team_stats": True, "lineups": True, "unrelated_field": "ignore"
    }}
    payload["statistics"] = {"totals": {"competitors": [
        {"id": "sr:competitor:1", "qualifier": "home", "statistics": {
            "shots_total": 14, "shots_on_target": 6, "corner_kicks": 7,
            "ball_possession": 58, "unknown_metric": 999, "fouls": -1,
        }},
        {"id": "sr:competitor:2", "qualifier": "away", "statistics": {
            "shots_total": 8, "shots_on_target": 2, "corner_kicks": 3,
            "ball_possession": 42,
        }},
        # Wrong team identity must never be attached to either side.
        {"id": "sr:competitor:999", "qualifier": "home", "statistics": {"shots_total": 100}},
    ]}}
    result = normalize_sportradar_summary("EPL", payload)
    assert result["status"] == "accepted"
    assert result["record"]["team_statistics_status"] == "available"
    assert result["record"]["team_statistics"] == {
        "home": {"shots_total": 14, "shots_on_target": 6, "corner_kicks": 7, "ball_possession": 58},
        "away": {"shots_total": 8, "shots_on_target": 2, "corner_kicks": 3, "ball_possession": 42},
    }
    assert result["record"]["coverage_properties"] == {"basic_team_stats": True, "lineups": True}


def test_marks_missing_statistics_unavailable_instead_of_zero():
    result = normalize_sportradar_summary("EPL", summary_payload())
    assert result["status"] == "accepted"
    assert result["record"]["team_statistics_status"] == "unavailable"
    assert "team_statistics" not in result["record"]
