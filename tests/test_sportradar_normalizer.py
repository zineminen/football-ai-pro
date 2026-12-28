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


def test_quarantines_event_when_provider_competition_id_does_not_match_league_whitelist():
    payload = summary_payload()
    payload["sport_event"]["sport_event_context"]["competition"]["id"] = "sr:competition:999"
    result = normalize_sportradar_summary("EPL", payload)
    assert result["status"] == "quarantined"
    assert "not_confirmed_adult_competition" in result["reasons"]
    assert result["record"]["is_adult_competition"] is False
    assert result["record"]["source_competition_id"] == "sr:competition:999"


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


def test_preserves_player_passing_stats_and_match_context_without_inventing_missing_values():
    payload = summary_payload()
    payload["sport_event"]["venue"] = {
        "id": "sr:venue:10", "name": "Example Stadium", "city_name": "London",
        "country_code": "ENG", "capacity": 60000, "unrelated": "ignore",
    }
    payload["sport_event_conditions"] = {
        "weather": {"overall_conditions": "good", "pitch_conditions": "medium"},
        "referees": [{
            "id": "sr:referee:20", "name": "Example Referee",
            "nationality": "England", "type": "main_referee", "unrelated": "ignore",
        }],
        "ground": {"neutral": False},
    }
    payload["statistics"] = {"totals": {"competitors": [
        {
            "id": "sr:competitor:1", "qualifier": "home",
            "statistics": {
                "ball_possession": 61, "passes_successful": 510,
                "passes_total": 590, "long_passes_successful": 32,
            },
            "players": [{
                "id": "sr:player:11", "name": "Home Midfielder", "starter": True,
                "statistics": {
                    "passes_successful": 75, "passes_total": 84,
                    "chances_created": 3, "dribbles_completed": 2,
                    "unknown_metric": 999, "negative_metric": -1,
                },
            }],
        },
        {
            "id": "sr:competitor:2", "qualifier": "away",
            "statistics": {"ball_possession": 39, "passes_successful": 290, "passes_total": 370},
            "players": [{
                "id": "sr:player:22", "name": "Away Defender", "starter": False,
                "statistics": {"passes_successful": 35, "passes_total": 48},
            }],
        },
    ]}}
    result = normalize_sportradar_summary("EPL", payload)
    record = result["record"]
    assert record["team_statistics"]["home"]["passes_successful"] == 510
    assert record["team_statistics"]["home"]["passes_total"] == 590
    assert record["team_statistics"]["home"]["pass_accuracy_pct"] == 86.441
    assert record["player_statistics_status"] == "available"
    assert record["player_statistics"]["home"][0]["statistics"] == {
        "passes_successful": 75, "passes_total": 84,
        "pass_accuracy_pct": 89.286,
        "chances_created": 3, "dribbles_completed": 2,
    }
    assert record["match_context"]["venue"]["name"] == "Example Stadium"
    assert record["match_context"]["weather"] == {
        "overall_conditions": "good", "pitch_conditions": "medium",
    }
    assert record["match_context"]["referees"][0]["id"] == "sr:referee:20"
    assert "unrelated" not in record["match_context"]["venue"]


def test_extended_statistics_merge_requires_exact_event_team_and_score_identity():
    from app.providers.sportradar_normalizer import merge_verified_extended_summary

    base = normalize_sportradar_summary("EPL", summary_payload())["record"]
    extended = summary_payload()
    extended["statistics"] = {"totals": {"competitors": [
        {
            "id": "sr:competitor:1", "qualifier": "home",
            "statistics": {"passes_successful": 510, "passes_total": 590},
            "players": [{
                "id": "sr:player:11", "name": "Midfielder", "starter": True,
                "statistics": {"passes_successful": 75, "passes_total": 84},
            }],
        },
        {
            "id": "sr:competitor:2", "qualifier": "away",
            "statistics": {"passes_successful": 290, "passes_total": 370},
        },
    ]}}
    status = merge_verified_extended_summary(base, extended)
    assert status == "available"
    assert base["team_statistics"]["home"]["pass_accuracy_pct"] == 86.441
    assert base["player_statistics"]["home"][0]["statistics"]["pass_accuracy_pct"] == 89.286

    conflicting = summary_payload()
    conflicting["sport_event"]["id"] = "sr:sport_event:999"
    before = dict(base["team_statistics"]["home"])
    assert merge_verified_extended_summary(base, conflicting) == "identity_conflict"
    assert base["team_statistics"]["home"] == before
