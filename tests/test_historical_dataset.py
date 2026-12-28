from app.services.historical_dataset import (
    validate_historical_batch,
    validate_historical_record,
)


def valid_record(**overrides):
    record = {
        "league_key": "EPL",
        "provider_match_id": "sr:sport_event:123",
        "kickoff_utc": "2026-12-01T15:00:00Z",
        "home_team_id": "sr:competitor:1",
        "home_team": "Home FC",
        "away_team_id": "sr:competitor:2",
        "away_team": "Away FC",
        "match_status": "closed",
        "home_score": 2,
        "away_score": 1,
        "is_adult_competition": True,
        "gender": "male",
        "age_category": "adult",
        "source": "Sportradar",
        "evidence_status": "official_confirmed",
        "observed_at": "2026-12-02T00:00:00Z",
    }
    record.update(overrides)
    return record


def test_accepts_verified_adult_mens_completed_match_and_isolates_league():
    result = validate_historical_record(valid_record())
    assert result["status"] == "accepted"
    assert result["record"]["dataset_key"] == "epl"
    assert result["record"]["kickoff_utc"] == "2026-12-01T15:00:00+00:00"


def test_quarantines_youth_or_non_mens_records():
    youth = validate_historical_record(valid_record(age_category="u19"))
    women = validate_historical_record(valid_record(gender="female"))
    assert youth["status"] == "quarantined"
    assert "age_category_not_confirmed_adult" in youth["reasons"]
    assert women["status"] == "quarantined"
    assert "not_confirmed_male_competition" in women["reasons"]


def test_quarantines_unverified_scores_and_naive_timestamps():
    result = validate_historical_record(valid_record(
        evidence_status="third_party_pending",
        kickoff_utc="2026-12-01T15:00:00",
    ))
    assert result["status"] == "quarantined"
    assert "result_evidence_not_verified" in result["reasons"]
    assert "invalid_or_timezone_naive_kickoff" in result["reasons"]


def test_quarantines_conflicting_duplicate_match_records():
    rows = [
        valid_record(),
        valid_record(home_score=0, away_score=0),
    ]
    results = validate_historical_batch(rows)
    assert all(item["status"] == "quarantined" for item in results)
    assert all(
        "conflicting_duplicate_match_records" in item["reasons"]
        for item in results
    )


def test_quarantines_identical_duplicate_records_to_prevent_double_counting():
    results = validate_historical_batch([valid_record(), valid_record()])
    assert results[0]["status"] == "accepted"
    assert results[1]["status"] == "quarantined"
    assert "duplicate_match_record" in results[1]["reasons"]


def test_keeps_eight_league_datasets_separate():
    league_keys = [
        ("EPL", "epl"),
        ("LALIGA", "laliga"),
        ("SERIE_A", "serie_a"),
        ("BUNDESLIGA", "bundesliga"),
        ("LIGUE_1", "ligue_1"),
        ("J_LEAGUE", "j_league"),
        ("A_LEAGUE_MEN", "a_league_men"),
        ("EFL_CHAMPIONSHIP", "efl_championship"),
    ]
    for league_key, dataset_key in league_keys:
        result = validate_historical_record(valid_record(league_key=league_key))
        assert result["status"] == "accepted"
        assert result["record"]["dataset_key"] == dataset_key


def test_accepts_cross_checked_efl_history_and_preserves_raw_provenance():
    result = validate_historical_record(valid_record(
        league_key="EFL_CHAMPIONSHIP",
        provider_match_id="efl-championship:2004-08-07:leedsunited:derbycounty",
        source="seanelvidge/England-football-results+openfootball/england",
        evidence_status="independently_cross_checked",
        raw_record={
            "division": "Football League Championship",
            "tier": 2,
            "kickoff_precision": "date_only",
            "cross_check": {
                "matched": True,
                "sources": ["england_results_csv", "openfootball_season_txt"],
            },
        },
    ))
    assert result["status"] == "accepted"
    assert result["record"]["dataset_key"] == "efl_championship"
    assert result["record"]["raw_record"]["kickoff_precision"] == "date_only"
