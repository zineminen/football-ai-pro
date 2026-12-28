from app.services.web_crawler import CRAWLER_LEAGUES, _parse_fd_csv, validate_record


def test_crawler_scope_is_derived_from_enabled_existing_league_models():
    assert CRAWLER_LEAGUES == {
        key for key, config in __import__("app.leagues", fromlist=["LEAGUES"]).LEAGUES.items()
        if config.get("dataset") and config.get("provider_collection_enabled") is True
    }
    assert "EPL" in CRAWLER_LEAGUES
    assert "J_LEAGUE" in CRAWLER_LEAGUES
    assert "A_LEAGUE_MEN" in CRAWLER_LEAGUES


def test_validator_blocks_missing_identity_and_unconfirmed_adult_competition():
    row = {"home_team": "A", "away_team": "B", "kickoff_utc": "2026-12-30T12:00:00+00:00"}
    score, reasons = validate_record("EPL", row, "https://www.football-data.co.uk/test.csv", "football-data.co.uk")
    assert score <= 60
    assert "adult_men_competition_not_confirmed" in reasons
    assert "missing_source_record_id" in reasons


def test_validator_blocks_postmatch_statistics_as_prematch_features():
    row = {
        "source_record_id": "x", "home_team": "A", "away_team": "B",
        "kickoff_utc": "2026-12-30T12:00:00+00:00", "is_adult_competition": True,
        "match_status": "scheduled", "home_shots": 12,
    }
    _, reasons = validate_record("EPL", row, "https://www.football-data.co.uk/test.csv", "football-data.co.uk")
    assert "postmatch_or_unverified_timing_fields_not_allowed" in reasons


def test_validator_rejects_youth_and_non_public_urls():
    row = {
        "source_record_id": "x", "home_team": "A U19", "away_team": "B",
        "kickoff_utc": "2026-12-30T12:00:00+00:00", "is_adult_competition": True,
    }
    _, reasons = validate_record("EPL", row, "http://127.0.0.1/data.csv", "unknown")
    assert "source_url_not_public_https" in reasons
    assert "youth_or_women_competition_excluded" in reasons


def test_finished_scores_are_isolated_as_result_labels():
    csv_data = "Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,HS,AS,HC,AC\\n27/12/26,15:00,Arsenal,Chelsea,2,1,1,0,12,8,5,3\\n"
    rows = _parse_fd_csv(csv_data, "EPL", "https://www.football-data.co.uk/mmz4281/2627/E0.csv", "2627")
    assert len(rows) == 1
    assert rows[0]["home_team"] == "Arsenal"
    assert rows[0]["result_label"]["home_score"] == 2
    assert rows[0]["result_label"]["away_score"] == 1
    assert rows[0]["feature_scope"] == "outcome_label_only"
    assert "home_shots" not in rows[0]
    assert "home_corners" not in rows[0]
}
