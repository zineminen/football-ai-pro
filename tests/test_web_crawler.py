from app.services.web_crawler import DATA_MODULES, _parse_fd_csv, validate_record


def test_all_twenty_requested_data_modules_are_defined():
    assert len(DATA_MODULES) == 20
    assert "20_data_quality" in DATA_MODULES
    assert "15_market_movement" in DATA_MODULES


def test_validator_blocks_missing_identity_and_unconfirmed_adult_competition():
    row = {"home_team": "A", "away_team": "B", "kickoff_utc": "2026-12-30T12:00:00+00:00"}
    score, reasons = validate_record("EPL", row, "https://www.football-data.co.uk/test.csv", "football-data.co.uk")
    assert score < 60
    assert "adult_men_competition_not_confirmed" in reasons
    assert "missing_source_record_id" in reasons


def test_validator_blocks_postmatch_leakage_into_prematch_row():
    row = {
        "source_record_id": "x", "home_team": "A", "away_team": "B",
        "kickoff_utc": "2026-12-30T12:00:00+00:00", "is_adult_competition": True,
        "match_status": "scheduled", "home_score": 1,
    }
    _, reasons = validate_record("EPL", row, "https://www.football-data.co.uk/test.csv", "football-data.co.uk")
    assert "postmatch_fields_on_prematch_record" in reasons


def test_validator_rejects_untrusted_host_and_youth_league():
    row = {
        "source_record_id": "x", "home_team": "A U19", "away_team": "B",
        "kickoff_utc": "2026-12-30T12:00:00+00:00", "is_adult_competition": True,
    }
    _, reasons = validate_record("EPL", row, "https://example.com/data.csv", "unknown")
    assert "source_not_allowlisted" in reasons
    assert "youth_or_women_competition_excluded" in reasons


def test_football_data_csv_parser_extracts_historical_match_fields():
    csv_data = "Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,HS,AS,HC,AC\n27/12/26,15:00,Arsenal,Chelsea,2,1,1,0,12,8,5,3\n"
    rows = _parse_fd_csv(csv_data, "EPL", "https://www.football-data.co.uk/mmz4281/2627/E0.csv", "2627")
    assert len(rows) == 1
    assert rows[0]["home_team"] == "Arsenal"
    assert rows[0]["home_score"] == 2
    assert rows[0]["home_corners"] == "5"
    assert rows[0]["match_status"] == "finished"
