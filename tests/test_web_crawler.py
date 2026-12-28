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
    csv_data = "Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,HS,AS,HC,AC\n27/12/26,15:00,Arsenal,Chelsea,2,1,1,0,12,8,5,3\n"
    rows = _parse_fd_csv(csv_data, "EPL", "https://www.football-data.co.uk/mmz4281/2627/E0.csv", "2627")
    assert len(rows) == 1
    assert rows[0]["home_team"] == "Arsenal"
    assert rows[0]["result_label"]["home_score"] == 2
    assert rows[0]["result_label"]["away_score"] == 1
    assert rows[0]["feature_scope"] == "outcome_label_only"
    assert "home_shots" not in rows[0]
    assert "home_corners" not in rows[0]


def test_default_registry_uses_independent_public_sites_and_only_enabled_leagues():
    from app.services.source_adapters import _default_public_registry, EXCLUDED_PROVIDER_MARKERS

    registry = _default_public_registry()
    assert {"EPL", "EFL_CHAMPIONSHIP", "LALIGA", "SERIE_A", "BUNDESLIGA",
            "LIGUE_1", "J_LEAGUE", "A_LEAGUE_MEN"} <= set(registry)
    providers = {item["provider"] for feeds in registry.values() for item in feeds}
    assert "open-matchday" in providers
    assert "openfootball" in providers
    assert "football-data.co.uk" in providers
    assert "espn" in providers
    assert not any(any(marker.replace("_", "").replace("-", "") in
                       item["provider"].replace("_", "").replace("-", "")
                       for marker in EXCLUDED_PROVIDER_MARKERS)
                   for feeds in registry.values() for item in feeds)


def test_openfootball_json_is_normalized_without_promoting_postmatch_stats():
    from app.services.source_adapters import parse_source_payload

    payload = b'{"name":"English Premier League","matches":[{"date":"2026-12-30","time":"20:00","team1":"Arsenal","team2":"Chelsea","score":{"ft":[2,1],"ht":[1,0]}}]}'
    rows = parse_source_payload(payload, "application/json", "json",
                                source_config={"timezone":"Europe/London","competition_scope":"adult_men_first_team"},
                                league_key="EPL")
    assert len(rows) == 1
    row = rows[0]
    assert row["home_team"] == "Arsenal"
    assert row["away_team"] == "Chelsea"
    assert row["source_record_id"] == "EPL:2026-12-30:Arsenal:Chelsea"
    assert row["is_adult_competition"] is True
    assert row["result_label"]["home_score"] == 2
    assert row["feature_scope"] == "outcome_label_only"
    assert "home_shots" not in row


def test_open_matchday_csv_normalizes_fixture_and_preserves_upstream_attribution():
    from app.services.source_adapters import parse_source_payload

    payload = b"date,time,home,away,source,ft_home,ft_away\\n2026-12-30,19:30,Arsenal,Chelsea,ESPN,2,1\\n"
    rows = parse_source_payload(payload, "text/csv", "csv",
                                source_config={"timezone":"Europe/London","competition_scope":"adult_men_first_team"},
                                league_key="EPL")
    assert len(rows) == 1
    assert rows[0]["home_team"] == "Arsenal"
    assert rows[0]["away_team"] == "Chelsea"
    assert rows[0]["_upstream_source"] == "ESPN"
    assert rows[0]["result_label"]["away_score"] == 1


def test_football_data_csv_parser_maps_date_teams_and_score_labels():
    from app.services.source_adapters import parse_source_payload

    payload = b"Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG\\n27/12/26,15:00,Arsenal,Chelsea,2,1,1,0\\n"
    source = {
        "timezone": "Europe/London", "competition_scope": "adult_men_first_team",
        "date_field": "Date", "time_field": "Time", "home_field": "HomeTeam",
        "away_field": "AwayTeam", "full_time_home_field": "FTHG",
        "full_time_away_field": "FTAG", "half_time_home_field": "HTHG",
        "half_time_away_field": "HTAG",
    }
    rows = parse_source_payload(payload, "text/csv", "csv", source_config=source, league_key="EPL")
    assert rows[0]["source_record_id"] == "EPL:27/12/26:Arsenal:Chelsea"
    assert rows[0]["result_label"]["home_score"] == 2
    assert rows[0]["result_label"]["half_away_score"] == 0
    assert rows[0]["is_adult_competition"] is True


def test_espn_scoreboard_parser_does_not_treat_scheduled_zeroes_as_final_scores():
    from app.services.source_adapters import parse_source_payload

    payload = b'{"events":[{"id":"e123","date":"2026-12-29T19:30Z","competitions":[{"status":{"type":{"completed":false,"name":"STATUS_SCHEDULED"}},"competitors":[{"homeAway":"home","score":"0","team":{"displayName":"Arsenal"}},{"homeAway":"away","score":"0","team":{"displayName":"Chelsea"}}]}]}]}'
    rows = parse_source_payload(payload, "application/json", "json",
                                source_config={"competition_scope":"adult_men_first_team","timezone":"Europe/London"},
                                league_key="EPL")
    assert rows[0]["source_record_id"] == "e123"
    assert rows[0]["match_status"] == "scheduled"
    assert rows[0]["result_label"]["home_score"] is None
    assert rows[0]["kickoff_utc"] == "2026-12-29T19:30:00+00:00"
