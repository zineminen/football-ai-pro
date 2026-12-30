from app.services.web_crawler import (
    CRAWLER_LEAGUES, FEATURE_DERIVATION_RECORD_STATUSES,
    _compact_derivation_payload, _parse_fd_csv, validate_record,
)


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
    from app.services.source_adapters import _default_public_registry, EXCLUDED_PUBLIC_CRAWLER_PROVIDER_MARKERS

    registry = _default_public_registry()
    assert {"EPL", "EFL_CHAMPIONSHIP", "LALIGA", "SERIE_A", "BUNDESLIGA",
            "LIGUE_1", "J_LEAGUE", "A_LEAGUE_MEN"} <= set(registry)
    providers = {item["provider"] for feeds in registry.values() for item in feeds}
    assert "open-matchday" in providers
    assert "openfootball" in providers
    assert "football-data.co.uk" not in providers
    assert "oddshistory" in providers
    assert "oddslike" in providers
    assert "espn" in providers
    for league in ("EPL", "EFL_CHAMPIONSHIP", "LALIGA", "SERIE_A", "BUNDESLIGA",
                   "LIGUE_1", "J_LEAGUE", "A_LEAGUE_MEN"):
        assert any(item["provider"] == "espn" for item in registry[league])
    assert not any(any(marker.replace("_", "").replace("-", "") in
                       item["provider"].replace("_", "").replace("-", "")
                       for marker in EXCLUDED_PUBLIC_CRAWLER_PROVIDER_MARKERS)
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

    payload = b"date,time,home,away,source,ft_home,ft_away\n2026-12-30,19:30,Arsenal,Chelsea,ESPN,2,1\n"
    rows = parse_source_payload(payload, "text/csv", "csv",
                                source_config={"timezone":"Europe/London","competition_scope":"adult_men_first_team"},
                                league_key="EPL")
    assert len(rows) == 1
    assert rows[0]["home_team"] == "Arsenal"
    assert rows[0]["away_team"] == "Chelsea"
    assert rows[0]["_upstream_source"] == "ESPN"
    assert rows[0]["result_label"]["away_score"] == 1


def test_football_data_source_is_not_registered_for_automatic_collection():
    from app.services.source_adapters import _default_public_registry

    registry = _default_public_registry()
    assert all(
        item["provider"] != "football-data.co.uk"
        for feeds in registry.values() for item in feeds
    )


def test_football_data_csv_parser_handles_cp1252_and_keeps_historical_labels_isolated():
    from app.services.source_adapters import parse_source_payload

    payload = (
        "Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG\n"
        "27/12/26,15:00,Atlético Madrid,Real Madrid,2,1,1,0\n"
    ).encode("cp1252")
    source = {
        "timezone": "Europe/Madrid", "competition_scope": "adult_men_first_team",
        "historical_only": True, "season_code": "2627",
        "date_field": "Date", "time_field": "Time", "home_field": "HomeTeam",
        "away_field": "AwayTeam", "full_time_home_field": "FTHG",
        "full_time_away_field": "FTAG", "half_time_home_field": "HTHG",
        "half_time_away_field": "HTAG",
    }
    rows = parse_source_payload(payload, "text/csv", "csv", source_config=source, league_key="LALIGA")
    assert len(rows) == 1
    assert rows[0]["home_team"] == "Atlético Madrid"
    assert rows[0]["historical_only"] is True
    assert rows[0]["result_label"]["home_score"] == 2
    assert rows[0]["result_label"]["half_away_score"] == 0


def test_football_data_csv_parser_maps_date_teams_and_score_labels():
    from app.services.source_adapters import parse_source_payload

    payload = b"Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG\n27/12/26,15:00,Arsenal,Chelsea,2,1,1,0\n"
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


def test_openfootball_world_text_feed_parses_historical_date_only_rows():
    from app.services.source_adapters import parse_source_payload

    payload = (
        b"= Australia | A-League 2024/25\n"
        b"  Fri Oct 18 2024\n"
        b"    19:35  Central Coast Mariners  v Melbourne Victory        0-0\n"
        b"  Sat Oct 19\n"
        b"           Auckland FC             v Brisbane Roar            2-0 (1-0)\n"
    )
    rows = parse_source_payload(payload, "text/plain", "footballtxt",
                                source_config={"timezone":"Australia/Sydney",
                                               "competition_scope":"adult_men_first_team",
                                               "historical_only":True,"season_code":"2024-25"},
                                league_key="A_LEAGUE_MEN")
    assert len(rows) == 2
    assert rows[0]["home_team"] == "Central Coast Mariners"
    assert rows[0]["result_label"]["home_score"] == 0
    assert rows[1]["match_date"] == "2024-10-19"
    assert rows[1]["historical_only"] is True
    assert rows[1]["kickoff_utc"] is None if "kickoff_utc" in rows[1] else True
    assert rows[1]["source_record_id"].startswith("A_LEAGUE_MEN:2024-25:")


def test_japan_historical_csv_accepts_date_without_invented_kickoff():
    from app.services.source_adapters import parse_source_payload

    payload = b"Season,Date,Home,Away,HG,AG,Res\n2026,21/12/26,Tokyo FC,Osaka FC,2,1,H\n"
    rows = parse_source_payload(payload, "text/csv", "csv",
                                source_config={"timezone":"Asia/Tokyo",
                                               "competition_scope":"adult_men_first_team",
                                               "historical_only":True,"season_field":"Season",
                                               "date_field":"Date","home_field":"Home","away_field":"Away",
                                               "full_time_home_field":"HG","full_time_away_field":"AG"},
                                league_key="J_LEAGUE")
    assert len(rows) == 1
    assert rows[0]["match_date"] == "21/12/26"
    assert rows[0]["historical_only"] is True
    assert rows[0]["result_label"]["home_score"] == 2



def test_cross_source_canonical_identity_deduplicates_same_fixture():
    from app.services.web_crawler import canonical_match_key

    first = {
        "home_team": "Arsenal FC", "away_team": "Chelsea",
        "kickoff_utc": "2026-12-30T19:30:00+00:00",
    }
    second = {
        "home_team": "Arsenal", "away_team": "Chelsea FC",
        "kickoff_utc": "2026-12-30T19:30:00Z",
        "source_record_id": "different-provider-event-id",
    }
    assert canonical_match_key("EPL", first) == canonical_match_key("EPL", second)


def test_cross_source_merge_fills_missing_fields_and_preserves_conflicts_once():
    from app.services.web_crawler import _merge_source_observation

    original = {"home_team": "Arsenal", "away_team": "Chelsea", "referee": None}
    incoming = {"home_team": "Arsenal FC", "away_team": "Chelsea", "referee": "Ref A"}
    merged = _merge_source_observation(
        original, incoming, "public-source-b", "https://example.org/match", "event-1"
    )
    assert merged["referee"] == "Ref A"
    assert merged["_field_conflicts"][0]["field"] == "home_team"
    assert len(merged["_source_observations"]) == 1
    repeated = _merge_source_observation(
        merged, incoming, "public-source-b", "https://example.org/match", "event-1"
    )
    assert len(repeated["_source_observations"]) == 1
    assert len(repeated["_field_conflicts"]) == 1



def test_twenty_block_manifest_matches_user_collection_contract():
    from app.services.data_catalog import DATA_BLOCKS

    assert len(DATA_BLOCKS) == 20
    assert DATA_BLOCKS["14_odds"]["name"] == "赔率数据"
    assert {"european_1x2_odds", "asian_handicap_odds", "opening_odds"} <= set(DATA_BLOCKS["14_odds"]["fields"])
    assert {"opening_line", "current_line", "water_movement", "odds_volatility"} <= set(DATA_BLOCKS["15_market_movement"]["fields"])
    assert DATA_BLOCKS["16_postmatch_team_stats"]["phase"] == "post"
    assert DATA_BLOCKS["17_postmatch_player_stats"]["phase"] == "post"
    assert DATA_BLOCKS["18_event_timeline"]["phase"] == "post"
    assert DATA_BLOCKS["19_shot_map"]["phase"] == "post"
    assert {"available_at", "pulled_at", "is_pre_kickoff", "quality_status",
            "source_name", "missing_rate", "update_status"} <= set(DATA_BLOCKS["20_data_quality"]["fields"])


def test_odds_snapshots_are_due_only_at_opening_or_requested_kickoff_windows():
    from datetime import datetime, timezone, timedelta
    from app.services.data_catalog import due_odds_snapshot

    now = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
    assert due_odds_snapshot(now + timedelta(minutes=1440), now) == "T-24H"
    assert due_odds_snapshot(now + timedelta(minutes=360), now) == "T-6H"
    assert due_odds_snapshot(now + timedelta(minutes=60), now) == "T-1H"
    assert due_odds_snapshot(now + timedelta(minutes=30), now) == "T-30M"
    assert due_odds_snapshot(now + timedelta(minutes=90), now) is None


def test_collection_plan_keeps_postmatch_labels_out_of_prematch_and_only_requests_missing_blocks():
    from datetime import datetime, timezone, timedelta
    from app.services.data_catalog import collection_plan

    now = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
    kickoff = now + timedelta(hours=5)
    from app.services.data_catalog import DATA_BLOCKS
    identity = {field: "present" for field in DATA_BLOCKS["02_team_identity"]["fields"]}
    identity["pulled_at"] = now.isoformat()
    plan = collection_plan(
        {"kickoff_utc": kickoff.isoformat(), "match_status": "scheduled"},
        {"02_team_identity": identity},
        now,
    )
    due = {item["block"] for item in plan["collection_plan"]}
    assert "16_postmatch_team_stats" not in due
    assert "17_postmatch_player_stats" not in due
    assert "18_event_timeline" not in due
    assert "19_shot_map" not in due
    assert "02_team_identity" not in due



def test_public_european_and_asian_odds_are_no_vig_normalized():
    from app.services.odds_math import validate_market_snapshot

    european = validate_market_snapshot(
        "european_1x2", None, {"home": 2.0, "draw": 3.5, "away": 4.0}, True
    )
    assert abs(sum(european["no_vig_probabilities"].values()) - 1.0) < 1e-9
    assert european["overround"] > 0
    asian = validate_market_snapshot(
        "asian_handicap", "-0.5", {"home": 1.91, "away": 1.95}, True
    )
    assert abs(sum(asian["no_vig_probabilities"].values()) - 1.0) < 1e-9


def test_odds_snapshot_stage_requires_source_confirmed_opening_or_t_minus_window():
    from datetime import datetime, timezone, timedelta
    from app.services.odds_math import classify_snapshot_stage

    kickoff = datetime(2026, 12, 29, 15, 0, tzinfo=timezone.utc)
    assert classify_snapshot_stage(kickoff, kickoff - timedelta(days=1)) == "T-24H"
    assert classify_snapshot_stage(kickoff, kickoff - timedelta(hours=6)) == "T-6H"
    assert classify_snapshot_stage(kickoff, kickoff - timedelta(hours=1)) == "T-1H"
    assert classify_snapshot_stage(kickoff, kickoff - timedelta(minutes=30)) == "T-30M"
    assert classify_snapshot_stage(kickoff, kickoff - timedelta(hours=2)) == "latest_pre_match"
    assert classify_snapshot_stage(kickoff, kickoff - timedelta(days=2), source_marks_opening=True) == "opening"
    assert classify_snapshot_stage(kickoff, kickoff + timedelta(minutes=1)) is None


def test_post_kickoff_odds_cannot_be_stored_as_prematch_input():
    import pytest
    from app.services.odds_math import validate_market_snapshot

    with pytest.raises(ValueError):
        validate_market_snapshot("european_1x2", None,
                                 {"home": 2.0, "draw": 3.0, "away": 4.0}, False)



def test_public_odds_quotes_are_parsed_only_when_source_mapping_is_explicit():
    from app.services.source_adapters import parse_source_payload

    payload = (
        b'{"events":[{"id":"event-1","date":"2026-12-30T19:30:00Z","team1":"Arsenal","team2":"Chelsea",'
        b'"odds":[{"bookmaker":"Book A","market_type":"european_1x2",'
        b'"decimal_odds":{"home":2.0,"draw":3.5,"away":4.0},"is_opening":true},'
        b'{"bookmaker":"Book B","market_type":"asian_handicap","handicap_line":"-0.5",'
        b'"decimal_odds":{"home":1.91,"away":1.95}}]}]}'
    )
    rows = parse_source_payload(
        payload, "application/json", "json",
        source_config={
            "timezone": "Europe/London",
            "competition_scope": "adult_men_first_team",
            "odds_field": "odds",
            "data_categories": ["14_odds", "15_market_movement"],
        },
        league_key="EPL",
    )
    assert len(rows) == 1
    assert rows[0]["_data_categories"] == ["14_odds", "15_market_movement"]
    assert len(rows[0]["_odds_quotes"]) == 2
    assert rows[0]["_odds_quotes"][0]["source_marks_opening"] is True
    assert rows[0]["_odds_quotes"][1]["handicap_line"] == "-0.5"


def test_source_refresh_configuration_has_category_scope_and_long_refresh_for_history():
    from app.services.source_adapters import _default_public_registry

    registry = _default_public_registry()
    epl_sources = {item["name"]: item for item in registry["EPL"]}
    assert "01_match_basics" in epl_sources["ESPN"]["data_categories"]
    assert epl_sources["ESPN"]["refresh_interval_minutes"] == 15
    assert "football-data.co.uk" not in epl_sources
    assert epl_sources["ESPN historical match details"]["summary_enrichment"] is True
    assert "calendar_year" in epl_sources["ESPN historical match details"]["url"]
    assert "17_postmatch_player_stats" in epl_sources["ESPN historical match details"]["data_categories"]
    assert epl_sources["OddsLike historical odds"]["refresh_interval_minutes"] == 720
    assert "14_odds" in epl_sources["OddsLike historical odds"]["data_categories"]
    j1_sources = {item["name"]: item for item in registry["J_LEAGUE"]}
    assert "openfootball-world-japan" in j1_sources
    assert len({item["provider"] for item in registry["J_LEAGUE"]}) >= 3



def test_block_projection_and_source_capability_gap_selection():
    from datetime import datetime, timezone
    from app.services.data_catalog import build_block_payloads, source_category_gaps

    row = {
        "match_id": "epl-1", "competition": "English Premier League",
        "home_team": "Arsenal", "away_team": "Chelsea",
        "kickoff_utc": "2026-12-30T19:30:00+00:00",
        "match_status": "scheduled",
    }
    blocks = build_block_payloads(row, "ESPN", datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc))
    row["_block_payloads"] = blocks
    source = {
        "data_categories": ["01_match_basics", "02_team_identity", "05_result_labels"],
        "provided_fields": {
            "01_match_basics": ["match_id", "competition_name", "kickoff_utc", "match_status"],
            "02_team_identity": ["home_team_name_en", "away_team_name_en"],
            "05_result_labels": ["full_time_score", "half_time_score"],
        },
    }
    gaps = source_category_gaps(row, source)
    assert not any(item["block"] in {"01_match_basics", "02_team_identity"} for item in gaps)
    assert not any(item["block"] == "05_result_labels" for item in gaps)


def test_postmatch_source_categories_are_not_requested_before_final_whistle():
    from app.services.data_catalog import source_category_gaps

    source = {
        "data_categories": ["05_result_labels"],
        "provided_fields": {"05_result_labels": ["full_time_score", "half_time_score"]},
    }
    row = {"match_status": "scheduled", "_block_payloads": {"05_result_labels": {}}}
    assert source_category_gaps(row, source) == []


def test_oddshistory_upcoming_table_parses_opening_and_live_european_asian_odds():
    from datetime import datetime, timezone, timedelta
    from zoneinfo import ZoneInfo
    from app.services.source_adapters import parse_source_payload

    kickoff = datetime.now(ZoneInfo("Europe/London")) + timedelta(hours=2)
    kickoff_text = kickoff.strftime("%a %d %b %H:%M")
    html = f"""
    <table>
      <tr><th>Kick-off (UK)</th><th>Match</th><th>Asian handicap (home)</th><th>Over/Under</th><th>1X2 (H D A)</th></tr>
      <tr><td>{kickoff_text}</td><td>Arsenal v Chelsea</td>
      <td>+0.25 1.900/1.950 → 0 2.000/1.850</td>
      <td>2.5 1.900/1.950 → 2.5 1.920/1.930</td>
      <td>2.100 3.400 3.600 → 2.000 3.500 3.900</td></tr>
    </table>
    """.encode()
    rows = parse_source_payload(
        html, "text/html", "oddshistory_html",
        source_config={"timezone": "Europe/London", "published_refresh_interval_minutes": 10},
        league_key="EPL",
    )
    assert len(rows) == 1
    assert rows[0]["home_team"] == "Arsenal"
    assert rows[0]["away_team"] == "Chelsea"
    quotes = rows[0]["_odds_quotes"]
    assert len(quotes) == 4
    assert quotes[0]["market_type"] == "asian_handicap"
    assert quotes[0]["source_marks_opening"] is True
    assert quotes[1]["handicap_line"] == "0"
    assert quotes[2]["market_type"] == "european_1x2"
    assert quotes[3]["decimal_odds"]["draw"] == "3.500"
    assert quotes[1]["raw"]["source_page_refresh_interval_minutes"] == 10
    assert quotes[1]["raw"]["freshness_basis"] == "published_page_refresh_cadence"


def test_odds_quotes_project_into_20_block_odds_and_movement_categories():
    from datetime import datetime, timezone
    from app.services.data_catalog import build_block_payloads

    row = {
        "home_team": "Arsenal", "away_team": "Chelsea",
        "kickoff_utc": "2026-12-30T19:30:00+00:00",
        "_odds_quotes": [
            {"bookmaker": "Pinnacle", "market_type": "european_1x2",
             "decimal_odds": {"home": "2.1", "draw": "3.4", "away": "3.6"},
             "source_marks_opening": True},
            {"bookmaker": "Pinnacle", "market_type": "european_1x2",
             "decimal_odds": {"home": "2.0", "draw": "3.5", "away": "3.9"},
             "source_marks_opening": False},
            {"bookmaker": "Pinnacle", "market_type": "asian_handicap",
             "handicap_line": "+0.25", "decimal_odds": {"home": "1.9", "away": "1.95"},
             "source_marks_opening": True},
            {"bookmaker": "Pinnacle", "market_type": "asian_handicap",
             "handicap_line": "0", "decimal_odds": {"home": "2.0", "away": "1.85"},
             "source_marks_opening": False},
        ],
    }
    blocks = build_block_payloads(row, "Odds History Pinnacle",
                                  datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc))
    assert blocks["14_odds"]["european_1x2_odds"][0]["decimal_odds"]["draw"] == "3.5"
    assert blocks["14_odds"]["asian_handicap_odds"][0]["line"] == "0"
    assert blocks["15_market_movement"]["opening_line"] == ["+0.25"]
    assert blocks["15_market_movement"]["current_line"] == ["0"]


def test_espn_event_feed_extracts_venue_and_referee_when_published():
    import json
    from app.services.source_adapters import parse_source_payload

    payload = json.dumps({
        "events": [{
            "id": "espn-event-venue-ref",
            "date": "2026-12-30T19:30:00Z",
            "competitions": [{
                "competitors": [
                    {"homeAway": "home", "team": {"displayName": "Arsenal"}},
                    {"homeAway": "away", "team": {"displayName": "Chelsea"}},
                ],
                "venue": {
                    "fullName": "Emirates Stadium",
                    "address": {"city": "London", "country": "England"},
                    "capacity": 60704,
                },
                "officials": [{
                    "id": 987, "fullName": "Referee Example",
                    "position": "Referee", "country": {"name": "England"},
                }],
            }],
        }],
    }).encode()
    rows = parse_source_payload(
        payload, "application/json", "json",
        source_config={
            "timezone": "Europe/London",
            "competition_scope": "adult_men_first_team",
        },
        league_key="EPL",
    )
    assert len(rows) == 1
    assert rows[0]["venue_name"] == "Emirates Stadium"
    assert rows[0]["venue_city"] == "London"
    assert rows[0]["venue_capacity"] == 60704
    assert rows[0]["referee_name"] == "Referee Example"
    assert rows[0]["referee_country"] == "England"


def test_open_matchday_odds_csv_preserves_multiple_bookmakers_and_opening_prices():
    from app.services.source_adapters import parse_source_payload

    payload = "\n".join([
        "match_id,event_id,bookmaker,home,draw,away,home_open,draw_open,away_open",
        "m1,e1,Book A,2.0,3.5,4.0,2.1,3.4,4.1",
        "m1,e1,Book B,2.05,3.4,3.9,2.0,3.6,4.2",
    ]).encode("utf-8")
    rows = parse_source_payload(payload, "text/csv", "csv",
                                source_config={"record_kind": "odds_1x2"}, league_key="EPL")
    assert len(rows) == 1
    quotes = rows[0]["_odds_quotes"]
    assert len(quotes) == 4
    assert {quote["bookmaker"] for quote in quotes} == {"Book A", "Book B"}
    assert sum(quote["source_marks_opening"] is True for quote in quotes) == 2
    assert sum(quote["source_marks_opening"] is False for quote in quotes) == 2


def test_open_matchday_market_csv_groups_bookmaker_market_and_handicap_line():
    from app.services.source_adapters import parse_source_payload

    payload = "\n".join([
        "match_id,event_id,bookmaker,market,scope,line,selection,selection_index,odds,odds_open",
        "m1,e1,Book A,asian_handicap,full_time,-0.5,home,0,1.91,1.95",
        "m1,e1,Book A,asian_handicap,full_time,-0.5,away,1,1.95,1.91",
        "m1,e1,Book A,over_under,full_time,2.5,over,0,1.88,1.92",
        "m1,e1,Book A,over_under,full_time,2.5,under,1,1.98,1.90",
        "m1,e1,Book A,correct_score,full_time,,1-0,0,8.0,8.0",
    ]).encode("utf-8")
    rows = parse_source_payload(payload, "text/csv", "csv",
                                source_config={"record_kind": "odds_markets"}, league_key="EPL")
    assert len(rows) == 1
    quotes = rows[0]["_odds_quotes"]
    assert len(quotes) == 4
    assert {quote["market_type"] for quote in quotes} == {"asian_handicap", "over_under"}
    assert "_market_quotes" not in rows[0]
    assert {quote["raw"]["market"] for quote in quotes} == {"asian_handicap", "over_under"}
    assert {quote["raw"]["price_role"] for quote in quotes} == {"opening", "current"}
    for market in ("asian_handicap", "over_under"):
        market_quotes = [quote for quote in quotes if quote["market_type"] == market]
        assert len(market_quotes) == 2
        assert {quote["source_marks_opening"] for quote in market_quotes} == {True, False}


def test_sportmonks_fixture_parser_maps_bookmakers_venue_referee_events_and_shots():
    import json
    from datetime import datetime, timedelta, timezone
    from app.services.source_adapters import parse_source_payload

    now = datetime.now(timezone.utc)
    kickoff = now - timedelta(days=1)
    stamp = (kickoff - timedelta(minutes=30)).isoformat()
    lineups = (
        [{"player_id": n, "participant_id": 1, "player": {"data": {"id": n, "name": f"Home Player {n}"}},
          "type": {"data": {"name": "Starting XI"}}, "formation_field": f"1:{n}"} for n in range(1, 12)]
        + [{"player_id": n + 100, "participant_id": 2, "player": {"data": {"id": n + 100, "name": f"Away Player {n}"}},
           "type": {"data": {"name": "Starting XI"}}, "formation_field": f"1:{n}"} for n in range(1, 12)]
    )
    odds = []
    for market_id, market_name, labels, line_field, line_value in [
        (1, "3 Way Result", [("Home", 2.0), ("Draw", 3.5), ("Away", 4.0)], None, None),
        (6, "Asian Handicap", [("Home", 1.91), ("Away", 1.95)], "handicap", "-0.5"),
        (80, "Over/Under", [("Over", 1.88), ("Under", 1.98)], "total", "2.5"),
    ]:
        for label, price in labels:
            item = {"market_id": market_id, "market": {"data": {"id": market_id, "name": market_name}},
                    "bookmaker": {"data": {"id": 7, "name": "Bookmaker A"}}, "label": label,
                    "dp3": price, "latest_bookmaker_update": stamp}
            if line_field:
                item[line_field] = line_value
            odds.append(item)
    fixture = {
        "id": 9001, "starting_at_timestamp": int(kickoff.timestamp()),
        "league": {"data": {"id": 8, "name": "Premier League"}}, "state": {"data": {"id": 5, "name": "FT"}},
        "participants": {"data": [{"id": 1, "name": "Home FC", "meta": {"location": "home"}},
                                   {"id": 2, "name": "Away FC", "meta": {"location": "away"}}]},
        "odds": {"data": odds}, "lineups": {"data": lineups},
        "venue": {"data": {"id": 5, "name": "Test Stadium", "city_name": "London", "capacity": 60000,
                           "country": {"data": {"name": "England"}}}},
        "referees": {"data": [{"type": {"data": {"name": "Referee"}},
                              "referee": {"data": {"id": 99, "name": "Referee A",
                                                  "country": {"data": {"name": "England"}}}}}]},
        "statistics": {"data": [{"participant_id": 1, "type": {"data": {"name": "Ball Possession"}}, "data": {"value": 54}},
                                {"participant_id": 2, "type": {"data": {"name": "Ball Possession"}}, "data": {"value": 46}}]},
        "events": {"data": [{"minute": 25, "participant_id": 1, "type": {"data": {"name": "Goal"}},
                            "player": {"data": {"name": "Scorer"}}}]},
        "ballCoordinates": {"data": [{"x": 50, "y": 20, "is_goal": True, "xg": 0.31, "body_part": "right foot"}]},
        "scores": {"data": [{"participant_id": 1, "description": "CURRENT", "score": {"goals": 1}},
                            {"participant_id": 2, "description": "CURRENT", "score": {"goals": 0}}]},
    }
    payload = json.dumps({"data": [fixture]}).encode("utf-8")
    rows = parse_source_payload(payload, "application/json", "json",
                                source_config={"record_kind": "sportmonks_fixture_odds",
                                               "league_name": "Premier League", "league_aliases": ["Premier League"]},
                                league_key="EPL")
    assert len(rows) == 1
    row = rows[0]
    assert row["venue_name"] == "Test Stadium"
    assert row["referee_name"] == "Referee A"
    assert row["lineup_confirmed"] is True
    assert len(row["_odds_quotes"]) == 3
    assert {q["market_type"] for q in row["_odds_quotes"]} == {"european_1x2", "asian_handicap", "over_under"}
    assert row["postmatch_team_stats"]["possession"] == {"home": 54.0, "away": 46.0}
    assert row["goal_events"][0]["type"] == "Goal"
    assert not row.get("shot_map")


def test_understat_parser_maps_only_completed_mens_match_shots():
    import json
    from app.services.source_adapters import parse_source_payload

    record = {
        "match_meta": {"id": 777, "datetime": "2026-12-20 14:00:00", "isResult": True,
                       "h": {"id": "1", "title": "Home FC"}, "a": {"id": "2", "title": "Away FC"},
                       "goals": {"h": "2", "a": "1"}},
        "league_teams": {},
        "match_data": {"shots": {
            "h": [{"X": "0.8", "Y": "0.4", "xG": "0.31", "result": "Goal", "shotType": "RightFoot",
                   "situation": "OpenPlay", "player": "Home Striker", "player_assisted": "Home Midfielder",
                   "endX": "0.95", "endY": "0.5", "minute": "42"}],
            "a": [{"X": "0.2", "Y": "0.6", "xG": "0.05", "result": "BlockedShot", "shotType": "Head",
                   "situation": "FromCorner", "player": "Away Defender", "player_assisted": None, "minute": "70"}],
        }},
    }
    rows = parse_source_payload(json.dumps([record]).encode("utf-8"), "application/json", "json",
                                source_config={"record_kind": "understat_shot_map", "league_name": "Premier League",
                                               "data_categories": ["19_shot_map"]}, league_key="EPL")
    assert len(rows) == 1
    row = rows[0]
    assert row["historical_only"] is True
    assert row["match_status"] == "finished"
    assert row["result_label"] == {"home_score": 2, "away_score": 1}
    assert len(row["shot_map"]) == 2
    assert row["shot_map"][0]["shot_location"] == {"x": 0.8, "y": 0.4}
    assert row["shot_map"][0]["shot_scored"] is True
    assert row["shot_map"][0]["goal_location"] == {"x": 0.95, "y": 0.5}
    assert row["shot_map"][1]["shot_blocked"] is True

def test_sportmonks_expected_lineups_are_not_marked_as_confirmed():
    import json
    from datetime import datetime, timedelta, timezone
    from app.services.source_adapters import parse_source_payload

    kickoff = datetime.now(timezone.utc) + timedelta(days=2)
    expected = [{"participant_id": 1, "player": {"data": {"name": "Expected Home"}}},
                {"participant_id": 2, "player": {"data": {"name": "Expected Away"}}}]
    fixture = {
        "id": 9002, "starting_at_timestamp": int(kickoff.timestamp()),
        "league": {"data": {"id": 8, "name": "Premier League"}},
        "participants": {"data": [{"id": 1, "name": "Home FC", "meta": {"location": "home"}},
                                   {"id": 2, "name": "Away FC", "meta": {"location": "away"}}]},
        "expectedLineups": {"data": expected},
    }
    rows = parse_source_payload(json.dumps({"data": [fixture]}).encode("utf-8"), "application/json", "json",
                                source_config={"record_kind": "sportmonks_fixture_odds",
                                               "league_name": "Premier League", "league_aliases": ["Premier League"]},
                                league_key="EPL")
    assert len(rows) == 1
    assert rows[0]["lineup_confirmed"] is False
    assert rows[0]["expected_lineup_status"] == "provider_expected_not_official"
    assert len(rows[0]["expected_starting_xi"]) == 2
    assert "starting_xi" not in rows[0]

def test_generic_market_validator_accepts_totals_and_btts_with_market_lines():
    from app.services.odds_math import validate_market_snapshot

    totals = validate_market_snapshot("over_under", "2.5", {"over": 1.9, "under": 1.95}, True)
    btts = validate_market_snapshot("both_teams_to_score", None, {"yes": 1.8, "no": 2.0}, True)
    assert abs(sum(totals["no_vig_probabilities"].values()) - 1.0) < 1e-9
    assert abs(sum(btts["no_vig_probabilities"].values()) - 1.0) < 1e-9

def test_historical_postmatch_blocks_use_match_date_for_time_validity():
    from app.services.web_crawler import audit_data_blocks

    payload = {
        "home_team": "Arsenal", "away_team": "Chelsea", "match_date": "2026-12-20",
        "canonical_match_key": "EPL:2026-12-20:arsenal:chelsea",
        "observed_at": "2026-12-29T12:00:00+00:00",
    }
    audit = audit_data_blocks(payload, {"16_postmatch_team_stats": {"shots": {"home": 10, "away": 8}}},
                              [{"provider": "open-matchday", "data_categories": ["16_postmatch_team_stats"]}])
    assert audit["16_postmatch_team_stats"]["time_valid"] is True
    assert audit["16_postmatch_team_stats"]["data_origin"] == "source_observed"


def test_derived_block_provenance_is_exposed_in_block_payloads():
    from datetime import datetime, timezone
    from app.services.data_catalog import build_block_payloads

    row = {
        "home_team": "Arsenal", "away_team": "Chelsea", "match_date": "2026-12-30",
        "derived_team_form": {"last5_results": {"home": ["W", "D", "W"]}},
        "derived_as_of_match_date": "2026-12-30",
    }
    blocks = build_block_payloads(row, "derived_test", datetime(2026, 12, 29, tzinfo=timezone.utc))
    assert blocks["06_team_form"]["_data_origin"] == "derived"
    assert blocks["06_team_form"]["_derived_as_of_match_date"] == "2026-12-30"



def test_fixture_match_date_uses_each_leagues_local_timezone():
    from datetime import datetime, timezone
    from app.services.web_crawler import _league_local_match_date

    # The same UTC instant falls on the next calendar day in Tokyo and Sydney.
    kickoff = datetime(2027, 1, 1, 16, 30, tzinfo=timezone.utc)
    assert _league_local_match_date("J_LEAGUE", kickoff) == "2027-01-02"
    assert _league_local_match_date("A_LEAGUE_MEN", kickoff) == "2027-01-02"
    assert _league_local_match_date("EPL", kickoff) == "2027-01-01"


def test_odds_feeds_from_same_upstream_do_not_count_as_independent_fixture_sources():
    from app.services.web_crawler import FIXTURE_IDENTITY_SOURCE_ALLOWLIST

    assert "open-matchday" in FIXTURE_IDENTITY_SOURCE_ALLOWLIST
    assert "open-matchday-odds-fixtures" not in FIXTURE_IDENTITY_SOURCE_ALLOWLIST
    assert "ESPN" in FIXTURE_IDENTITY_SOURCE_ALLOWLIST
    assert "openfootball" in FIXTURE_IDENTITY_SOURCE_ALLOWLIST


def test_legacy_day_first_dates_are_normalized_before_form_derivation():
    from app.services.web_crawler import _date_key, derive_pre_match_features

    assert _date_key("20/12/2025") == "2025-12-20"
    assert _date_key("2025/12/20") == "2025-12-20"
    assert _date_key("not-a-date") is None

    derived = derive_pre_match_features(
        {
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "is_adult_competition": True,
            "match_date": "2026-01-01",
            "kickoff_utc": "2026-01-01T15:00:00+00:00",
            "match_status": "scheduled",
        },
        [
            {
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "match_date": "20/12/2025",
                "match_status": "finished",
                "result_label": {"home_score": 2, "away_score": 1},
            }
        ],
    )
    assert isinstance(derived, dict)


def test_canonical_fixture_identity_normalizes_day_first_dates():
    from app.services.web_crawler import canonical_match_key

    assert canonical_match_key(
        "EPL",
        {"home_team": "Arsenal", "away_team": "Chelsea", "match_date": "20/12/2025"},
    ) == "EPL:2025-12-20:arsenal:chelsea"


def test_openfootball_identity_date_is_quarantined_without_inventing_kickoff():
    import json
    from app.services.source_adapters import parse_source_payload
    from app.services.web_crawler import validate_record

    payload = json.dumps({"matches": [{
        "date": "2026-12-30", "time": "20:00",
        "team1": "Arsenal FC", "team2": "Chelsea FC",
    }]}).encode()
    rows = parse_source_payload(
        payload, "application/json", "json",
        source_config={
            "identity_only_date": True,
            "competition_scope": "adult_men_first_team",
            "timezone": "Europe/London",
        },
        league_key="EPL",
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["match_date"] == "2026-12-30"
    assert row["identity_only_date"] is True
    assert row["source_time_raw"] == "20:00"
    assert row["source_timezone_status"] == "unknown_not_used_for_kickoff"
    assert "kickoff_utc" not in row
    _, reasons = validate_record(
        "EPL", row, "https://raw.githubusercontent.com/openfootball/football.json/test.json", "openfootball"
    )
    assert "missing_kickoff_utc" not in reasons
    assert "missing_match_date" not in reasons


def test_fixture_promotion_requires_two_agreeing_kickoff_sources_and_rejects_conflicts():
    from app.services.web_crawler import _fixture_identity_evidence

    kickoff = "2026-12-29T19:00:00+00:00"
    base_observations = [
        {
            "source": "open-matchday",
            "field_values": {
                "home_team": "Wrexham", "away_team": "Blackburn Rovers",
                "match_date": "2026-12-29", "kickoff_utc": kickoff,
                "match_status": "scheduled", "is_adult_competition": True,
            },
        },
        {
            "source": "openfootball",
            "field_values": {
                "home_team": "Wrexham AFC", "away_team": "Blackburn Rovers FC",
                "match_date": "2026-12-29", "match_status": "scheduled",
                "is_adult_competition": True, "identity_only_date": True,
                "source_time_raw": "18:00",
                "source_timezone_status": "unknown_not_used_for_kickoff",
            },
        },
    ]
    payload = {
        "home_team": "Wrexham",
        "away_team": "Blackburn Rovers",
        "match_date": "2026-12-29",
        # Legacy base payload still carries a stale one-hour-offset kickoff.
        "kickoff_utc": "2026-12-29T20:00:00+00:00",
        "match_status": "scheduled",
        "is_adult_competition": True,
        "_source_observations": base_observations,
    }
    # A date-only corroborator does not make a single-source kickoff safe.
    assert _fixture_identity_evidence(
        "EPL", payload, "open-matchday", "EPL:2026-12-29:wrexham:blackburnrovers"
    ) is None

    confirmed = dict(payload)
    confirmed["_field_conflicts"] = [
        {
            "field": "kickoff_utc", "incoming_source": "openfootball",
            "incoming_value": "2026-12-29T20:00:00+00:00",
        },
    ]  # stale conflict from the old parser must not turn date-only into kickoff evidence
    confirmed["_source_observations"] = [
        {"source": "open-matchday", "field_values": {}},  # legacy observation without field values
        *base_observations,
        {
            "source": "ESPN",
            "field_values": {
                "home_team": "Wrexham", "away_team": "Blackburn Rovers",
                "match_date": "2026-12-29", "kickoff_utc": kickoff,
                "match_status": "scheduled", "is_adult_competition": True,
            },
        },
    ]
    evidence = _fixture_identity_evidence(
        "EPL", confirmed, "open-matchday", "EPL:2026-12-29:wrexham:blackburnrovers"
    )
    assert evidence is not None
    assert evidence["identity_sources"] == {"open-matchday", "openfootball", "ESPN"}
    assert evidence["kickoff_sources"] == {"open-matchday", "ESPN"}
    assert "openfootball" not in evidence["kickoff_sources"]
    assert evidence["kickoff_verification"] == "multi_source_within_5m_tolerance"
    assert len(evidence["kickoff_source_times"]) == 2

    duplicate_only = dict(payload)
    duplicate_only["_source_observations"] = [
        base_observations[0],
        {**base_observations[0], "source_record_id": "duplicate-feed"},
    ]
    assert _fixture_identity_evidence(
        "EPL", duplicate_only, "open-matchday", "EPL:2026-12-29:wrexham:blackburnrovers"
    ) is None

    conflicting = dict(confirmed)
    conflicting["_source_observations"] = [
        *base_observations,
        {
            "source": "ESPN",
            "field_values": {
                "home_team": "Wrexham", "away_team": "Blackburn Rovers",
                "match_date": "2026-12-29", "kickoff_utc": "2026-12-29T18:00:00+00:00",
                "match_status": "scheduled", "is_adult_competition": True,
            },
        },
    ]
    assert _fixture_identity_evidence(
        "EPL", conflicting, "open-matchday", "EPL:2026-12-29:wrexham:blackburnrovers"
    ) is None

    within_tolerance = dict(confirmed)
    within_tolerance["_source_observations"] = [
        base_observations[0],
        {
            "source": "ESPN",
            "field_values": {
                "home_team": "Wrexham", "away_team": "Blackburn Rovers",
                "match_date": "2026-12-29", "kickoff_utc": "2026-12-29T19:04:00+00:00",
                "match_status": "scheduled", "is_adult_competition": True,
            },
        },
        base_observations[1],
    ]
    tolerance_evidence = _fixture_identity_evidence(
        "EPL", within_tolerance, "open-matchday", "EPL:2026-12-29:wrexham:blackburnrovers"
    )
    assert tolerance_evidence is not None
    assert tolerance_evidence["kickoff_sources"] == {"open-matchday", "ESPN"}

    outside_tolerance = dict(confirmed)
    outside_tolerance["_source_observations"] = [
        base_observations[0],
        {
            "source": "ESPN",
            "field_values": {
                "home_team": "Wrexham", "away_team": "Blackburn Rovers",
                "match_date": "2026-12-29", "kickoff_utc": "2026-12-29T19:06:00+00:00",
                "match_status": "scheduled", "is_adult_competition": True,
            },
        },
        base_observations[1],
    ]
    assert _fixture_identity_evidence(
        "EPL", outside_tolerance, "open-matchday", "EPL:2026-12-29:wrexham:blackburnrovers"
    ) is None


def test_fixture_identity_then_public_website_odds_precede_provider_apis():
    from app.services.web_crawler import _prioritize_fixture_identity_sources

    sources = [
        {"name": "SportMonks odds and match detail", "provider": "sportmonks", "data_categories": ["14_odds"]},
        {"name": "open-matchday-odds-markets", "provider": "open-matchday", "data_categories": ["14_odds"]},
        {"name": "ESPN", "provider": "espn"},
        {"name": "openfootball", "provider": "openfootball"},
        {"name": "open-matchday", "provider": "open-matchday"},
        {"name": "Odds History Pinnacle", "provider": "oddshistory", "data_categories": ["14_odds"]},
        {"name": "Understat shot locations", "provider": "understat"},
    ]
    ordered = _prioritize_fixture_identity_sources(sources)
    names = [item["name"] for item in ordered]
    assert names[:4] == ["open-matchday", "openfootball", "ESPN", "Odds History Pinnacle"]
    assert names[4:6] == ["open-matchday-odds-markets", "Understat shot locations"]
    assert names[-1] == "SportMonks odds and match detail"


def test_open_matchday_sources_follow_documented_daily_refresh_cadence():
    from app.services.source_adapters import load_source_registry

    registry = load_source_registry()
    for league in ("EPL", "EFL_CHAMPIONSHIP"):
        fixture_source = next(item for item in registry[league] if item["name"] == "open-matchday")
        results_source = next(item for item in registry[league] if item["name"] == "open-matchday-results")
        odds_markets_source = next(item for item in registry[league] if item["name"] == "open-matchday-odds-markets")
        assert fixture_source["refresh_interval_minutes"] == 1440
        assert results_source["refresh_interval_minutes"] == 1440
        assert odds_markets_source["refresh_interval_minutes"] == 1440
        assert fixture_source["timezone"] == "Etc/GMT-1"
        assert results_source["timezone"] == "Etc/GMT-1"


def test_open_matchday_fixed_utc_plus_one_kickoff_is_normalized_to_utc():
    from app.services.source_adapters import parse_source_payload

    payload = b"gw,date,time,home,away\n18,2026-12-30,20:30,Man Utd,Sunderland\n"
    rows = parse_source_payload(
        payload, "text/csv", "csv",
        source_config={
            "timezone": "Etc/GMT-1",
            "competition_scope": "adult_men_first_team",
        },
        league_key="EPL",
    )
    assert len(rows) == 1
    assert rows[0]["kickoff_utc"] == "2026-12-30T19:30:00+00:00"


def test_english_league_aliases_produce_the_same_cross_source_match_key():
    from app.services.web_crawler import canonical_match_key, _identity_team, _merge_source_observation

    assert _identity_team("Man Utd", "EPL") == _identity_team("Manchester United FC", "EPL")
    assert _identity_team("Nott'm Forest", "EPL") == _identity_team("Nottingham Forest FC", "EPL")
    assert _identity_team("Coventry", "EPL") == _identity_team("Coventry City", "EPL")
    assert _identity_team("Spurs", "EPL") == _identity_team("Tottenham Hotspur", "EPL")

    open_matchday = {
        "home_team": "Man Utd", "away_team": "Sunderland",
        "match_date": "2026-12-30",
    }
    openfootball = {
        "home_team": "Manchester United FC", "away_team": "Sunderland",
        "match_date": "2026-12-30",
    }
    assert canonical_match_key("EPL", open_matchday) == canonical_match_key("EPL", openfootball)

    merged = _merge_source_observation(
        openfootball, open_matchday, "open-matchday", "https://example.com/fixtures.csv",
        "fixture-1", "EPL",
    )
    assert not any(conflict.get("field") == "home_team" for conflict in merged.get("_field_conflicts", []))


def test_openfootball_identity_only_feed_skips_finished_history_rows():
    import json
    from app.services.source_adapters import parse_source_payload

    payload = json.dumps({
        "name": "EFL Championship",
        "matches": [
            {
                "date": "2026-12-28", "team1": "Manchester United FC",
                "team2": "Sunderland", "score": {"ft": [2, 0]},
            },
            {
                "date": "2026-12-30", "team1": "Man Utd",
                "team2": "Sunderland", "score": {"ft": [None, None]},
            },
        ],
    }).encode()
    rows = parse_source_payload(
        payload, "application/json", "json",
        source_config={
            "identity_only_date": True,
            "competition_scope": "adult_men_first_team",
        },
        league_key="EPL",
    )
    assert len(rows) == 1
    assert rows[0]["match_status"] == "scheduled"
    assert rows[0]["identity_only_date"] is True
    assert "kickoff_utc" not in rows[0]


def test_training_promoted_matches_remain_available_for_lagged_feature_derivation():
    assert "quarantined" in FEATURE_DERIVATION_RECORD_STATUSES
    assert "review_accepted" in FEATURE_DERIVATION_RECORD_STATUSES
    assert "training_promoted" in FEATURE_DERIVATION_RECORD_STATUSES
    assert "rejected" not in FEATURE_DERIVATION_RECORD_STATUSES

def test_render_collection_scheduler_covers_all_eight_active_leagues():
    # Parse the source instead of importing app.main (which initializes the DB).
    import ast
    from pathlib import Path

    source = Path("app/main.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    assignment = next(
        node for node in module.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "COLLECTION_LEAGUES"
                for target in node.targets)
    )
    leagues = ast.literal_eval(assignment.value)
    assert leagues == (
        "EPL", "EFL_CHAMPIONSHIP", "LALIGA", "SERIE_A",
        "BUNDESLIGA", "LIGUE_1", "J_LEAGUE", "A_LEAGUE_MEN",
    )


def test_compact_derivation_history_drops_old_player_and_team_stats_but_keeps_result():
    payload = {
        "match_date": "2024-01-01",
        "kickoff_utc": "2024-01-01T15:00:00+00:00",
        "match_status": "finished",
        "home_team": "A", "away_team": "B",
        "result_label": {"home_score": 2, "away_score": 1},
        "postmatch_team_stats": {"shots": {"home": 10, "away": 5}},
        "postmatch_player_stats": [{"name": "Player", "minutes": 90}],
    }
    compact = _compact_derivation_payload(payload, "2025-01-01")
    assert compact["match_date"] == "2024-01-01"
    assert compact["result_label"] == {"home_score": 2, "away_score": 1}
    assert compact["postmatch_team_stats"] == {}
    assert compact["postmatch_player_stats"] == []


def test_compact_derivation_history_keeps_recent_stats():
    payload = {
        "match_date": "2025-01-02",
        "kickoff_utc": "2025-01-02T15:00:00+00:00",
        "match_status": "finished",
        "home_team": "A", "away_team": "B",
        "result_label": {"home_score": 2, "away_score": 1},
        "postmatch_team_stats": {"shots": {"home": 10, "away": 5}},
        "postmatch_player_stats": [{"name": "Player", "minutes": 90}],
    }
    compact = _compact_derivation_payload(payload, "2025-01-01")
    assert compact["postmatch_team_stats"]["shots"]["home"] == 10
    assert compact["postmatch_player_stats"][0]["name"] == "Player"


def test_oddslike_archive_parser_keeps_unexposed_quote_time_unverified():
    from app.services.source_adapters import parse_source_payload

    html = b"""
    <table>
      <tr><th>Date</th><th>No.</th><th>Competition</th><th>Fixture</th><th>Odds H/D/A</th><th>Score</th><th>Result</th></tr>
      <tr><td>2026-12-28</td><td>Sun 006</td><td>Premier League</td><td>Palace vs Arsenal</td><td>8.30 / 4.70 / 1.24</td><td>1:1</td><td>Draw</td></tr>
    </table>
    """
    rows = parse_source_payload(
        html, "text/html", "html", {},
        {
            "record_kind": "oddslike_history",
            "league_name": "Premier League",
            "url": "https://oddslike.cn/en/l/example",
        },
        "EPL",
    )
    assert len(rows) == 1
    assert rows[0]["home_team"] == "Palace"
    assert rows[0]["away_team"] == "Arsenal"
    assert rows[0]["result_label"]["home_score"] == 1
    quote = rows[0]["_odds_quotes"][0]
    assert quote["decimal_odds"] == {"home": 8.30, "draw": 4.70, "away": 1.24}
    assert quote["raw"]["source_quote_timestamp"] is None
    assert quote["raw"]["quote_time_status"] == "not_exposed_by_source"


def test_espn_iso8601_historical_event_date_provides_verified_kickoff():
    import json
    from app.services.source_adapters import parse_source_payload

    payload = json.dumps({"events": [{
        "id": "744832",
        "date": "2025-12-09T19:45:00Z",
        "competitions": [{
            "competitors": [
                {"homeAway": "home", "team": {"displayName": "Blackburn Rovers"}, "score": "1"},
                {"homeAway": "away", "team": {"displayName": "Oxford United"}, "score": "1"},
            ],
            "status": {"type": {"completed": True}},
        }],
    }]}).encode()
    rows = parse_source_payload(
        payload, "application/json", "json",
        source_config={
            "identity_only_date": False,
            "competition_scope": "adult_men_first_team",
            "timezone": "Europe/London",
            "record_kind": "fixture_and_result",
        },
        league_key="EFL_CHAMPIONSHIP",
    )
    assert len(rows) == 1
    assert rows[0]["kickoff_utc"] == "2025-12-09T19:45:00+00:00"


def test_verified_kickoff_upgrades_prior_date_only_crawler_record():
    from app.services.web_crawler import _merge_source_observation

    existing = {
        "home_team": "Blackburn Rovers",
        "away_team": "Oxford United",
        "match_date": "2025-12-09",
        "identity_only_date": True,
        "source_timezone_status": "unknown_not_used_for_kickoff",
    }
    incoming = {
        "home_team": "Blackburn Rovers",
        "away_team": "Oxford United",
        "match_date": "2025-12-09",
        "kickoff_utc": "2025-12-09T19:45:00+00:00",
        "_source_provider": "espn",
        "_data_categories": ["01_match_basics"],
    }
    merged = _merge_source_observation(
        existing, incoming, "ESPN historical match details 2025",
        "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.2/summary?event=744832",
        "744832", "EFL_CHAMPIONSHIP",
    )
    assert merged["kickoff_utc"] == "2025-12-09T19:45:00+00:00"
    assert "identity_only_date" not in merged
    assert "source_timezone_status" not in merged


def test_compact_history_attributes_espn_players_from_same_match_roster_only():
    from app.services.web_crawler import _compact_derivation_payload

    payload = {
        "match_date": "2025-12-09",
        "match_status": "finished",
        "result_label": {"home_score": 1, "away_score": 0},
        "home_team": "Blackburn Rovers",
        "away_team": "Oxford United",
        "is_adult_competition": True,
        "postmatch_player_stats": [
            {
                "player_id": "h1", "player_name": "Home Player", "name": "Home Player",
                "team": None, "side": None, "minutes": 90, "starter": True,
            },
            {
                "player_id": "a1", "player_name": "Away Player", "name": "Away Player",
                "team": None, "side": None, "minutes": 90, "starter": True,
            },
            {
                "player_id": "unknown", "player_name": "Unknown Player", "name": "Unknown Player",
                "team": None, "side": None, "minutes": 10, "starter": False,
            },
        ],
        "postmatch_official_lineup": {
            "home": [{"player_id": "h1"}],
            "away": [{"player_id": "a1"}],
        },
    }
    compact = _compact_derivation_payload(payload)
    rows = compact["postmatch_player_stats"]
    by_id = {row["player_id"]: row for row in rows}
    assert compact["is_adult_competition"] is True
    assert by_id["h1"]["team"] == "Blackburn Rovers"
    assert by_id["a1"]["team"] == "Oxford United"
    assert by_id["unknown"].get("team") is None

    from app.services.web_crawler import derive_pre_match_features
    derived = derive_pre_match_features({
        "is_adult_competition": True,
        "home_team": "Blackburn Rovers",
        "away_team": "Oxford United",
        "match_date": "2025-12-10",
        "kickoff_utc": "2025-12-10T15:00:00+00:00",
    }, [compact])
    assert derived["derived_team_form"]["last5_results"]["home"] == ["W"]


def test_pre_match_derivation_rejects_non_adult_target_even_with_adult_history():
    from app.services.web_crawler import derive_pre_match_features

    adult_history = [{
        "is_adult_competition": True,
        "home_team": "Arsenal", "away_team": "Chelsea",
        "match_date": "2025-12-20", "match_status": "finished",
        "result_label": {"home_score": 2, "away_score": 1},
    }]
    youth_target = {
        "is_adult_competition": True,
        "competition": "Premier League U19",
        "home_team": "Arsenal U19", "away_team": "Chelsea U19",
        "match_date": "2026-01-01",
    }
    unknown_scope_target = {
        "home_team": "Arsenal", "away_team": "Chelsea",
        "match_date": "2026-01-01",
    }
    assert derive_pre_match_features(youth_target, adult_history) == {}
    assert derive_pre_match_features(unknown_scope_target, adult_history) == {}

def test_availability_report_merges_home_and_away_evidence_with_team_timestamps():
    from app.services.web_crawler import _merge_source_observation

    original = {
        "home_team": "Home FC",
        "away_team": "Away FC",
        "availability_report": {
            "source_status": "third_party_reported",
            "observed_at": "2026-12-20T10:00:00+00:00",
            "teams": {
                "home": {"status": "third_party_reported", "injuries": [{"player_id": "h1"}]}
            },
        },
    }
    incoming = {
        "availability_report": {
            "source_status": "third_party_reported",
            "observed_at": "2026-12-20T11:00:00+00:00",
            "teams": {
                "away": {"status": "third_party_reported", "injuries": [{"player_id": "a1"}]}
            },
        },
    }
    merged = _merge_source_observation(
        original, incoming, "availability-feed", "https://example.com/availability",
        "match-1", "EPL",
    )
    report = merged["availability_report"]
    assert report["source_status"] == "third_party_reported"
    assert report["teams"]["home"]["observed_at"] == "2026-12-20T10:00:00+00:00"
    assert report["teams"]["away"]["observed_at"] == "2026-12-20T11:00:00+00:00"
    assert report["teams"]["home"]["injuries"][0]["player_id"] == "h1"
    assert report["teams"]["away"]["injuries"][0]["player_id"] == "a1"


def test_source_observation_merges_partial_home_away_team_statistics():
    from app.services.web_crawler import _merge_source_observation

    original = {
        "postmatch_team_stats": {
            "shots": {"home": 15},
            "corners": {"home": 7, "away": 3},
        }
    }
    incoming = {
        "postmatch_team_stats": {
            "shots": {"away": 9},
            "corners": {"home": 8, "away": 3},
        }
    }
    merged = _merge_source_observation(
        original, incoming, "stats-source", "https://example.com/stats",
        "match-2", "EPL",
    )
    stats = merged["postmatch_team_stats"]
    assert stats["shots"] == {"home": 15, "away": 9}
    assert stats["corners"] == {"home": 7, "away": 3}
    assert any(
        conflict.get("field") == "postmatch_team_stats.corners.home"
        for conflict in merged["_field_conflicts"]
    )


def test_source_observation_merges_canonical_block_payloads_without_dropping_fields():
    from app.services.web_crawler import _merge_source_observation

    original = {
        "_block_payloads": {
            "16_postmatch_team_stats": {
                "shots": {"home": 15},
                "corners": {"home": 7, "away": 3},
                "source_name": "feed-a",
            },
            "17_postmatch_player_stats": {
                "player_rows": [{"player_id": "p1", "minutes": 80, "starter": True}]
            }
        }
    }
    incoming = {
        "_block_payloads": {
            "16_postmatch_team_stats": {
                "shots": {"away": 9},
                "corners": {"home": 8, "away": 3},
                "fouls": {"home": 8, "away": 12},
                "source_name": "feed-b",
            },
            "17_postmatch_player_stats": {
                "player_rows": [
                    {"player_id": "p1", "minutes": 90, "starter": True},
                    {"player_id": "p2", "minutes": 65, "starter": False},
                ]
            },
        }
    }
    merged = _merge_source_observation(
        original, incoming, "feed-b", "https://example.com/feed-b",
        "match-3", "EPL",
    )
    blocks = merged["_block_payloads"]
    assert blocks["16_postmatch_team_stats"]["shots"] == {"home": 15, "away": 9}
    assert blocks["16_postmatch_team_stats"]["corners"] == {"home": 7, "away": 3}
    assert blocks["16_postmatch_team_stats"]["fouls"] == {"home": 8, "away": 12}
    assert [row["player_id"] for row in blocks["17_postmatch_player_stats"]["player_rows"]] == ["p1", "p2"]
    assert blocks["17_postmatch_player_stats"]["player_rows"][0]["minutes"] == 80
    assert any(
        item.get("field") == "_block_payloads.17_postmatch_player_stats.player_rows[p1].minutes"
        for item in merged["_field_conflicts"]
    )
    assert any(
        item.get("field") == "_block_payloads.16_postmatch_team_stats.corners.home"
        for item in merged["_field_conflicts"]
    )
