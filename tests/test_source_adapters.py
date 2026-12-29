import json

from app.services.source_adapters import parse_source_payload


def test_json_adapter_maps_fields_to_canonical_schema():
    payload = json.dumps([{"id": "m1", "home": "A", "away": "B", "kickoff": "2027-01-01T12:00:00Z"}]).encode()
    rows = parse_source_payload(payload, "application/json", "json",
                                {"id": "source_record_id", "home": "home_team",
                                 "away": "away_team", "kickoff": "kickoff_utc"})
    assert rows[0]["source_record_id"] == "m1"
    assert rows[0]["home_team"] == "A"
    assert "kickoff" in rows[0]["_provider_fields"]


def test_csv_adapter_parses_headers_and_maps_fields():
    payload = b"fixture,home,away\nfx1,Club A,Club B\n"
    rows = parse_source_payload(payload, "text/csv", "csv",
                                {"fixture": "source_record_id", "home": "home_team", "away": "away_team"})
    assert rows[0]["source_record_id"] == "fx1"
    assert rows[0]["away_team"] == "Club B"


def test_rss_adapter_extracts_feed_items():
    payload = b'<rss><channel><item><title>Match A v B</title><guid>id-1</guid></item></channel></rss>'
    rows = parse_source_payload(payload, "application/rss+xml", "rss",
                                {"guid": "source_record_id", "title": "headline"})
    assert rows[0]["source_record_id"] == "id-1"
    assert rows[0]["headline"] == "Match A v B"


def test_html_adapter_parses_public_table_rows():
    payload = b'<table><tr><th>id</th><th>home</th></tr><tr><td>m2</td><td>Club C</td></tr></table>'
    rows = parse_source_payload(payload, "text/html", "html", {"id": "source_record_id", "home": "home_team"})
    assert rows[0]["source_record_id"] == "m2"
    assert rows[0]["home_team"] == "Club C"


def test_openfootball_completed_date_only_result_is_kept_for_cross_source_verification():
    payload = json.dumps({"matches": [{
        "date": "2026-12-20", "time": "16:30",
        "team1": "Arsenal FC", "team2": "Manchester United FC",
        "score": {"ht": [2, 1], "ft": [3, 2]},
    }]}).encode()
    rows = parse_source_payload(
        payload, "application/json", "json", source_config={
            "identity_only_date": True,
            "allow_finished_identity_only": True,
            "competition_scope": "adult_men_first_team",
            "timezone": "Europe/London",
        }, league_key="EPL",
    )
    assert len(rows) == 1
    assert rows[0]["match_status"] == "finished"
    assert rows[0]["identity_only_date"] is True
    assert rows[0]["result_label"]["home_score"] == 3
    assert rows[0]["result_label"]["away_score"] == 2
    assert rows[0].get("kickoff_utc") is None
