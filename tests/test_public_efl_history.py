from io import BytesIO
from urllib.error import HTTPError

from app.services import public_efl_history, public_efl_import
from app.services.public_efl_history import normalize_team, parse_openfootball_results


def test_parser_extracts_completed_championship_matches_and_half_time():
    text = """= English Championship 2004/05
▪ Matchday 1
Sat Aug 7
  12:15  Leeds United             1-0 (0-0)  Derby County
         Reading FC               3-2 (2-1)  Brighton & Hove Albion
"""
    rows = parse_openfootball_results(text, 2004)
    assert len(rows) == 2
    first = rows[("2004-08-07", normalize_team("Leeds United"), normalize_team("Derby County"))]
    assert first["home_score"] == 1
    assert first["away_score"] == 0
    assert first["half_time_home_score"] == 0
    assert first["half_time_away_score"] == 0


def test_parser_assigns_january_matches_to_second_calendar_year():
    text = """▪ Matchday 25
Sat Jan 15
  15:00  Leeds United             2-1  Derby County
"""
    rows = parse_openfootball_results(text, 2004)
    assert ("2005-01-15", normalize_team("Leeds United"), normalize_team("Derby County")) in rows


def test_parser_supports_2024_style_v_separator_and_explicit_year_headers():
    text = """= English Championship 2024/25
▪ Regular, Matchday 1
Fri Aug 9 2024
  20:00  Blackburn Rovers FC     v Derby County FC          4-2 (1-0)
Sat Aug 10
    12:30  Cardiff City FC         v Sunderland AFC           0-2 (0-1)
"""
    rows = parse_openfootball_results(text, 2024)
    first = rows[("2024-08-09", normalize_team("Blackburn Rovers"), normalize_team("Derby County"))]
    second = rows[("2024-08-10", normalize_team("Cardiff City"), normalize_team("Sunderland"))]
    assert (first["home_score"], first["away_score"]) == (4, 2)
    assert (first["half_time_home_score"], first["half_time_away_score"]) == (1, 0)
    assert (second["home_score"], second["away_score"]) == (0, 2)


def test_public_history_fetch_retries_transient_503(monkeypatch):
    calls = {"count": 0}

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return b"season,date,home,away\\n"

    def fake_urlopen(request, timeout):
        calls["count"] += 1
        if calls["count"] == 1:
            raise HTTPError(request.full_url, 503, "Backend.max_conn reached", {}, BytesIO(b""))
        return FakeResponse()

    monkeypatch.setattr(public_efl_history.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(public_efl_history.time, "sleep", lambda seconds: None)
    assert public_efl_history._fetch_text("https://example.invalid/public.csv") == "season,date,home,away\\n"
    assert calls["count"] == 2


def test_matchday_nightly_parser_keeps_played_results_and_skips_scheduled_fixtures():
    content = """match_id,competition,season,matchweek,date_uk,kickoff_utc,home,away,status,home_score,away_score,half_time_home,half_time_away
    1,Championship,2026,1,2026-08-08,2026-08-08T11:30:00Z,Leeds United,Derby County,played,2,1,1,0
    2,Championship,2026,2,2026-08-15,2026-08-15T14:00:00Z,Leeds United,Cardiff City,scheduled,,,,
    """
    rows = public_efl_history.parse_matchday_nightly_results(content)
    key = ("2026-08-08", normalize_team("Leeds United"), normalize_team("Derby County"))
    assert len(rows) == 1
    assert (rows[key]["home_score"], rows[key]["away_score"]) == (2, 1)
    assert (rows[key]["half_time_home_score"], rows[key]["half_time_away_score"]) == (1, 0)


def test_collector_uses_matchday_nightly_as_fallback_when_openfootball_has_no_score(monkeypatch):
    primary = """Date,Season,Division,Tier,Expunged,HomeTeam,AwayTeam,hGoal,aGoal
    2019-08-03,2019/2020,EFL Championship,2,0,Leeds United,Derby County,1,0
    2026-08-08,2026/2027,EFL Championship,2,0,Leeds United,Cardiff City,2,1
    """
    archive = """match_id,competition,season,date_uk,kickoff_utc,home,away,home_score,away_score,half_time_home,half_time_away
    11,Championship,2019,2019-08-03,2019-08-03T11:30:00Z,Leeds United,Derby County,1,0,0,0
    """
    current = """match_id,competition,season,matchweek,kickoff_utc,start_utc,end_utc,last_event_utc,date_uk,time_to_be_confirmed,home,away,status,home_score,away_score,half_time_home,half_time_away,ground,attendance,url
    22,Championship,2026,1,2026-08-08T11:30:00Z,2026-08-08T11:30:00Z,,,2026-08-08,false,Leeds United,Cardiff City,played,2,1,1,0,Elland Road,37000,
    """
    def fake_fetch(url):
        if url == public_efl_history.CSV_URL:
            return primary
        if url == public_efl_history.MATCHDAY_NIGHTLY_ARCHIVE_URL:
            return archive
        if url == public_efl_history.MATCHDAY_NIGHTLY_CURRENT_URL:
            return current
        if url.startswith(public_efl_history.OPENFOOTBALL_BASE):
            return ""
        raise AssertionError(f"Unexpected source URL: {url}")

    monkeypatch.setattr(public_efl_history, "_fetch_text", fake_fetch)
    monkeypatch.setattr(public_efl_history, "MIN_CROSS_CHECKED_RECORDS", 2)
    monkeypatch.setattr(public_efl_history, "MIN_CROSS_CHECK_RATE", 0.5)
    records, report = public_efl_history.collect_cross_checked_efl_history()
    assert len(records) == 2
    assert report["cross_checked"] == 2
    assert report["cross_checked_by_source"]["matchdaynightly"] == 2
    assert all("matchdaynightly_results" in item["raw_record"]["cross_check"]["sources"] for item in records)
    assert all(item["evidence_status"] == "independently_cross_checked" for item in records)


def test_public_import_source_allowlist_accepts_openfootball_and_matchdaynightly():
    primary = "https://raw.githubusercontent.com/seanelvidge/England-football-results/main/League_Results.csv"
    openfootball = "https://raw.githubusercontent.com/openfootball/england/master/2025-26/2-championship.txt"
    matchday = "https://raw.githubusercontent.com/nightlydata-official/english-football-analytics-open-data/main/data/matches.csv"
    assert public_efl_import.is_allowed_efl_source_urls({"primary": primary, "openfootball": openfootball})
    assert public_efl_import.is_allowed_efl_source_urls({"primary": primary, "matchdaynightly": matchday})
    assert not public_efl_import.is_allowed_efl_source_urls({"primary": primary, "matchdaynightly": "https://evil.invalid/data.csv"})
