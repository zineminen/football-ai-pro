from io import BytesIO
from urllib.error import HTTPError

from app.services import public_efl_history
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
