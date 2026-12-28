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
