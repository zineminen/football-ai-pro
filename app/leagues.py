# Competition keys are internal identifiers, not provider competition IDs.
# Every competition is isolated for training, calibration and evaluation.
LEAGUES = {
    "EPL": {"name": "English Premier League", "country": "England", "dataset": "epl"},
    "LALIGA": {"name": "La Liga", "country": "Spain", "dataset": "laliga"},
    "SERIE_A": {"name": "Serie A", "country": "Italy", "dataset": "serie_a"},
    "BUNDESLIGA": {"name": "Bundesliga", "country": "Germany", "dataset": "bundesliga"},
    "LIGUE_1": {"name": "Ligue 1", "country": "France", "dataset": "ligue_1"},
    "J_LEAGUE": {"name": "J.League", "country": "Japan", "dataset": "j_league"},
    "A_LEAGUE_MEN": {"name": "A-League Men", "country": "Australia", "dataset": "a_league_men"},
}

def get_league(league_key: str) -> dict | None:
    return LEAGUES.get(league_key.upper())
