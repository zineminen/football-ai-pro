# Competition keys are internal identifiers, not provider competition IDs.
# Every competition is isolated for training, calibration and evaluation.
# New competitions remain prediction-blocked until provider identity, history,
# and a league-specific walk-forward validated artifact are available.
LEAGUES = {
    "EPL": {"name": "English Premier League", "country": "England", "dataset": "epl"},
    "LALIGA": {"name": "La Liga", "country": "Spain", "dataset": "laliga"},
    "SERIE_A": {"name": "Serie A", "country": "Italy", "dataset": "serie_a"},
    "BUNDESLIGA": {"name": "Bundesliga", "country": "Germany", "dataset": "bundesliga"},
    "LIGUE_1": {"name": "Ligue 1", "country": "France", "dataset": "ligue_1"},
    "J_LEAGUE": {"name": "J.League", "country": "Japan", "dataset": "j_league"},
    "A_LEAGUE_MEN": {"name": "A-League Men", "country": "Australia", "dataset": "a_league_men"},
    "PRIMEIRA_LIGA": {
        "name": "Primeira Liga (葡超)",
        "country": "Portugal",
        "dataset": "primeira_liga",
        "provider_collection_enabled": False,
        "activation_status": "blocked_pending_verified_provider_identity_and_history",
    },
    "EFL_CHAMPIONSHIP": {
        "name": "EFL Championship (英冠)",
        "country": "England",
        "dataset": "efl_championship",
        "provider_collection_enabled": False,
        "activation_status": "blocked_pending_verified_provider_identity_and_history",
    },
}


def get_league(league_key: str) -> dict | None:
    return LEAGUES.get(league_key.upper())
