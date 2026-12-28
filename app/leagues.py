# Nine adult men's competitions are registered with isolated datasets and models.
# Provider collection is enabled only where competition identity/coverage is verified.
# Primeira Liga remains blocked until its Sportradar identity and history are verified.
LEAGUES = {
    "EPL": {
        "name": "English Premier League", "country": "England", "dataset": "epl",
        "provider_collection_enabled": True,
    },
    "LALIGA": {
        "name": "La Liga", "country": "Spain", "dataset": "laliga",
        "provider_collection_enabled": True,
    },
    "SERIE_A": {
        "name": "Serie A", "country": "Italy", "dataset": "serie_a",
        "provider_collection_enabled": True,
    },
    "BUNDESLIGA": {
        "name": "Bundesliga", "country": "Germany", "dataset": "bundesliga",
        "provider_collection_enabled": True,
    },
    "LIGUE_1": {
        "name": "Ligue 1", "country": "France", "dataset": "ligue_1",
        "provider_collection_enabled": True,
    },
    "J_LEAGUE": {
        "name": "J.League", "country": "Japan", "dataset": "j_league",
        "provider_collection_enabled": True,
    },
    "A_LEAGUE_MEN": {
        "name": "A-League Men", "country": "Australia", "dataset": "a_league_men",
        "provider_collection_enabled": True,
    },
    "EFL_CHAMPIONSHIP": {
        "name": "EFL Championship", "country": "England", "dataset": "efl_championship",
        "provider_collection_enabled": True,
    },
    "PRIMEIRA_LIGA": {
        "name": "Primeira Liga", "country": "Portugal", "dataset": "primeira_liga",
        "provider_collection_enabled": False,
        "activation_status": "blocked_pending_verified_provider_identity_and_history",
    },
}


def get_league(league_key: str) -> dict | None:
    return LEAGUES.get(league_key.upper())
