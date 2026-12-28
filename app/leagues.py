# Only the two explicitly selected competitions are enabled.
# Each league owns its own dataset, trained artifact, calibration and evaluation.
# No other competition may be registered for collection, training or prediction.
LEAGUES = {
    "EPL": {
        "name": "English Premier League",
        "country": "England",
        "dataset": "epl",
        "provider_collection_enabled": True,
    },
    "EFL_CHAMPIONSHIP": {
        "name": "EFL Championship",
        "country": "England",
        "dataset": "efl_championship",
        "provider_collection_enabled": True,
    },
}


def get_league(league_key: str) -> dict | None:
    return LEAGUES.get(league_key.upper())
