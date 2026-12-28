# Football AI Pro 3.10

Production FastAPI service with a scheduled, multi-source public-site football crawler.

## Target competitions

Only these eight adult men's professional competitions are enabled:

- English Premier League (EPL)
- EFL Championship
- La Liga
- Serie A
- Bundesliga
- Ligue 1
- J.League (J1)
- A-League Men

Youth, U19/U21, women's, reserve/B teams, academy and non-target competitions are excluded at the source registry and validation boundary. Each league retains its own data partition and model-validation boundary.

## Collection policy

**Sportradar and API-Football are explicitly excluded.** Their credentials, adapters, endpoints and former scheduler are not collection targets. The crawler does not call either platform.

The default registry collects from independent public-site sources, including:

- Open-matchday fixture and result feeds
- OpenFootball league JSON feeds
- ESPN public soccer scoreboards
- football-data.co.uk CSV result datasets
- OpenFootball World historical text feeds

The registry is extensible; it is not limited to a fixed pair of providers. The scheduled GitHub Actions workflow invokes the deployed public-source crawler for each enabled league. It requires at least three independently identified providers to parse successfully per league before reporting a complete run.

Every source is audited separately. Raw provider fields and upstream attribution are retained; duplicate records are deduplicated within each source, and conflicting source records are not silently merged. Rows without reliable kickoff times are rejected or held as historical date-only labels rather than assigned invented times.

Historical-only feeds are tagged with their season and historical_label_only scope. Collected records remain in the quarantine/verification store; the crawler does not write directly into model training tables.

## Current data boundary

The current public feeds establish fixture identity, schedules, final scores and available half-time results. They do not imply complete coverage of every requested data category (such as confirmed lineups, injuries, odds, referee, weather or detailed event statistics). Missing fields remain missing; no values are fabricated. Further public sources must be added and independently verified for those categories.

Prediction requests remain blocked until verified pre-match snapshots, league-specific model artifacts and validation checks are available. This repository must not substitute language-model guesses or historical output for a real online model run.

## Production environment

The Render web service uses:

- DATABASE_URL
- APP_ENV=production
- REQUIRE_VERIFIED_DATA=true
- FAP_COLLECTION_TOKEN (collection endpoint authorization)

FAP_CRAWLER_SOURCES_JSON is an optional registry override; without it, the built-in public-source registry is used. Never commit secrets or put API keys in source control.

## Local run

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env
    uvicorn app.main:app --reload

## Tests

    pytest -q
