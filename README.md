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
- OpenFootball World historical text feeds
- Odds History public Pinnacle odds pages for EPL, EFL Championship, La Liga, Serie A, Bundesliga and Ligue 1

football-data.co.uk is deliberately not registered: its published terms exclude automated bot/scraper collection and AI/model-training products. Odds History documents opening and latest pre-match Pinnacle prices for Asian handicap and 1X2; its public pages refresh frequently. J.League and A-League Men do not currently have a verified public odds feed in this registry, so their odds remain explicitly missing rather than fabricated.

The registry is extensible; it is not limited to a fixed pair of providers. The scheduled GitHub Actions workflow invokes the deployed public-source crawler for each enabled league. It requires at least three independently identified providers to parse successfully per league before reporting a complete run.

Every source is audited separately. Raw provider fields and upstream attribution are retained; duplicate fixtures are consolidated by league, local match date and normalized home/away identity, with source observations and field conflicts preserved on the single canonical match row. Re-crawls fill missing fields instead of creating a second match. Rows without reliable kickoff times are rejected or held as historical date-only labels rather than assigned invented times.

Odds collection runs on the five-minute crawler cycle. Genuine opening quotes are stored separately from live observations; current prices are assigned to T-120, T-60 or T-30 only when the actual capture timestamp falls within the configured tolerance. European 1X2 and Asian-handicap prices are de-vigged independently and stored with bookmaker, line, source and capture time. Missing time windows remain missing; opening/closing prices are never relabelled as T-120/T-60/T-30.

Historical-only feeds are tagged with their season and historical_label_only scope. Collected records remain in the quarantine/verification store; the crawler does not write directly into model training tables.

## Current data boundary

The current public feeds establish fixture identity, schedules, final scores and available half-time results. They do not imply complete coverage of every requested data category (such as confirmed lineups, injuries, odds, referee, weather or detailed event statistics). Missing fields remain missing; no values are fabricated. Further public sources must be added and independently verified for those categories.

The original historical database remains an active model-training and validation source; crawler collection does not delete or replace it. Verified historical labels and new pre-match features/odds have separate timing and evidence gates. Odds fusion is evaluated in a league-isolated walk-forward research experiment; a single-bookmaker observation is retained and flagged, but production fusion remains disabled until sufficient out-of-sample evidence demonstrates an accuracy gain. Prediction requests remain blocked until verified pre-match snapshots, league-specific model artifacts and validation checks are available. This repository must not substitute language-model guesses or historical output for a real online model run.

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


## EFL Championship independent historical archive

The EFL Championship model is trained from the 2004/05 season onward using
two independently maintained public archives: Sean Elvidge's England Football
League results CSV (CC BY 4.0; attribution retained) and OpenFootball England
season files (public domain). A match is accepted only when date, home team,
away team and full-time score match across both sources; expunged results and
non-Championship tiers are excluded. Source URLs, season, division and the
cross-check evidence are retained with each record.

The archive provides match dates rather than reliable kickoff timestamps.
Those rows carry an explicit `kickoff_precision=date_only` marker and use a
date-only UTC grouping key so all matches on the same date share pre-match
features. This is not represented as an exact kickoff time.

Attribution: English Football League Data, compiled and maintained by Sean
Elvidge, CC BY 4.0: https://github.com/seanelvidge/England-football-results
OpenFootball England: https://github.com/openfootball/england
