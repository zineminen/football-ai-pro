"""Multi-format public-source adapters for Football AI Pro.

Sources are explicitly registered per existing league through FAP_CRAWLER_SOURCES_JSON.
Supported formats: CSV, JSON, XML, RSS/Atom and HTML tables. Parsing never promotes
records into model datasets; callers must validate and quarantine them.
"""
from __future__ import annotations

import csv
import io
import json
import os
import unicodedata
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

from app.leagues import LEAGUES
import re
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from typing import Any


class SourceConfigError(ValueError):
    pass


# These exclusions apply only to public-site crawler registrations. Authorized provider APIs,
# including Sportradar's official API client, are handled separately and remain permitted.
EXCLUDED_PUBLIC_CRAWLER_PROVIDER_MARKERS = ("sportradar", "api_football", "api-football", "oddsportal", "betexplorer", "oddschecker")

# Open-Matchday documents a daily 00:00 UTC refresh; avoid re-fetching its static
# fixtures, results, player and odds-market exports on every five-minute collection cycle.
_PUBLIC_SOURCE_BASE = "https://raw.githubusercontent.com/oladeeayo/open-matchday/master/data"
_OPENFOOTBALL_BASE = "https://raw.githubusercontent.com/openfootball/football.json/master/2026-27"
_LEAGUE_FEEDS = {
    "EPL": ("ENG_1_premier-league", "en.1.json", "Europe/London", "E0"),
    "EFL_CHAMPIONSHIP": ("ENG_2_championship", "en.2.json", "Europe/London", "E1"),
    "LALIGA": ("ESP_1_la-liga", "es.1.json", "Europe/Madrid", "SP"),
    "SERIE_A": ("ITA_1_serie-a", "it.1.json", "Europe/Rome", "I1"),
    "BUNDESLIGA": ("GER_1_bundesliga", "de.1.json", "Europe/Berlin", "D1"),
    "LIGUE_1": ("FRA_1_ligue-1", "fr.1.json", "Europe/Paris", "F1"),
    "J_LEAGUE": ("JPN_1_j1-league", None, "Asia/Tokyo", None),
    "A_LEAGUE_MEN": ("AUS_1_a-league", None, "Australia/Sydney", None),
}


def _team_key(value: Any) -> str:
    normalized = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode("ascii")
    normalized = re.sub(r"\\b(fc|cf|afc|sc|club)\\b", " ", normalized, flags=re.I)
    return re.sub(r"[^a-z0-9]+", "", normalized.casefold())


def _default_public_registry() -> dict[str, list[dict[str, Any]]]:
    registry: dict[str, list[dict[str, Any]]] = {}
    for league, (folder, json_file, tz, fd_code) in _LEAGUE_FEEDS.items():
        if league not in LEAGUES or LEAGUES[league].get("provider_collection_enabled") is not True:
            continue
        feeds = [{
            "name": "open-matchday",
            "provider": "open-matchday",
            "refresh_interval_minutes": 1440,
            "data_categories": ["01_match_basics", "02_team_identity"],
            "provided_fields": {"01_match_basics": ["match_id", "competition_name", "kickoff_utc", "match_status"], "02_team_identity": ["home_team_name_en", "away_team_name_en"]},
            "required_fields": ["home_team", "away_team", "kickoff_utc"],
            "url": f"{_PUBLIC_SOURCE_BASE}/{folder}/fixtures_2627.csv",
            "format": "csv",
            # The dataset documents fixture clocks as fixed UTC+1 (CET-1),
            # independent of the venue's seasonal timezone.
            "timezone": "Etc/GMT-1",
            "competition_scope": "adult_men_first_team",
        }, {
            "name": "open-matchday-results",
            "provider": "open-matchday",
            "refresh_interval_minutes": 1440,
            "url": f"{_PUBLIC_SOURCE_BASE}/{folder}/results_2627.csv",
            "format": "csv",
            "timezone": "Etc/GMT-1",
            "competition_scope": "adult_men_first_team",
        }]
        # Supplement the same match identity with goal events and player box scores.
        # These are post-match observations only; they are never treated as confirmed
        # pre-match lineups or pre-match player availability.
        if league in {"EPL", "EFL_CHAMPIONSHIP", "LALIGA", "SERIE_A", "BUNDESLIGA", "LIGUE_1", "J_LEAGUE", "A_LEAGUE_MEN"}:
            feeds[1]["record_kind"] = "results_stats"
            feeds[1]["data_categories"] = ["05_result_labels", "16_postmatch_team_stats"]
            feeds[1]["provided_fields"] = {
                "05_result_labels": ["full_time_score", "half_time_score", "result_1x2", "total_goals", "goal_difference", "both_teams_scored"],
                "16_postmatch_team_stats": ["possession", "shots", "shots_on_target", "passes", "pass_completion_rate", "fouls", "corners", "offsides", "yellow_cards", "red_cards", "blocked_shots", "saves", "crosses", "crosses_completed", "tackles", "interceptions", "xg", "xgot", "xa", "big_chances", "box_shots", "box_touches"],
            }
            feeds.append({
                "name": "open-matchday-goals", "provider": "open-matchday",
                "refresh_interval_minutes": 1440, "url": f"{_PUBLIC_SOURCE_BASE}/{folder}/goals_2627.csv",
                "format": "csv", "record_kind": "goal_events", "timezone": tz,
                "competition_scope": "adult_men_first_team", "historical_only": True,
                "data_categories": ["18_event_timeline"],
                "provided_fields": {"18_event_timeline": ["goals", "event_time", "player", "team", "event_sequence"]},
            })
            feeds.append({
                "name": "open-matchday-players", "provider": "open-matchday",
                "refresh_interval_minutes": 1440, "url": f"{_PUBLIC_SOURCE_BASE}/{folder}/players_2627.csv",
                "format": "csv", "record_kind": "player_box_scores", "timezone": tz,
                "competition_scope": "adult_men_first_team", "historical_only": True,
                "data_categories": ["17_postmatch_player_stats"],
                "provided_fields": {"17_postmatch_player_stats": ["minutes", "goals", "assists", "shots", "saves"]},
            })
            if league in {"EPL", "EFL_CHAMPIONSHIP", "LALIGA", "SERIE_A", "LIGUE_1"}:
                feeds.append({
                    "name": "open-matchday-odds-fixtures", "provider": "open-matchday",
                    "refresh_interval_minutes": 1440, "url": f"{_PUBLIC_SOURCE_BASE}/{folder}/odds_fixtures_2627.csv",
                    "format": "csv", "record_kind": "odds_fixture_index", "timezone": tz,
                    "competition_scope": "adult_men_first_team", "pre_match_only": True,
                    "data_categories": ["15_market_movement"],
                    "provided_fields": {"15_market_movement": ["line_change_timestamp"]},
                })
                feeds.append({
                    "name": "open-matchday-odds-1x2", "provider": "open-matchday",
                    "refresh_interval_minutes": 1440, "url": f"{_PUBLIC_SOURCE_BASE}/{folder}/odds_1x2_2627.csv",
                    "format": "csv", "record_kind": "odds_1x2", "timezone": tz,
                    "competition_scope": "adult_men_first_team", "pre_match_only": True,
                    "data_categories": ["14_odds", "15_market_movement"],
                    "provided_fields": {
                        "14_odds": ["european_1x2_odds", "opening_odds", "bookmaker", "multi_bookmaker_average"],
                        "15_market_movement": ["bookmaker_disagreement", "odds_volatility"],
                    },
                })
                feeds.append({
                    "name": "open-matchday-odds-markets", "provider": "open-matchday",
                    "refresh_interval_minutes": 1440, "url": f"{_PUBLIC_SOURCE_BASE}/{folder}/odds_markets_2627.csv",
                    "format": "csv", "record_kind": "odds_markets", "timezone": tz,
                    "competition_scope": "adult_men_first_team", "pre_match_only": True,
                    "data_categories": ["14_odds", "15_market_movement"],
                    "provided_fields": {
                        "14_odds": ["asian_handicap_odds", "over_under_odds", "opening_odds", "bookmaker"],
                        "15_market_movement": ["opening_line", "current_line", "opening_water", "current_water", "water_movement", "bookmaker_disagreement", "odds_volatility"],
                    },
                })
            if json_file:
                feeds.append({
                    "name": "openfootball",
                    "provider": "openfootball",
                    "refresh_interval_minutes": 60,
                    "stale_fetch_retry_interval_minutes": 5,
                    # OpenFootball publishes match dates and kickoff strings without a
                    # documented timezone contract; use it for identity/date corroboration only.
                    "identity_only_date": True,
                    "allow_finished_identity_only": True,
                    "data_categories": ["01_match_basics", "05_result_labels"],
                    "provided_fields": {"01_match_basics": ["match_id", "competition_name", "kickoff_utc", "match_status"], "05_result_labels": ["full_time_score", "half_time_score"]},
                    "url": f"{_OPENFOOTBALL_BASE}/{json_file}",
                    "format": "json",
                    "timezone": tz,
                    "competition_scope": "adult_men_first_team",
                })
        espn_slugs = {
            "EPL": "eng.1", "EFL_CHAMPIONSHIP": "eng.2",
            "LALIGA": "esp.1", "SERIE_A": "ita.1",
            "BUNDESLIGA": "ger.1", "LIGUE_1": "fra.1",
            "J_LEAGUE": "jpn.1", "A_LEAGUE_MEN": "aus.1",
        }
        if league in espn_slugs:
            feeds.append({
                "name": "ESPN",
                "provider": "espn",
                "refresh_interval_minutes": 15,
                "data_categories": ["01_match_basics", "02_team_identity", "03_venue", "04_referee", "05_result_labels", "10_lineup", "16_postmatch_team_stats", "18_event_timeline"],
                "provided_fields": {
                    "01_match_basics": ["match_id", "competition_name", "kickoff_utc", "match_status"],
                    "02_team_identity": ["home_team_name_en", "away_team_name_en"],
                    "03_venue": ["venue_name", "venue_city", "venue_country", "venue_capacity"],
                    "04_referee": ["referee_name", "referee_country"],
                    "05_result_labels": ["full_time_score", "half_time_score"],
                    "16_postmatch_team_stats": ["shots", "shots_on_target", "corners", "possession", "fouls"],
                    "18_event_timeline": ["goal_events", "yellow_cards", "red_cards", "penalties", "substitutions"],
                },
                "required_fields": ["home_team", "away_team", "kickoff_utc"],
                "url": f"https://site.api.espn.com/apis/site/v2/sports/soccer/{espn_slugs[league]}/scoreboard",
                "format": "json",
                "timezone": tz,
                "competition_scope": "adult_men_first_team",
                "record_kind": "fixture_and_result",
                "summary_enrichment": True,
                "summary_url_template": f"https://site.api.espn.com/apis/site/v2/sports/soccer/{espn_slugs[league]}/summary?event={{event_id}}",
            })
            feeds.append({
                "name": "ESPN historical match details",
                "provider": "espn",
                "refresh_interval_minutes": 10080,
                "missing_retry_interval_minutes": 5,
                "required_fields": ["home_team", "away_team", "kickoff_utc"],
                # ESPN event.date is a provider-issued ISO-8601 kickoff timestamp.
                "identity_only_date": False,
                "allow_finished_identity_only": True,
                "data_categories": ["01_match_basics", "02_team_identity", "05_result_labels", "16_postmatch_team_stats", "17_postmatch_player_stats", "18_event_timeline", "19_shot_map"],
                "provided_fields": {
                    "01_match_basics": ["match_id", "competition_name", "match_status"],
                    "02_team_identity": ["home_team_name_en", "away_team_name_en"],
                    "05_result_labels": ["full_time_score", "half_time_score"],
                    "16_postmatch_team_stats": ["shots", "shots_on_target", "corners", "possession", "fouls"],
                    "17_postmatch_player_stats": ["player_id", "player_name", "team", "minutes", "goals", "assists", "shots", "fouls", "starter", "position", "jersey", "appearances", "sub_ins", "subbed_in", "subbed_out"],
                    "18_event_timeline": ["goal_events", "yellow_cards", "red_cards", "penalties", "substitutions"],
                    "19_shot_map": ["shot_location", "shot_scored", "shot_blocked", "shot_zone", "shot_xg", "shot_assist_player"],
                },
                "url": f"https://site.api.espn.com/apis/site/v2/sports/soccer/{espn_slugs[league]}/scoreboard?dates={{calendar_year}}&limit=500",
                "summary_enrichment": True,
                "summary_url_template": f"https://site.api.espn.com/apis/site/v2/sports/soccer/{espn_slugs[league]}/summary?event={{event_id}}",
                "format": "json",
                "timezone": tz,
                "competition_scope": "adult_men_first_team",
                "record_kind": "fixture_and_result",
            })
            # Backfill the prior calendar year from ESPN's public scoreboard +
            # per-event summary endpoint. This expands match-level team/player
            # evidence instead of repeatedly polling the current-year feed.
            historical_year = datetime.now(timezone.utc).year - 1
            feeds.append({
                "name": f"ESPN historical match details {historical_year}",
                "provider": "espn",
                "refresh_interval_minutes": 10080,
                "missing_retry_interval_minutes": 5,
                "required_fields": ["home_team", "away_team", "kickoff_utc"],
                # ESPN event.date is a provider-issued ISO-8601 kickoff timestamp.
                "identity_only_date": False,
                "allow_finished_identity_only": True,
                "data_categories": ["01_match_basics", "02_team_identity", "05_result_labels", "16_postmatch_team_stats", "17_postmatch_player_stats", "18_event_timeline"],
                "provided_fields": {
                    "01_match_basics": ["match_id", "competition_name", "match_status"],
                    "02_team_identity": ["home_team_name_en", "away_team_name_en"],
                    "05_result_labels": ["full_time_score", "half_time_score"],
                    "16_postmatch_team_stats": ["shots", "shots_on_target", "corners", "possession", "fouls"],
                    "17_postmatch_player_stats": ["player_id", "player_name", "team", "minutes", "goals", "assists", "shots", "fouls", "starter", "position", "jersey", "appearances", "sub_ins", "subbed_in", "subbed_out"],
                    "18_event_timeline": ["goal_events", "yellow_cards", "red_cards", "penalties", "substitutions"],
                },
                "url": f"https://site.api.espn.com/apis/site/v2/sports/soccer/{espn_slugs[league]}/scoreboard?dates={historical_year}&limit=500",
                "summary_enrichment": True,
                "summary_url_template": f"https://site.api.espn.com/apis/site/v2/sports/soccer/{espn_slugs[league]}/summary?event={{event_id}}",
                "format": "json",
                "timezone": tz,
                "competition_scope": "adult_men_first_team",
                "record_kind": "fixture_and_result",
            })
            current_year = datetime.now(timezone.utc).year
            feeds.append({
                "name": f"ESPN historical match details {current_year}",
                "provider": "espn",
                "refresh_interval_minutes": 10080,
                "missing_retry_interval_minutes": 5,
                "required_fields": ["home_team", "away_team", "kickoff_utc"],
                # ESPN event.date is a provider-issued ISO-8601 kickoff timestamp.
                "identity_only_date": False,
                "allow_finished_identity_only": True,
                "data_categories": ["01_match_basics", "02_team_identity", "05_result_labels", "16_postmatch_team_stats", "17_postmatch_player_stats", "18_event_timeline"],
                "provided_fields": {
                    "01_match_basics": ["match_id", "competition_name", "match_status"],
                    "02_team_identity": ["home_team_name_en", "away_team_name_en"],
                    "05_result_labels": ["full_time_score", "half_time_score"],
                    "16_postmatch_team_stats": ["shots", "shots_on_target", "corners", "possession", "fouls"],
                    "17_postmatch_player_stats": ["player_id", "player_name", "team", "minutes", "goals", "assists", "shots", "fouls", "starter", "position", "jersey", "appearances", "sub_ins", "subbed_in", "subbed_out"],
                    "18_event_timeline": ["goal_events", "yellow_cards", "red_cards", "penalties", "substitutions"],
                },
                "url": f"https://site.api.espn.com/apis/site/v2/sports/soccer/{espn_slugs[league]}/scoreboard?dates={current_year}&limit=500",
                "summary_enrichment": True,
                "summary_url_template": f"https://site.api.espn.com/apis/site/v2/sports/soccer/{espn_slugs[league]}/summary?event={{event_id}}",
                "format": "json",
                "timezone": tz,
                "competition_scope": "adult_men_first_team",
                "record_kind": "fixture_and_result",
            })
        if league == "EPL":
            feeds.append({
                "name": "MinMaxxxer EPL opening odds 2025-26",
                "provider": "minmaxxxer",
                "refresh_interval_minutes": 10080,
                "missing_retry_interval_minutes": 10080,
                "url": "https://huggingface.co/datasets/minmaxxxer/premier-league-closing-odds-2025-26/resolve/main/premier_league_2025_26_closing_odds.csv",
                "format": "csv",
                "record_kind": "minmaxxxer_opening_odds",
                "historical_only": True,
                "identity_only_date": True,
                "allow_finished_identity_only": True,
                "competition_scope": "adult_men_first_team",
                "data_categories": ["14_odds"],
                "provided_fields": {"14_odds": ["opening_1x2_no_vig_probabilities", "opening_odds_consensus"]},
                "source_license": "CC-BY-4.0",
                "source_attribution": "MinMaxxxer, Premier League 2025-26 Closing Odds and Results",
            })
        if league == "J_LEAGUE":
            feeds.append({
                "name": "openfootball-world-japan",
                "provider": "openfootball-world",
                "refresh_interval_minutes": 1440,
                "data_categories": ["05_result_labels"],
                "provided_fields": {"05_result_labels": ["full_time_score", "half_time_score"]},
                "url": "https://raw.githubusercontent.com/openfootball/world/master/asia/japan/2025_jp1.txt",
                "format": "footballtxt",
                "timezone": tz,
                "competition_scope": "adult_men_first_team",
                "historical_only": True,
                "season_code": "2025",
            })
        if league == "A_LEAGUE_MEN":
            feeds.append({
                "name": "openfootball-world-australia",
                "provider": "openfootball-world",
                "refresh_interval_minutes": 1440,
                "url": "https://raw.githubusercontent.com/openfootball/world/master/pacific/australia/2024-25_au1.txt",
                "format": "footballtxt",
                "timezone": tz,
                "competition_scope": "adult_men_first_team",
                "historical_only": True,
                "season_code": "2024-25",
            })

        odds_slugs = {
            "EPL": "premier-league", "EFL_CHAMPIONSHIP": "championship",
            "LALIGA": "la-liga", "SERIE_A": "serie-a",
            "BUNDESLIGA": "bundesliga", "LIGUE_1": "ligue-1",
        }
        if league in odds_slugs:
            feeds.append({
                "name": "Odds History Pinnacle", "provider": "oddshistory",
                "refresh_interval_minutes": 10,
                "published_refresh_interval_minutes": 10,
                "data_categories": ["14_odds", "15_market_movement"],
                "provided_fields": {
                    "14_odds": ["european_1x2_odds", "asian_handicap_odds", "opening_odds", "bookmaker"],
                    "15_market_movement": ["opening_line", "current_line", "opening_water", "current_water", "water_movement", "line_direction"],
                },
                "required_fields": ["home_team", "away_team", "kickoff_utc"],
                "url": f"https://oddshistory.io/league/{odds_slugs[league]}",
                "format": "oddshistory_html", "timezone": tz,
                "competition_scope": "adult_men_first_team", "pre_match_only": True,
            })
        oddslike_urls = {
            "EPL": "https://oddslike.cn/en/l/%E8%8B%B1%E8%B6%85",
            "EFL_CHAMPIONSHIP": "https://oddslike.cn/en/l/%E8%8B%B1%E5%86%A0",
            "LALIGA": "https://oddslike.cn/en/l/%E8%A5%BF%E7%94%B2",
            "SERIE_A": "https://oddslike.cn/en/l/%E6%84%8F%E7%94%B2",
            "BUNDESLIGA": "https://oddslike.cn/en/l/%E5%BE%B7%E7%94%B2",
            "LIGUE_1": "https://oddslike.cn/en/l/%E6%B3%95%E7%94%B2",
            "J_LEAGUE": "https://oddslike.cn/en/l/%E6%97%A5%E8%81%8C",
            "A_LEAGUE_MEN": "https://oddslike.cn/en/l/%E6%BE%B3%E8%B6%85",
        }
        if league in oddslike_urls:
            feeds.append({
                "name": "OddsLike historical odds",
                "provider": "oddslike",
                "refresh_interval_minutes": 720,
                "missing_retry_interval_minutes": 720,
                "url": oddslike_urls[league],
                "format": "html",
                "record_kind": "oddslike_history",
                "league_name": LEAGUES[league]["name"],
                "identity_only_date": True,
                "allow_finished_identity_only": True,
                "historical_only": True,
                "competition_scope": "adult_men_first_team",
                "data_categories": ["05_result_labels", "14_odds"],
                "provided_fields": {
                    "05_result_labels": ["full_time_score"],
                    "14_odds": ["publication_time_1x2_odds", "source_quote_date", "quote_time_status"],
                },
            })
        if league == "EFL_CHAMPIONSHIP":
            feeds.append({
                "name": "MinMaxxxer Betfair Exchange closing odds 2025-26",
                "provider": "minmaxxxer",
                "refresh_interval_minutes": 10080,
                "missing_retry_interval_minutes": 10080,
                "url": "https://huggingface.co/datasets/minmaxxxer/betfair-exchange-closing-odds-2025-26/resolve/main/betfair_exchange_closing_odds_2025_26.csv",
                "format": "csv",
                "record_kind": "minmaxxxer_betfair_closing_odds",
                "historical_only": True,
                "identity_only_date": True,
                "allow_finished_identity_only": True,
                "competition_scope": "adult_men_first_team",
                "data_categories": ["14_odds"],
                "provided_fields": {"14_odds": ["betfair_exchange_closing_1x2_odds", "closing_market_probabilities"]},
                "source_license": "CC-BY-4.0",
                "source_attribution": "MinMaxxxer, Betfair Exchange closing odds 2025-26",
                "source_description": "Last Betfair Exchange price before the match start; exact price timestamp is not published.",
                "league_filter": "EFL Championship",
            })
        # SportMonks (HTTP 403) and Understat (invalid JSON responses)
        # are intentionally removed from the public crawler registry.
        registry[league] = feeds
    return registry


def load_source_registry() -> dict[str, list[dict[str, Any]]]:
    """Load explicit per-league source definitions; no arbitrary URL discovery."""
    raw = os.getenv("FAP_CRAWLER_SOURCES_JSON", "")
    if not raw:
        return _default_public_registry()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SourceConfigError("FAP_CRAWLER_SOURCES_JSON is not valid JSON") from exc
    if not isinstance(value, dict):
        raise SourceConfigError("source registry must be an object keyed by league")
    registry: dict[str, list[dict[str, Any]]] = {}
    enabled_leagues = {key for key, cfg in LEAGUES.items() if cfg.get("dataset") and cfg.get("provider_collection_enabled") is True}
    for league, sources in value.items():
        league_key = str(league).upper()
        if league_key not in enabled_leagues:
            raise SourceConfigError(f"league {league_key} is not an enabled existing target league")
        if not isinstance(sources, list):
            raise SourceConfigError(f"sources for {league} must be a list")
        clean = []
        for source in sources:
            if not isinstance(source, dict):
                raise SourceConfigError(f"source entry for {league} must be an object")
            if not source.get("name") or not source.get("url") or source.get("format") not in {
                "csv", "json", "xml", "rss", "atom", "html", "footballtxt"
            }:
                raise SourceConfigError(f"source for {league} requires name, url and supported format")
            provider_identity = " ".join((str(source.get("provider", "")), str(source.get("name", "")), str(source.get("url", "")))).casefold().replace(" ", "")
            if any(marker.replace("_", "") .replace("-", "") in provider_identity.replace("_", "").replace("-", "") for marker in EXCLUDED_PUBLIC_CRAWLER_PROVIDER_MARKERS):
                # Excluded provider registrations are silently omitted from the active registry.
                continue
            if not isinstance(source.get("field_map", {}), dict):
                raise SourceConfigError(f"field_map for {league}/{source['name']} must be an object")
            clean.append(source)
        registry[league_key] = clean
    # This registry is for public-site crawling only. Authorized provider API
    # integrations (including Sportradar) are configured and executed separately.
    return registry


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "tr":
            self._row = []
        elif tag.lower() in {"td", "th"} and self._row is not None:
            self._cell = []

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data.strip())

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"td", "th"} and self._cell is not None and self._row is not None:
            self._row.append(" ".join(x for x in self._cell if x))
            self._cell = None
        elif tag.lower() == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None


def _xml_records(payload: bytes) -> list[dict[str, Any]]:
    root = ET.fromstring(payload)
    items = []
    for node in root.iter():
        if node.tag.split("}")[-1].lower() in {"item", "entry", "event", "match", "fixture"}:
            item = {child.tag.split("}")[-1]: (child.text or "").strip() for child in list(node)}
            if item:
                items.append(item)
    return items


def _footballtxt_records(payload: bytes, season: str | None = None) -> list[dict[str, Any]]:
    """Parse OpenFootball's plain-text schedule format without guessing kickoff times."""
    text = payload.decode("utf-8-sig", errors="replace")
    records: list[dict[str, Any]] = []
    current_date = None
    current_year = int(season[:4]) if season and season[:4].isdigit() else None
    previous_month = None
    date_re = re.compile(r"^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+([A-Z][a-z]{2})\s+(\d{1,2})(?:\s+(\d{4}))?$")
    months = {name: index for index, name in enumerate(
        ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), 1)}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", "=", "▪")):
            continue
        dm = date_re.match(line)
        if dm:
            month = months[dm.group(1)]
            day = int(dm.group(2))
            if dm.group(3):
                current_year = int(dm.group(3))
            elif current_year is not None and previous_month is not None and month < previous_month:
                current_year += 1
            previous_month = month
            if current_year is not None:
                try:
                    current_date = datetime(current_year, month, day).date().isoformat()
                except ValueError:
                    current_date = None
            continue
        if current_date is None or " v " not in line:
            continue
        time_value = None
        tm = re.match(r"^(\d{1,2}:\d{2})\s+(.+)$", line)
        if tm:
            time_value, line = tm.group(1), tm.group(2).strip()
        score_match = re.search(r"\s+(\d{1,2})-(\d{1,2})(?:\s+\((\d{1,2})-(\d{1,2})\))?$", line)
        score_values = [None, None, None, None]
        if score_match:
            score_values = [score_match.group(i) for i in range(1, 5)]
            line = line[:score_match.start()].strip()
        teams = line.split(" v ", 1)
        if len(teams) != 2:
            continue
        home, away = teams[0].strip(), teams[1].strip()
        if not home or not away:
            continue
        records.append({
            "date": current_date, "time": time_value, "home": home, "away": away,
            "ft_home": score_values[0], "ft_away": score_values[1],
            "ht_home": score_values[2], "ht_away": score_values[3],
        })
    return records


def _extract_odds_quotes(record: dict[str, Any], source_config: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract only explicitly mapped bookmaker quotes; never infer market or bookmaker."""
    odds_field = source_config.get("odds_field")
    if not odds_field:
        return []
    raw_quotes = record.get(odds_field)
    if isinstance(raw_quotes, dict):
        raw_quotes = [raw_quotes]
    if not isinstance(raw_quotes, list):
        return []
    output = []
    for quote in raw_quotes:
        if not isinstance(quote, dict):
            continue
        bookmaker = quote.get(source_config.get("odds_bookmaker_field", "bookmaker"))
        market_type = quote.get(source_config.get("odds_market_field", "market_type"))
        odds = quote.get(source_config.get("odds_values_field", "decimal_odds"))
        if not bookmaker or market_type not in {"european_1x2", "asian_handicap"} or not isinstance(odds, dict):
            continue
        output.append({
            "bookmaker": str(bookmaker),
            "market_type": str(market_type),
            "handicap_line": quote.get(source_config.get("odds_line_field", "handicap_line")),
            "decimal_odds": odds,
            "captured_at": quote.get(source_config.get("odds_timestamp_field", "captured_at")),
            "source_marks_opening": quote.get(source_config.get("odds_opening_field", "is_opening")) is True,
            "raw": quote,
        })
    return output


def _parse_oddslike_history_records(records: list[dict[str, Any]],
                                  source_config: dict[str, Any],
                                  league_key: str | None) -> list[dict[str, Any]]:
    """Parse OddsLike public competition archive rows; quote time is explicitly unknown."""
    output = []
    captured_at = datetime.now(timezone.utc).isoformat()
    league_name = source_config.get("league_name") or (
        LEAGUES.get(league_key, {}).get("name") if league_key else None
    )
    for record in records:
        if not isinstance(record, dict):
            continue
        values = {str(key).strip().casefold(): value for key, value in record.items()}
        date_value = str(values.get("date") or "").strip()
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_value):
            continue
        fixture = str(values.get("fixture") or "").strip()
        teams = re.split(r"\s+vs\.?\s+", fixture, maxsplit=1, flags=re.IGNORECASE)
        if len(teams) != 2:
            continue
        home, away = (team.strip() for team in teams)
        if not home or not away:
            continue
        odds_text = str(values.get("odds h/d/a") or values.get("odds") or "")
        odds_values = re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?", odds_text)
        if len(odds_values) < 3:
            continue
        try:
            odds = {
                "home": float(odds_values[0]),
                "draw": float(odds_values[1]),
                "away": float(odds_values[2]),
            }
        except (TypeError, ValueError):
            continue
        score_text = str(values.get("score") or "").strip()
        score_match = re.search(r"(\d+)\s*[:–-]\s*(\d+)", score_text)
        home_score = int(score_match.group(1)) if score_match else None
        away_score = int(score_match.group(2)) if score_match else None
        match_id = f"oddslike:{league_key or 'unknown'}:{date_value}:{home.casefold()}:{away.casefold()}"
        output.append({
            "source_record_id": match_id,
            "source_match_id": match_id,
            "match_id": match_id,
            "competition": league_name,
            "source_competition_label": values.get("competition"),
            "competition_category": "adult_men_first_team",
            "is_adult_competition": True,
            "home_team": home,
            "away_team": away,
            "home_team_name_en": home,
            "away_team_name_en": away,
            "match_date": date_value,
            "match_status": "finished" if score_match else "unknown",
            "historical_only": True,
            "identity_only_date": True,
            "result_label": {
                "home_score": home_score,
                "away_score": away_score,
                "half_home_score": None,
                "half_away_score": None,
            },
            "_odds_quotes": [{
                "bookmaker": "OddsLike archive (bookmaker unspecified)",
                "market_type": "european_1x2",
                "handicap_line": None,
                "decimal_odds": odds,
                "captured_at": captured_at,
                "source_marks_opening": False,
                "raw": {
                    "source": "OddsLike",
                    "source_quote_timestamp": None,
                    "source_quote_date": date_value,
                    "quote_time_status": "not_exposed_by_source",
                    "quote_stage": "publication_time",
                    "raw_odds_text": odds_text,
                    "source_url": source_config.get("url"),
                },
            }],
            "source_quote_date": date_value,
            "quote_time_status": "not_exposed_by_source",
            "source_url": source_config.get("url"),
            "source_fields": sorted(str(key) for key in record.keys()),
            "feature_scope": "historical_result_and_publication_odds_reference_only",
        })
    return output


def _parse_oddshistory_html(payload: bytes, source_config: dict[str, Any],
                            league_key: str | None) -> list[dict[str, Any]]:
    """Parse Odds History public upcoming-fixture table; keep opening and live prices distinct."""
    if not league_key:
        return []
    parser = _TableParser()
    parser.feed(payload.decode("utf-8", errors="replace"))
    tz = ZoneInfo(source_config.get("timezone", "UTC"))
    now = datetime.now(timezone.utc)
    month_numbers = {name: i for i, name in enumerate(
        ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), 1)}
    output: list[dict[str, Any]] = []
    for cells in parser.rows:
        if len(cells) < 5:
            continue
        kickoff_text = str(cells[0]).strip()
        match_text = str(cells[1]).strip()
        date_match = re.search(
            r"(?:(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+)?(\d{1,2})\s+([A-Z][a-z]{2})\s+(\d{1,2}):(\d{2})",
            kickoff_text,
        )
        if not date_match or " v " not in match_text:
            continue
        day, month_name, hour, minute = date_match.groups()
        month = month_numbers.get(month_name)
        if not month:
            continue
        local_now = now.astimezone(tz)
        year = local_now.year
        try:
            local_kickoff = datetime(year, month, int(day), int(hour), int(minute), tzinfo=tz)
            if local_kickoff < local_now - timedelta(days=180):
                local_kickoff = local_kickoff.replace(year=year + 1)
            elif local_kickoff > local_now + timedelta(days=180):
                local_kickoff = local_kickoff.replace(year=year - 1)
        except ValueError:
            continue
        if local_kickoff <= local_now:
            continue
        teams = re.split(r"\s+v\s+", match_text, maxsplit=1, flags=re.I)
        if len(teams) != 2:
            continue
        home, away = (part.strip() for part in teams)
        if not home or not away:
            continue
        captured_at = now.isoformat()
        quotes: list[dict[str, Any]] = []

        # Each market cell presents opening values -> latest observed values.
        ah_parts = re.split(r"→|->", str(cells[2]))
        ah_values = []
        for part in ah_parts[:2]:
            found = re.search(r"([+-]?\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", part)
            ah_values.append(found.groups() if found else None)
        if len(ah_values) == 2 and all(ah_values):
            for idx, (line, home_price, away_price) in enumerate(ah_values):
                quotes.append({
                    "bookmaker": "Pinnacle", "market_type": "asian_handicap",
                    "handicap_line": line, "decimal_odds": {"home": home_price, "away": away_price},
                    "captured_at": captured_at, "source_marks_opening": idx == 0,
                    "raw": {"market_cell": cells[2], "price_role": "opening" if idx == 0 else "current",
                            "source_page_refresh_interval_minutes": source_config.get("published_refresh_interval_minutes"),
                            "freshness_basis": "published_page_refresh_cadence" if source_config.get("published_refresh_interval_minutes") else None},
                })

        # The 1X2 cell likewise contains opening H/D/A followed by latest H/D/A.
        euro_parts = re.split(r"→|->", str(cells[4]))
        euro_values = [re.findall(r"\d+(?:\.\d+)?", part)[:3] for part in euro_parts[:2]]
        if len(euro_values) == 2 and all(len(values) == 3 for values in euro_values):
            for idx, values in enumerate(euro_values):
                quotes.append({
                    "bookmaker": "Pinnacle", "market_type": "european_1x2",
                    "handicap_line": None,
                    "decimal_odds": {"home": values[0], "draw": values[1], "away": values[2]},
                    "captured_at": captured_at, "source_marks_opening": idx == 0,
                    "raw": {"market_cell": cells[4], "price_role": "opening" if idx == 0 else "current",
                            "source_page_refresh_interval_minutes": source_config.get("published_refresh_interval_minutes"),
                            "freshness_basis": "published_page_refresh_cadence" if source_config.get("published_refresh_interval_minutes") else None},
                })
        if not quotes:
            continue
        kickoff_utc = local_kickoff.astimezone(timezone.utc).isoformat()
        match_date = local_kickoff.date().isoformat()
        output.append({
            "source_record_id": f"oddshistory:{league_key}:{match_date}:{home}:{away}",
            "match_id": f"oddshistory:{league_key}:{match_date}:{home}:{away}",
            "competition": league_key, "match_date": match_date,
            "home_team": home, "away_team": away, "kickoff_utc": kickoff_utc,
            "match_status": "scheduled", "is_adult_competition": True,
            "competition_category": "adult_men_first_team",
            "timezone": source_config.get("timezone", "UTC"),
            "_odds_quotes": quotes,
            "_data_categories": ["14_odds", "15_market_movement"],
            "_provider_fields": ["kickoff", "match", "asian_handicap", "over_under", "european_1x2"],
        })
    return output


def _parse_open_matchday_records(records: list[dict[str, Any]], source_config: dict[str, Any],
                                 league_key: str | None) -> list[dict[str, Any]]:
    """Normalize Open-Matchday CSV files while keeping post-match facts out of pre-match fields."""
    kind = source_config.get("record_kind")
    if not league_key:
        return []
    output: list[dict[str, Any]] = []

    def identity(record: dict[str, Any]) -> tuple[str, str, str]:
        date_value = str(record.get("date") or "")[:10]
        home = str(record.get("home") or "").strip()
        away = str(record.get("away") or "").strip()
        return date_value, home, away

    def make_id(date_value: str, home: str, away: str) -> str:
        return f"{league_key}:{date_value}:{_team_key(home)}:{_team_key(away)}"

    if kind == "results_stats":
        for record in records:
            date_value, home, away = identity(record)
            if not (date_value and home and away):
                continue
            def num(field):
                value = record.get(field)
                if value in (None, ""):
                    return None
                try:
                    return float(value) if "." in str(value) else int(value)
                except (TypeError, ValueError):
                    return None
            stats = {
                "shots": {"home": num("home_shots"), "away": num("away_shots")},
                "shots_on_target": {"home": num("home_target"), "away": num("away_target")},
                "fouls": {"home": num("home_fouls"), "away": num("away_fouls")},
                "corners": {"home": num("home_corners"), "away": num("away_corners")},
                "yellow_cards": {"home": num("home_yellow"), "away": num("away_yellow")},
                "red_cards": {"home": num("home_red"), "away": num("away_red")},
                "possession": {"home": num("home_possession"), "away": num("away_possession")},
                "blocked_shots": {"home": num("home_blocked_shots"), "away": num("away_blocked_shots")},
                "offsides": {"home": num("home_offsides"), "away": num("away_offsides")},
                "saves": {"home": num("home_saves"), "away": num("away_saves")},
                "passes": {"home": num("home_passes"), "away": num("away_passes")},
                "pass_completion_rate": {
                    "home": round(num("home_passes_acc") / num("home_passes") * 100, 2) if num("home_passes_acc") is not None and num("home_passes") not in (None, 0) else None,
                    "away": round(num("away_passes_acc") / num("away_passes") * 100, 2) if num("away_passes_acc") is not None and num("away_passes") not in (None, 0) else None,
                },
                "crosses": {"home": num("home_crosses"), "away": num("away_crosses")},
                "tackles": {"home": num("home_tackles"), "away": num("away_tackles")},
                "interceptions": {"home": num("home_interceptions"), "away": num("away_interceptions")},
                "crosses_completed": {"home": num("home_crosses_acc"), "away": num("away_crosses_acc")},
                "xg": {"home": num("home_xg"), "away": num("away_xg")},
                "xgot": {"home": num("home_xgot"), "away": num("away_xgot")},
                "xa": {"home": num("home_xa"), "away": num("away_xa")},
                "big_chances": {"home": num("home_big_chances"), "away": num("away_big_chances")},
                "box_shots": {"home": num("home_box_shots"), "away": num("away_box_shots")},
                "box_touches": {"home": num("home_box_touches"), "away": num("away_box_touches")},
            }
            stats = {key: value for key, value in stats.items()
                     if any(v is not None for v in value.values())}
            home_score, away_score = num("ft_home"), num("ft_away")
            ht_home, ht_away = num("ht_home"), num("ht_away")
            output.append({
                "source_record_id": make_id(date_value, home, away),
                "source_match_id": make_id(date_value, home, away),
                "match_id": make_id(date_value, home, away),
                "competition": LEAGUES[league_key]["name"],
                "competition_category": "adult_men_first_team",
                "is_adult_competition": True,
                "home_team": home, "away_team": away, "match_date": date_value,
                # This is a completed-match result/statistics record and is eligible
                # for historical training after cross-source identity and quality checks.
                # Only event/player supplemental exports remain historical_only.
                "historical_only": False,
                "match_status": "finished" if home_score is not None and away_score is not None else "scheduled",
                "result_label": {
                    "home_score": home_score, "away_score": away_score,
                    "half_home_score": ht_home, "half_away_score": ht_away,
                },
                "postmatch_team_stats": stats if home_score is not None and away_score is not None else {},
                "goal_minutes": record.get("goal_minutes"),
                "source_fields": sorted(record.keys()),
                "feature_scope": "post_match_labels_and_statistics_only",
            })
        return output

    if kind == "goal_events":
        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for record in records:
            date_value, home, away = identity(record)
            if not (date_value and home and away):
                continue
            try:
                minute = int(record.get("minute"))
            except (TypeError, ValueError):
                continue
            event = {
                "minute": minute,
                "score_home": int(record["score_home"]) if record.get("score_home") not in (None, "") else None,
                "score_away": int(record["score_away"]) if record.get("score_away") not in (None, "") else None,
                "scorer": record.get("scorer") or None,
                "side": record.get("side") or None,
                "assist": record.get("assist") or None,
                "type": record.get("type") or None,
            }
            grouped.setdefault((date_value, home, away), []).append(event)
        for (date_value, home, away), events in grouped.items():
            events.sort(key=lambda item: item["minute"])
            output.append({
                "source_record_id": make_id(date_value, home, away),
                "match_id": make_id(date_value, home, away),
                "competition": LEAGUES[league_key]["name"],
                "competition_category": "adult_men_first_team",
                "is_adult_competition": True,
                "home_team": home, "away_team": away, "match_date": date_value,
                "historical_only": True, "match_status": "event_detail",
                "goal_events": events,
                "feature_scope": "post_match_event_timeline_only",
            })
        return output

    if kind == "player_box_scores":
        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for record in records:
            date_value, home, away = identity(record)
            if not (date_value and home and away):
                continue
            player = {
                "player_id": record.get("player_id") or None,
                "name": record.get("name") or None,
                "team": record.get("team") or None,
                "side": record.get("side") or None,
                "position": record.get("position") or None,
                "starter": str(record.get("starter", "")).strip() == "1",
            }
            for field in ("minutes", "goals", "assists", "shots", "sot", "fouls_committed",
                          "fouls_suffered", "yellow", "red", "own_goals", "saves",
                          "goals_conceded", "shots_faced", "key_passes", "crosses",
                          "tackles", "interceptions", "clearances", "blocks", "xg", "xa", "rating"):
                try:
                    raw_value = record.get(field)
                    if raw_value in (None, ""):
                        player[field] = None
                    elif field in {"rating", "xg", "xa"}:
                        player[field] = float(raw_value)
                    else:
                        player[field] = int(float(raw_value))
                except (TypeError, ValueError):
                    player[field] = None
            grouped.setdefault((date_value, home, away), []).append(player)
        for (date_value, home, away), players in grouped.items():
            output.append({
                "source_record_id": make_id(date_value, home, away),
                "match_id": make_id(date_value, home, away),
                "competition": LEAGUES[league_key]["name"],
                "competition_category": "adult_men_first_team",
                "is_adult_competition": True,
                "home_team": home, "away_team": away, "match_date": date_value,
                "historical_only": True, "match_status": "player_detail",
                "postmatch_player_stats": players,
                "feature_scope": "post_match_player_box_scores_only",
            })
        return output

    if kind == "odds_fixture_index":
        for record in records:
            date_value, home, away = identity(record)
            kickoff = record.get("kickoff_utc")
            if not (home and away and kickoff):
                continue
            output.append({
                "source_record_id": str(record.get("match_id") or make_id(date_value, home, away)),
                "openmatchday_match_id": str(record.get("match_id") or ""),
                "match_id": str(record.get("match_id") or ""),
                "event_id": record.get("event_id"),
                "competition": LEAGUES[league_key]["name"],
                "competition_category": "adult_men_first_team",
                "is_adult_competition": True,
                "home_team": home, "away_team": away, "match_date": date_value,
                "kickoff_utc": kickoff, "match_status": "scheduled",
                "odds_update_utc": record.get("update_utc"),
                "bookmaker_count": record.get("n_books"),
                "feature_scope": "prematch_market_observation",
            })
        return output

    if kind == "odds_1x2":
        grouped_quotes: dict[str, list[dict[str, Any]]] = {}
        for record in records:
            match_id, bookmaker = record.get("match_id"), record.get("bookmaker")
            if not (match_id and bookmaker):
                continue
            try:
                current = {key: float(record[key]) for key in ("home", "draw", "away")}
                opening = {key: float(record[f"{key}_open"]) for key in ("home", "draw", "away")}
            except (TypeError, ValueError, KeyError):
                continue
            quotes = [
                {
                    "bookmaker": str(bookmaker), "market_type": "european_1x2",
                    "handicap_line": None, "decimal_odds": opening, "captured_at": None,
                    "source_marks_opening": True,
                    "raw": {"price_role": "opening", "source_opening_timestamp": None},
                },
                {
                    "bookmaker": str(bookmaker), "market_type": "european_1x2",
                    "handicap_line": None, "decimal_odds": current, "captured_at": None,
                    "source_marks_opening": False,
                    "raw": {"price_role": "current", "source_quote_timestamp": None},                },
            ]
            grouped_quotes.setdefault(str(match_id), []).extend(quotes)
        for match_id, quotes in grouped_quotes.items():
            output.append({
                "source_record_id": f"{match_id}:1x2",
                "openmatchday_match_id": match_id,
                "match_id": match_id,
                "_odds_quotes": quotes,
                "feature_scope": "prematch_odds_only",
            })
        return output

    if kind == "odds_markets":
        # Keep compact aggregated opening/current quotes; do not retain a second
        # raw selection matrix in CrawlerRecord payloads (it exceeded 512 MiB).
        # Keep core full-time markets; skip the large correct-score and split-period matrices.
        market_map = {
            "asian_handicap": "asian_handicap",
            "european_handicap": "european_handicap",
            "over_under": "over_under",
            "both_teams_to_score": "both_teams_to_score",
            "draw_no_bet": "draw_no_bet",
            "double_chance": "double_chance",
        }
        grouped: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for record in records:
            match_id = str(record.get("match_id") or "")
            bookmaker = str(record.get("bookmaker") or "")
            market = str(record.get("market") or "").strip().lower()
            scope = str(record.get("scope") or "").strip().lower()
            if not match_id or not bookmaker or scope != "full_time" or market not in market_map:
                continue
            market_type = market_map[market]
            line = str(record.get("line") or "").strip()
            key = (match_id, bookmaker, market_type, line)
            bucket = grouped.setdefault(key, {"current": {}, "opening": {}})
            selection = str(record.get("selection") or "").strip().lower()
            if not selection:
                continue
            for field, target in (("odds", "current"), ("odds_open", "opening")):
                try:
                    price = float(record.get(field))
                except (TypeError, ValueError):
                    continue
                if price > 1:
                    bucket[target][selection] = price
        match_groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for (match_id, bookmaker, market_type, line), bucket in grouped.items():
            quotes = []
            for role, values, is_opening in (
                ("opening", bucket["opening"], True), ("current", bucket["current"], False)
            ):
                if len(values) < 2:
                    continue
                quotes.append({
                    "bookmaker": bookmaker, "market_type": market_type,
                    "handicap_line": line or None, "decimal_odds": values,
                    "captured_at": None, "source_marks_opening": is_opening,
                    "raw": {"market": market_type, "scope": "full_time",
                            "market_line": line or None, "price_role": role,
                            "source_quote_timestamp": None},
                })
            if not quotes:
                continue
            match_bucket = match_groups.setdefault(match_id, {"quotes": []})
            match_bucket["quotes"].extend(quotes)
        for match_id, match_bucket in match_groups.items():
            output.append({
                "source_record_id": f"{match_id}:markets",
                "openmatchday_match_id": match_id, "match_id": match_id,
                "_odds_quotes": match_bucket["quotes"],
                "feature_scope": "prematch_market_observation",
            })
        return output
    return []


def _sm_data(value: Any) -> Any:
    if isinstance(value, dict) and isinstance(value.get("data"), (dict, list)):
        return value["data"]
    return value


def _sm_name(value: Any) -> str | None:
    value = _sm_data(value)
    if isinstance(value, list):
        value = value[0] if value else None
    if isinstance(value, dict):
        value = value.get("name") or value.get("display_name") or value.get("full_name")
    return str(value) if value not in (None, "") else None


def _sm_number(value: Any) -> float | None:
    if isinstance(value, dict):
        value = value.get("value", value.get("total", value.get("percentage")))
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _sm_timestamp(value: Any) -> str | None:
    if value in (None, ""):
        return None
    try:
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(float(value), tz=timezone.utc).isoformat()
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc).isoformat()
    except (TypeError, ValueError, OSError):
        return None


def _parse_understat_match_records(records: list[dict[str, Any]], source_config: dict[str, Any], league_key: str | None) -> list[dict[str, Any]]:
    if not league_key:
        return []
    output = []
    for record in records:
        if not isinstance(record, dict): continue
        meta = record.get("match_meta") if isinstance(record.get("match_meta"), dict) else {}
        teams = record.get("league_teams") if isinstance(record.get("league_teams"), dict) else {}
        match_data = record.get("match_data") if isinstance(record.get("match_data"), dict) else {}
        match_id = meta.get("id")
        home_obj = meta.get("h") if isinstance(meta.get("h"), dict) else {}
        away_obj = meta.get("a") if isinstance(meta.get("a"), dict) else {}
        home_team_obj = teams.get(str(home_obj.get("id"))) if isinstance(teams.get(str(home_obj.get("id"))), dict) else {}
        away_team_obj = teams.get(str(away_obj.get("id"))) if isinstance(teams.get(str(away_obj.get("id"))), dict) else {}
        home = home_obj.get("title") or home_team_obj.get("title")
        away = away_obj.get("title") or away_team_obj.get("title")
        match_datetime = str(meta.get("datetime") or meta.get("date") or "")
        match_date = match_datetime[:10]
        is_result = meta.get("isResult") is True or str(meta.get("isResult") or "").lower() in {"true", "1"}
        if not match_id or not home or not away or not match_date or not is_result:
            continue
        goals = meta.get("goals") if isinstance(meta.get("goals"), dict) else {}
        try:
            home_score = int(goals.get("h", meta.get("home_score"))) if goals.get("h", meta.get("home_score")) is not None else None
            away_score = int(goals.get("a", meta.get("away_score"))) if goals.get("a", meta.get("away_score")) is not None else None
        except (TypeError, ValueError):
            home_score = away_score = None
        if home_score is None or away_score is None:
            continue
        shot_groups = match_data.get("shots") if isinstance(match_data.get("shots"), dict) else {}
        shot_map = []
        for side_key, side in (("h", "home"), ("a", "away")):
            shots = shot_groups.get(side_key) if isinstance(shot_groups.get(side_key), list) else []
            for shot in shots:
                if not isinstance(shot, dict): continue
                x_raw = shot.get("X") if shot.get("X") is not None else shot.get("x")
                y_raw = shot.get("Y") if shot.get("Y") is not None else shot.get("y")
                x = _sm_number(x_raw)
                y = _sm_number(y_raw)
                if x is None or y is None: continue
                result = str(shot.get("result") or "")
                end_x = _sm_number(shot.get("endX"))
                end_y = _sm_number(shot.get("endY"))
                goal_location = {"x": end_x, "y": end_y} if end_x is not None and end_y is not None else None
                xg_raw = shot.get("xG") if shot.get("xG") is not None else shot.get("xg")
                assist_player = shot.get("player_assisted")
                if str(assist_player or "").strip().casefold() in {"", "none", "null"}: assist_player = None
                shot_map.append({
                    "x": x, "y": y, "shot_location": {"x": x, "y": y}, "goal_location": goal_location,
                    "shot_foot_or_head": shot.get("shotType"),
                    "shot_scored": result.casefold() == "goal",
                    "shot_blocked": result.casefold() == "blockedshot",
                    "shot_zone": shot.get("situation"), "shot_xg": _sm_number(xg_raw),
                    "shot_assist_player": assist_player,
                    "player": shot.get("player"), "side": side, "minute": shot.get("minute"),
                })
        if not shot_map:
            continue
        output.append({
            "source_record_id": f"understat:{match_id}", "match_id": f"understat:{match_id}",
            "_source_url": f"https://understat.com/getMatchData/{match_id}",
            "provider_match_id": f"understat:{match_id}", "competition": source_config.get("league_name") or league_key,
            "competition_category": "adult_men_first_team", "is_adult_competition": True,
            "home_team": str(home), "away_team": str(away), "match_date": match_date,
            "historical_only": True, "match_status": "finished",
            "result_label": {"home_score": home_score, "away_score": away_score},
            "shot_map": shot_map, "_data_categories": list(source_config.get("data_categories") or ["19_shot_map"]),
            "_provider_fields": ["match_meta", "shots", "rosters", "tmpl"],
            "feature_scope": "post_match_shot_map_only",
        })
    return output

def _parse_sportmonks_fixture_records(records: list[dict[str, Any]], source_config: dict[str, Any], league_key: str | None) -> list[dict[str, Any]]:
    if not league_key:
        return []
    aliases = source_config.get("league_aliases") or [source_config.get("league_name")]
    expected_names = {_team_key(name) for name in aliases if name}
    output = []
    now = datetime.now(timezone.utc)
    for fixture in records:
        if not isinstance(fixture, dict):
            continue
        league_name = _sm_name(fixture.get("league"))
        if expected_names and league_name and _team_key(league_name) not in expected_names:
            continue
        participants = _sm_data(fixture.get("participants"))
        participants = participants if isinstance(participants, list) else []
        home_obj = next((p for p in participants if isinstance(p, dict) and str((p.get("meta") or {}).get("location") or p.get("location") or "").lower() == "home"), None)
        away_obj = next((p for p in participants if isinstance(p, dict) and str((p.get("meta") or {}).get("location") or p.get("location") or "").lower() == "away"), None)
        home, away = _sm_name(home_obj), _sm_name(away_obj)
        if not home or not away:
            continue
        kickoff = _sm_timestamp(fixture.get("starting_at_timestamp") or fixture.get("starting_at"))
        if not kickoff:
            continue
        kickoff_dt = datetime.fromisoformat(kickoff)
        match_date = kickoff_dt.date().isoformat()
        home_id = str(home_obj.get("id")) if home_obj.get("id") is not None else None
        away_id = str(away_obj.get("id")) if away_obj.get("id") is not None else None
        side_by_id = {home_id: "home", away_id: "away"}
        odds_items = _sm_data(fixture.get("odds"))
        odds_items = odds_items if isinstance(odds_items, list) else []
        market_ids = {1: "european_1x2", 4: "over_under", 6: "asian_handicap", 80: "over_under"}
        groups = {}
        raw_market_quotes = []
        for odd in odds_items:
            if not isinstance(odd, dict) or odd.get("stopped") is True:
                continue
            market_obj = _sm_data(odd.get("market"))
            bookmaker_obj = _sm_data(odd.get("bookmaker"))
            market_id = odd.get("market_id") or (market_obj.get("id") if isinstance(market_obj, dict) else None)
            market_name = (_sm_name(market_obj) or odd.get("market_description") or "").lower()
            market_type = market_ids.get(int(market_id)) if str(market_id or "").isdigit() else None
            if market_type is None:
                if "asian handicap" in market_name: market_type = "asian_handicap"
                elif "over/under" in market_name or "over under" in market_name: market_type = "over_under"
                elif "3way" in market_name or "3-way" in market_name or "match winner" in market_name or "result" in market_name: market_type = "european_1x2"
            if market_type not in {"european_1x2", "over_under", "asian_handicap"}:
                continue
            bookmaker = _sm_name(bookmaker_obj) or odd.get("bookmaker_name")
            bookmaker_id = odd.get("bookmaker_id") or (bookmaker_obj.get("id") if isinstance(bookmaker_obj, dict) else None)
            label = str(odd.get("label") or odd.get("name") or "").strip().lower()
            selection = ("home" if label in {"home", "1", "team 1"} else "draw" if label in {"draw", "x"} else "away" if label in {"away", "2", "team 2"} else "over" if "over" in label else "under" if "under" in label else None)
            price = _sm_number(odd.get("dp3") or odd.get("value"))
            if not selection or price is None or price <= 1:
                continue
            line_raw = odd.get("handicap") if market_type == "asian_handicap" else odd.get("total") if market_type == "over_under" else None
            line = str(line_raw).strip() if line_raw not in (None, "") else ""
            key = (str(bookmaker or ""), market_type, line)
            bucket = groups.setdefault(key, {"odds": {}, "timestamps": [], "market_id": market_id, "bookmaker_id": bookmaker_id, "market_name": market_name})
            bucket["odds"][selection] = price
            stamp = _sm_timestamp(odd.get("latest_bookmaker_update") or odd.get("updated_at") or odd.get("created_at"))
            if stamp: bucket["timestamps"].append(stamp)
            raw_market_quotes.append({"bookmaker": bookmaker, "bookmaker_id": bookmaker_id, "market": market_type, "scope": "full_time", "line": line or None, "selection": selection, "odds": price, "captured_at": stamp})
        odds_quotes = []
        for (bookmaker, market_type, line), bucket in groups.items():
            required = {"home", "draw", "away"} if market_type == "european_1x2" else {"over", "under"} if market_type == "over_under" else {"home", "away"}
            if not bookmaker or not required.issubset(bucket["odds"]):
                continue
            captured_at = max(bucket["timestamps"]) if bucket["timestamps"] else None
            odds_quotes.append({"bookmaker": bookmaker, "market_type": market_type, "handicap_line": line or None, "decimal_odds": bucket["odds"], "captured_at": captured_at, "source_marks_opening": False, "raw": {"market_id": bucket["market_id"], "bookmaker_id": bucket["bookmaker_id"], "market_name": bucket["market_name"], "source_quote_timestamp": captured_at}})
        venue = _sm_data(fixture.get("venue"))
        venue = venue if isinstance(venue, dict) else {}
        referee_items = _sm_data(fixture.get("referees"))
        referee_items = referee_items if isinstance(referee_items, list) else []
        referee_candidates = [item for item in referee_items if isinstance(item, dict)]
        referee_entry = next((item for item in referee_candidates if "main" in (_sm_name(item.get("type")) or "").lower()), None)
        referee_entry = referee_entry or next((item for item in referee_candidates if "referee" in (_sm_name(item.get("type")) or "").lower()), None)
        referee_entry = referee_entry or (referee_candidates[0] if referee_candidates else {})
        referee = _sm_data(referee_entry.get("referee")) if isinstance(referee_entry, dict) else {}
        referee = referee if isinstance(referee, dict) else {}
        lineups = _sm_data(fixture.get("lineups"))
        lineups = lineups if isinstance(lineups, list) else []
        expected_lineups = _sm_data(fixture.get("expectedLineups"))
        expected_lineups = expected_lineups if isinstance(expected_lineups, list) else []
        starting_xi, substitutes, player_positions, shirt_numbers, captains, player_rows, lineup_times = [], [], [], [], [], [], []
        starting_counts = {"home": 0, "away": 0}
        formation_by_side = {}
        for entry in lineups:
            if not isinstance(entry, dict): continue
            player_obj = _sm_data(entry.get("player"))
            player_obj = player_obj if isinstance(player_obj, dict) else {}
            player_name = _sm_name(player_obj) or entry.get("player_name") or entry.get("name")
            if not player_name: continue
            type_name = (_sm_name(entry.get("type")) or "").lower()
            formation_field = entry.get("formation_field") or entry.get("formation_position")
            is_starting = "start" in type_name or bool(formation_field) or entry.get("is_starting") is True
            is_substitute = "sub" in type_name or entry.get("is_substitute") is True
            side = side_by_id.get(str(entry.get("participant_id") or ""))
            position = _sm_name(entry.get("position")) or entry.get("position_name")
            shirt = entry.get("jersey_number") or entry.get("shirt_number")
            player_row = {"player_id": player_obj.get("id") or entry.get("player_id"), "name": str(player_name), "team": home if side == "home" else away if side == "away" else None, "side": side, "position": position, "starter": bool(is_starting), "minutes": _sm_number(entry.get("minutes")), "goals": _sm_number(entry.get("goals")), "assists": _sm_number(entry.get("assists")), "shots": _sm_number(entry.get("shots")), "key_passes": _sm_number(entry.get("key_passes")), "crosses": _sm_number(entry.get("crosses")), "tackles": _sm_number(entry.get("tackles")), "interceptions": _sm_number(entry.get("interceptions")), "clearances": _sm_number(entry.get("clearances")), "blocks": _sm_number(entry.get("blocks")), "saves": _sm_number(entry.get("saves")), "xg": _sm_number(entry.get("xg")), "xa": _sm_number(entry.get("xa")), "rating": _sm_number(entry.get("rating"))}
            detail_items = _sm_data(entry.get("details"))
            for detail in detail_items if isinstance(detail_items, list) else []:
                if not isinstance(detail, dict): continue
                detail_name = (_sm_name(detail.get("type")) or detail.get("type_name") or "").lower()
                detail_field = {"minutes": "minutes", "goals": "goals", "assists": "assists", "shots": "shots", "key passes": "key_passes", "crosses": "crosses", "tackles": "tackles", "total tackles": "tackles", "interceptions": "interceptions", "total interceptions": "interceptions", "clearances": "clearances", "blocks": "blocks", "saves": "saves", "expected goals": "xg", "xg": "xg", "expected assists": "xa", "xa": "xa", "rating": "rating"}.get(detail_name)
                detail_value = _sm_number(detail.get("data") or detail.get("value"))
                if detail_field and detail_value is not None: player_row[detail_field] = detail_value
            player_rows.append(player_row)
            lineup_player = {"player": str(player_name), "team": home if side == "home" else away if side == "away" else None, "side": side, "position": position}
            if is_starting:
                starting_xi.append(lineup_player)
                if side in starting_counts: starting_counts[side] += 1
            elif is_substitute:
                substitutes.append(lineup_player)
            if position: player_positions.append({"player": player_name, "position": position, "side": side})
            if shirt not in (None, ""): shirt_numbers.append({"player": player_name, "number": shirt, "side": side})
            if entry.get("captain") is True or entry.get("is_captain") is True: captains.append({"player": str(player_name), "side": side})
            stamp = _sm_timestamp(entry.get("published_at") or entry.get("confirmed_at"))
            if stamp: lineup_times.append(stamp)
        expected_names = []
        for entry in expected_lineups:
            if not isinstance(entry, dict): continue
            player_obj = _sm_data(entry.get("player"))
            name = _sm_name(player_obj) or entry.get("name")
            side = side_by_id.get(str(entry.get("participant_id") or ""))
            if name: expected_names.append({"player": str(name), "side": side})
        sidelined = _sm_data(fixture.get("sidelined"))
        sidelined = sidelined if isinstance(sidelined, list) else []
        absent = []
        for item in sidelined:
            if not isinstance(item, dict):
                continue
            sideline_obj = _sm_data(item.get("sideline"))
            sideline_obj = sideline_obj if isinstance(sideline_obj, dict) else {}
            participant_obj = _sm_data(item.get("participant"))
            participant_obj = participant_obj if isinstance(participant_obj, dict) else {}
            player_obj = _sm_data(item.get("player")) or _sm_data(sideline_obj.get("player")) or _sm_data(participant_obj.get("player")) or participant_obj
            absent.append({"player": _sm_name(player_obj) or item.get("player_name"), "reason": _sm_name(item.get("type")) or _sm_name(sideline_obj.get("type")) or _sm_name(sideline_obj.get("category")) or item.get("category"), "status": sideline_obj.get("description") or item.get("description") or item.get("status"), "start_date": item.get("start_date"), "end_date": item.get("end_date")})
        stats_items = _sm_data(fixture.get("statistics"))
        stats_items = stats_items if isinstance(stats_items, list) else []
        stat_map = {"ball possession": "possession", "possession": "possession", "total shots": "shots", "shots": "shots", "shots on target": "shots_on_target", "passes": "passes", "passes accuracy": "pass_completion_rate", "pass accuracy": "pass_completion_rate", "fouls": "fouls", "corners": "corners", "offsides": "offsides", "yellow cards": "yellow_cards", "red cards": "red_cards", "expected goals": "xg", "xg": "xg", "tackles": "tackles", "interceptions": "interceptions", "blocked shots": "blocked_shots", "saves": "saves", "crosses": "crosses", "accurate crosses": "crosses_completed", "crosses accuracy": "cross_completion_rate", "big chances": "big_chances", "shots inside box": "box_shots", "shots inside the box": "box_shots", "touches in opposition box": "box_touches", "expected goals on target": "xgot", "xgot": "xgot", "expected assists": "xa", "xa": "xa"}
        team_stats = {}
        for stat in stats_items:
            if not isinstance(stat, dict): continue
            field = stat_map.get((_sm_name(stat.get("type")) or stat.get("type_name") or "").lower())
            side = side_by_id.get(str(stat.get("participant_id") or ""))
            stat_value = stat.get("data") if stat.get("data") is not None else stat.get("value")
            value = _sm_number(stat_value)
            if field and side and value is not None: team_stats.setdefault(field, {})[side] = value
        events = _sm_data(fixture.get("events"))
        events = events if isinstance(events, list) else []
        event_rows = []
        for index, event in enumerate(events):
            if not isinstance(event, dict): continue
            player = _sm_data(event.get("player"))
            related = _sm_data(event.get("related_player"))
            player_name = _sm_name(player) or event.get("player_name")
            related_name = _sm_name(related) or event.get("related_player_name")
            minute = event.get("minute") or event.get("sort_order")
            try: minute = int(minute) if minute is not None else None
            except (TypeError, ValueError): minute = None
            event_rows.append({"minute": minute, "extra_minute": event.get("extra_minute"), "scorer": player_name, "player": player_name, "assist": related_name, "side": side_by_id.get(str(event.get("participant_id") or "")), "type": _sm_name(event.get("type")) or event.get("type_name") or event.get("info") or "event", "event_sequence": index + 1, "result": event.get("result")})
        coordinates = _sm_data(fixture.get("ballCoordinates"))
        coordinates = coordinates if isinstance(coordinates, list) else []
        shot_map = []
        for point in coordinates:
            if not isinstance(point, dict): continue
            type_name = (_sm_name(point.get("type")) or point.get("type_name") or "").lower()
            if "shot" not in type_name and point.get("is_shot") is not True: continue
            x, y = _sm_number(point.get("x")), _sm_number(point.get("y"))
            if x is not None and y is not None:
                shot_map.append({"x": x, "y": y, "shot_location": {"x": x, "y": y}, "goal_location": point.get("goal_location"), "shot_foot_or_head": point.get("body_part"), "shot_scored": point.get("is_goal"), "shot_blocked": point.get("is_blocked"), "shot_zone": point.get("zone"), "shot_xg": _sm_number(point.get("xg") or point.get("probability")), "shot_assist_player": _sm_name(_sm_data(point.get("related_player")))})
        score_items = _sm_data(fixture.get("scores"))
        score_items = score_items if isinstance(score_items, list) else []
        scores = {}
        for score in score_items:
            if not isinstance(score, dict): continue
            side = side_by_id.get(str(score.get("participant_id") or ""))
            score_type = (_sm_name(score.get("description")) or _sm_name(score.get("type")) or "").lower()
            score_obj = score.get("score") if isinstance(score.get("score"), dict) else {}
            value = score_obj.get("goals") if score_obj else score.get("goals")
            try: value = int(value) if value is not None else None
            except (TypeError, ValueError): value = None
            if not side or value is None: continue
            if any(token in score_type for token in ("1st half", "first half", "half time", "ht")):
                score_group = "half"
            elif any(token in score_type for token in ("current", "live")):
                score_group = "current"
            elif any(token in score_type for token in ("full time", "fulltime", "final", "ft", "result", "regular time")):
                score_group = "full"
            else:
                continue
            scores.setdefault(score_group, {})[side] = value
        state_name = (_sm_name(fixture.get("state")) or "").lower()
        finished_state = any(token in state_name for token in ("finished", "full time", "ft", "aet", "after extra time", "after penalties"))
        live_state = any(token in state_name for token in ("live", "half time", "in play", "1h", "2h", "ht", "et", "extra time", "pen"))
        if finished_state:
            match_status = "finished"
        elif live_state:
            match_status = "in_progress"
        elif kickoff_dt > now:
            match_status = "scheduled"
        elif scores.get("full"):
            match_status = "finished"
        else:
            match_status = "unknown"
        final_scores = scores.get("full") or (scores.get("current") if match_status == "finished" else {})
        result_label = {}
        if match_status == "finished" and {"home", "away"}.issubset(final_scores):
            result_label.update({"home_score": final_scores["home"], "away_score": final_scores["away"]})
        if match_status == "finished" and {"home", "away"}.issubset(scores.get("half", {})):
            result_label.update({"half_home_score": scores["half"]["home"], "half_away_score": scores["half"]["away"]})
        has_player_stats = any(any(player.get(k) is not None for k in ("minutes", "goals", "assists", "shots", "passes", "key_passes", "crosses", "tackles", "interceptions", "clearances", "blocks", "saves", "yellow_cards", "red_cards", "xg", "xa", "rating")) for player in player_rows)
        formation_items = _sm_data(fixture.get("formations"))
        for formation_item in formation_items if isinstance(formation_items, list) else []:
            if isinstance(formation_item, dict):
                side = side_by_id.get(str(formation_item.get("participant_id") or ""))
                formation_value = formation_item.get("formation")
                if side and formation_value: formation_by_side[side] = formation_value
        formation_value = formation_by_side or fixture.get("formation")
        row = {
            "source_record_id": f"sportmonks:{fixture.get('id')}", "match_id": f"sportmonks:{fixture.get('id')}",
            "sportmonks_fixture_id": fixture.get("id"), "competition": source_config.get("league_name") or league_key,
            "competition_category": "adult_men_first_team", "is_adult_competition": True,
            "home_team": home, "away_team": away, "match_date": match_date, "kickoff_utc": kickoff, "match_status": match_status,
            "result_label": result_label, "postmatch_team_stats": team_stats if match_status == "finished" else {},
            "postmatch_player_stats": player_rows if has_player_stats and match_status == "finished" else [],
            "goal_events": event_rows, "event_timeline": event_rows, "shot_map": shot_map,
            "venue_name": venue.get("name"), "venue_city": venue.get("city_name") or venue.get("city"),
            "venue_country": _sm_name(venue.get("country")) or venue.get("country_name"), "venue_capacity": venue.get("capacity"),
            "referee_id": str(referee.get("id")) if referee.get("id") is not None else None,
            "referee_name": _sm_name(referee), "referee_country": _sm_name(referee.get("country")),
            "lineup_confirmed": (starting_counts["home"] >= 11 and starting_counts["away"] >= 11) if lineups else False if expected_names else None,
            "lineup_published_at": max(lineup_times) if lineup_times else None,
            "formation": formation_value,
            "starting_xi": starting_xi or None, "substitutes": substitutes or None,
            "player_positions": player_positions or None, "shirt_numbers": shirt_numbers or None, "captain": captains or None,
            "absent_players": absent or None, "injury_suspension_list": absent or None,
            "expected_starting_xi": expected_names or None, "expected_lineup_status": "provider_expected_not_official" if expected_names else None,
            "odds_update_utc": max((q.get("captured_at") for q in odds_quotes if q.get("captured_at")), default=None),
            "_odds_quotes": odds_quotes, "_market_quotes": raw_market_quotes,
            "_data_categories": list(source_config.get("data_categories") or []),
            "_provider_fields": sorted(str(key) for key in fixture.keys()),
            "feature_scope": "source_verified_match_details_and_pre_match_odds",
        }
        output.append({key: value for key, value in row.items() if value not in (None, "", [], {})})
    return output

def _parse_minmaxxxer_opening_odds_records(records: list[dict[str, Any]],
                                               source_config: dict[str, Any],
                                               league_key: str | None) -> list[dict[str, Any]]:
    """Normalize explicitly labelled opening consensus probabilities without inventing quote times."""
    if not league_key:
        return []
    output: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        home = str(record.get("home_team") or "").strip()
        away = str(record.get("away_team") or "").strip()
        kickoff_raw = str(record.get("kickoff_utc") or "").strip()
        if not (home and away and kickoff_raw):
            continue
        try:
            kickoff = datetime.fromisoformat(kickoff_raw.replace("Z", "+00:00"))
        except ValueError:
            continue
        if kickoff.tzinfo is None or kickoff.utcoffset() is None:
            continue
        probabilities = {}
        valid = True
        for side, field in (("home", "open_home_prob"), ("draw", "open_draw_prob"), ("away", "open_away_prob")):
            try:
                value = float(record.get(field))
            except (TypeError, ValueError):
                valid = False
                break
            if not 0 < value < 1:
                valid = False
                break
            probabilities[side] = value
        if not valid or abs(sum(probabilities.values()) - 1.0) > 0.03:
            continue
        decimal_odds = {side: 1.0 / value for side, value in probabilities.items()}
        match_id = str(record.get("match_id") or "").strip()
        date_value = str(record.get("date_uk") or kickoff.date().isoformat()).strip()
        row = {
            "source_record_id": match_id or f"minmaxxxer:{league_key}:{kickoff.date()}:{_team_key(home)}:{_team_key(away)}",
            "source_match_id": match_id or None,
            "match_id": match_id or None,
            "competition": "Premier League",
            "competition_category": "adult_men_first_team",
            "is_adult_competition": True,
            "home_team": home,
            "away_team": away,
            "kickoff_utc": kickoff.astimezone(timezone.utc).isoformat(),
            "match_date": date_value,
            "match_status": "finished",
            "historical_only": True,
            "_data_categories": ["14_odds"],
            "_odds_quotes": [{
                "bookmaker": "market_consensus_no_vig",
                "market_type": "european_1x2",
                "handicap_line": None,
                "decimal_odds": decimal_odds,
                "source_marks_opening": True,
                "source_quote_timestamp": None,
                "captured_at": None,
                "raw": {
                    "quote_role": "opening",
                    "opening_no_vig_probabilities": probabilities,
                    "source_quote_time_status": "opening_confirmed_by_dataset_label_exact_time_not_published",
                    "source_license": source_config.get("source_license"),
                    "source_attribution": source_config.get("source_attribution"),
                    "source_match_id": match_id or None,
                },
            }],
        }
        try:
            home_score = int(float(record.get("home_goals")))
            away_score = int(float(record.get("away_goals")))
            row["result_label"] = {"home_score": home_score, "away_score": away_score}
        except (TypeError, ValueError):
            pass
        output.append(row)
    return output



def _parse_minmaxxxer_betfair_closing_odds(records: list[dict[str, Any]],
                                            source_config: dict[str, Any],
                                            league_key: str | None) -> list[dict[str, Any]]:
    """Parse CC-BY Betfair Exchange closing prices; preserve unknown quote clock time."""
    if not league_key:
        return []
    expected_league = str(source_config.get("league_filter") or "").strip().casefold()
    output: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        if str(record.get("sport") or "").strip().casefold() != "soccer":
            continue
        if str(record.get("league") or "").strip().casefold() != expected_league:
            continue
        if str(record.get("season") or "").strip() not in {"2025-2026", "2025-26"}:
            continue
        home = str(record.get("home") or "").strip()
        away = str(record.get("away") or "").strip()
        kickoff_raw = str(record.get("start_time_utc") or "").strip()
        if not home or not away or not kickoff_raw:
            continue
        try:
            kickoff = datetime.fromisoformat(kickoff_raw.replace("Z", "+00:00"))
        except ValueError:
            continue
        if kickoff.tzinfo is None or kickoff.utcoffset() is None:
            continue
        odds: dict[str, float] = {}
        valid = True
        for side, field in (("home", "close_home"), ("draw", "close_draw"), ("away", "close_away")):
            try:
                value = float(record.get(field))
            except (TypeError, ValueError):
                valid = False
                break
            if value <= 1:
                valid = False
                break
            odds[side] = value
        if not valid or set(odds) != {"home", "draw", "away"}:
            continue
        match_id = str(record.get("match_id") or "").strip()
        match_date = str(record.get("date") or kickoff.date().isoformat()).strip()[:10]
        row = {
            "source_record_id": match_id or f"minmaxxxer-betfair:{league_key}:{kickoff.date()}:{_team_key(home)}:{_team_key(away)}",
            "source_match_id": match_id or None,
            "match_id": match_id or None,
            "competition": source_config.get("league_filter"),
            "competition_category": "adult_men_first_team",
            "is_adult_competition": True,
            "home_team": home,
            "away_team": away,
            "kickoff_utc": kickoff.astimezone(timezone.utc).isoformat(),
            "match_date": match_date,
            "match_status": "finished",
            "historical_only": True,
            "identity_only_date": True,
            "_data_categories": ["14_odds"],
            "_odds_quotes": [{
                "bookmaker": "Betfair Exchange",
                "market_type": "european_1x2",
                "handicap_line": None,
                "decimal_odds": odds,
                "source_marks_opening": False,
                "source_marks_closing": True,
                "source_quote_timestamp": None,
                "captured_at": None,
                "raw": {
                    "quote_role": "closing",
                    "source_quote_time_status": "closing_confirmed_by_dataset_description_exact_time_not_published",
                    "source_description": source_config.get("source_description"),
                    "source_license": source_config.get("source_license"),
                    "source_attribution": source_config.get("source_attribution"),
                    "source_match_id": match_id or None,
                    "source_market_probabilities": {
                        "home": record.get("prob_home"),
                        "draw": record.get("prob_draw"),
                        "away": record.get("prob_away"),
                    },
                    "overround_pct": record.get("overround_pct"),
                },
            }],
        }
        try:
            row["result_label"] = {
                "home_score": int(float(record.get("home_score"))),
                "away_score": int(float(record.get("away_score"))),
            }
        except (TypeError, ValueError):
            pass
        output.append(row)
    return output


def parse_source_payload(payload: bytes, content_type: str, fmt: str,
                         field_map: dict[str, str] | None = None,
                         source_config: dict[str, Any] | None = None,
                         league_key: str | None = None) -> list[dict[str, Any]]:
    """Parse a registered public feed into strict, pre-match-safe canonical records."""
    field_map = field_map or {}
    source_config = source_config or {}
    fmt = fmt.lower()
    if fmt == "oddshistory_html":
        return _parse_oddshistory_html(payload, source_config, league_key)
    if fmt == "footballtxt":
        records = _footballtxt_records(payload, source_config.get("season_code"))
    elif fmt == "csv":
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError:
            # Football-Data CSVs may contain Windows-1252 team names.
            text = payload.decode("cp1252")
        records = list(csv.DictReader(io.StringIO(text)))
    elif fmt == "json":
        obj = json.loads(payload.decode("utf-8-sig"))
        if isinstance(obj, list):
            records = obj
        elif isinstance(obj, dict):
            candidates = obj.get("events") if isinstance(obj.get("events"), list) else None
            if candidates is None:
                candidates = next((v for v in obj.values() if isinstance(v, list)), None)
            records = candidates if candidates is not None else [obj]
        else:
            records = []
    elif fmt in {"xml", "rss", "atom"}:
        records = _xml_records(payload)
    elif fmt == "html":
        parser = _TableParser()
        parser.feed(payload.decode("utf-8", errors="replace"))
        records = []
        if parser.rows:
            headers = parser.rows[0]
            records = [dict(zip(headers, row)) for row in parser.rows[1:] if len(row) == len(headers)]
    else:
        raise SourceConfigError(f"unsupported format: {fmt}")
    record_kind = source_config.get("record_kind")
    if record_kind == "minmaxxxer_opening_odds":
        return _parse_minmaxxxer_opening_odds_records(records, source_config, league_key)
    if record_kind == "minmaxxxer_betfair_closing_odds":
        return _parse_minmaxxxer_betfair_closing_odds(records, source_config, league_key)
    if record_kind == "oddslike_history":
        return _parse_oddslike_history_records(records, source_config, league_key)
    if record_kind == "understat_shot_map":
        return _parse_understat_match_records(records, source_config, league_key)
    if record_kind == "sportmonks_fixture_odds":
        return _parse_sportmonks_fixture_records(records, source_config, league_key)
    if record_kind in {"results_stats", "goal_events", "player_box_scores", "odds_fixture_index", "odds_1x2", "odds_markets"}:
        return _parse_open_matchday_records(records, source_config, league_key)
    normalized = []
    for record in records:
        if not isinstance(record, dict):
            continue
        row = {canonical: record.get(provider) for provider, canonical in field_map.items()}
        espn_competition = (record.get("competitions") or [{}])[0] if record.get("competitions") else {}
        espn_competitors = espn_competition.get("competitors", []) if isinstance(espn_competition, dict) else []
        espn_home = next((x for x in espn_competitors if x.get("homeAway") == "home"), {})
        espn_away = next((x for x in espn_competitors if x.get("homeAway") == "away"), {})
        # Preserve the provider's team identifiers so the ESPN summary parser can
        # attribute each player row to the correct side without guessing by order.
        espn_home_id = (espn_home.get("team") or {}).get("id") if isinstance(espn_home.get("team"), dict) else None
        espn_away_id = (espn_away.get("team") or {}).get("id") if isinstance(espn_away.get("team"), dict) else None
        if espn_home_id not in (None, ""):
            row["home_team_id"] = str(espn_home_id)
        if espn_away_id not in (None, ""):
            row["away_team_id"] = str(espn_away_id)
        if espn_competition:
            venue = espn_competition.get("venue") or record.get("venue") or {}
            address = venue.get("address") if isinstance(venue.get("address"), dict) else {}
            for field, value in (
                ("venue_name", venue.get("fullName") or venue.get("name")),
                ("venue_city", address.get("city")),
                ("venue_country", address.get("country")),
                ("venue_capacity", venue.get("capacity")),
            ):
                if value not in (None, ""):
                    row[field] = value
            if record.get("neutralSite") is not None:
                row["neutral_venue"] = bool(record.get("neutralSite"))
            officials = espn_competition.get("officials") or record.get("officials") or []
            if isinstance(officials, list):
                for official in officials:
                    if not isinstance(official, dict):
                        continue
                    role = str(official.get("position") or
                               (official.get("type") or {}).get("name", "")).casefold()
                    if "referee" not in role:
                        continue
                    if official.get("id") is not None:
                        row["referee_id"] = str(official["id"])
                    referee_name = official.get("fullName") or official.get("displayName")
                    if referee_name:
                        row["referee_name"] = referee_name
                    country = official.get("country")
                    if isinstance(country, dict) and country.get("name"):
                        row["referee_country"] = country["name"]
                    break
        home = (record.get("team1") or record.get("home") or
                record.get(source_config.get("home_field", "")) or
                (espn_home.get("team", {}).get("displayName") if espn_home else None) or row.get("home_team"))
        away = (record.get("team2") or record.get("away") or
                record.get(source_config.get("away_field", "")) or
                (espn_away.get("team", {}).get("displayName") if espn_away else None) or row.get("away_team"))
        date_value = record.get("date") or record.get(source_config.get("date_field", "")) or row.get("match_date")
        time_value = record.get("time") or record.get(source_config.get("time_field", "")) or row.get("match_time")
        if home and away:
            row["home_team"], row["away_team"] = str(home).strip(), str(away).strip()
        if date_value and source_config.get("historical_only"):
            row["match_date"] = str(date_value).strip()
        if date_value:
            try:
                date_text = str(date_value).strip()
                if source_config.get("identity_only_date") is True:
                    normalized_date = None
                    try:
                        normalized_date = datetime.fromisoformat(date_text.replace("Z", "+00:00")).date().isoformat()
                    except ValueError:
                        for date_format in ("%d/%m/%Y", "%d/%m/%y", "%Y/%m/%d"):
                            try:
                                normalized_date = datetime.strptime(date_text, date_format).date().isoformat()
                                break
                            except ValueError:
                                continue
                    if normalized_date:
                        row["match_date"] = normalized_date
                        row["identity_only_date"] = True
                        row["source_timezone_status"] = "unknown_not_used_for_kickoff"
                        if time_value not in (None, ""):
                            row["source_time_raw"] = str(time_value).strip()
                else:
                    if "T" in date_text:
                        parsed_dt = datetime.fromisoformat(date_text.replace("Z", "+00:00"))
                        if parsed_dt.tzinfo is None:
                            parsed_dt = parsed_dt.replace(tzinfo=ZoneInfo(source_config.get("timezone", "UTC")))
                    elif time_value:
                        parsed_dt = None
                        for date_format in ("%Y-%m-%d", "%d/%m/%Y", "%d/%m/%y"):
                            try:
                                parsed_dt = datetime.strptime(f"{date_text} {str(time_value).strip()}", f"{date_format} %H:%M")
                                break
                            except ValueError:
                                continue
                        if parsed_dt is None:
                            raise ValueError("unsupported date/time")
                        parsed_dt = parsed_dt.replace(tzinfo=ZoneInfo(source_config.get("timezone", "UTC")))
                    else:
                        parsed_dt = None
                    if parsed_dt is not None:
                        row["kickoff_utc"] = parsed_dt.astimezone(timezone.utc).isoformat()
            except (ValueError, KeyError):
                pass
        if league_key and source_config.get("competition_scope") == "adult_men_first_team":
            row["competition"] = LEAGUES[league_key]["name"]
            row["is_adult_competition"] = True
            row["competition_category"] = "adult_men_first_team"
        if source_config.get("timezone") and source_config.get("identity_only_date") is not True:
            row["timezone"] = source_config["timezone"]
        score = record.get("score") if isinstance(record.get("score"), dict) else {}
        ft = score.get("ft") if isinstance(score, dict) else None
        home_score = record.get("ft_home") if record.get("ft_home") is not None else record.get(source_config.get("full_time_home_field", ""))
        away_score = record.get("ft_away") if record.get("ft_away") is not None else record.get(source_config.get("full_time_away_field", ""))
        if espn_home or espn_away:
            home_score, away_score = espn_home.get("score"), espn_away.get("score")
        if isinstance(ft, list) and len(ft) == 2:
            home_score, away_score = ft[0], ft[1]
        ht = score.get("ht") if isinstance(score, dict) else None
        half_home = record.get("ht_home") if record.get("ht_home") is not None else record.get(source_config.get("half_time_home_field", ""))
        half_away = record.get("ht_away") if record.get("ht_away") is not None else record.get(source_config.get("half_time_away_field", ""))
        if isinstance(ht, list) and len(ht) == 2:
            half_home, half_away = ht[0], ht[1]
        finished = home_score not in (None, "") and away_score not in (None, "")
        if espn_competition:
            espn_status = espn_competition.get("status", {}).get("type", {})
            finished = espn_status.get("completed") is True
            if not finished:
                home_score, away_score = None, None
        row["match_status"] = "finished" if finished else "scheduled"
        if (source_config.get("identity_only_date") is True
                and row["match_status"] != "scheduled"
                and source_config.get("allow_finished_identity_only") is not True):
            continue
        row["feature_scope"] = "historical_label_only" if source_config.get("historical_only") else "outcome_label_only"
        season_value = record.get(source_config.get("season_field", "")) or source_config.get("season_code")
        if source_config.get("historical_only"):
            row["historical_only"] = True
            row["season"] = season_value
        row["result_label"] = {
            "home_score": int(home_score) if finished else None,
            "away_score": int(away_score) if finished else None,
            "half_home_score": int(half_home) if half_home not in (None, "") else None,
            "half_away_score": int(half_away) if half_away not in (None, "") else None,
        }
        if espn_competition:
            row["event_id"] = str(record.get("id") or espn_competition.get("id") or "")
            if espn_home.get("id") is not None:
                row["home_team_id"] = str(espn_home["id"])
            if espn_away.get("id") is not None:
                row["away_team_id"] = str(espn_away["id"])
            stat_names = {
                "totalShots": "shots", "shotsOnTarget": "shots_on_target",
                "wonCorners": "corners", "possessionPct": "possession",
                "foulsCommitted": "fouls",
            }
            side_stats = {"home": {}, "away": {}}
            for side, competitor in (("home", espn_home), ("away", espn_away)):
                for stat in competitor.get("statistics") or []:
                    if not isinstance(stat, dict):
                        continue
                    target = stat_names.get(str(stat.get("name") or ""))
                    raw_value = stat.get("value", stat.get("displayValue"))
                    if target and raw_value not in (None, ""):
                        try:
                            side_stats[side][target] = float(raw_value)
                        except (TypeError, ValueError):
                            continue
            team_stats = {}
            for metric in stat_names.values():
                if metric in side_stats["home"] and metric in side_stats["away"]:
                    team_stats[metric] = {
                        "home": side_stats["home"][metric],
                        "away": side_stats["away"][metric],
                    }
            if team_stats:
                row["postmatch_team_stats"] = team_stats
            detail_events = []
            home_id = str(espn_home.get("id") or "")
            away_id = str(espn_away.get("id") or "")
            for detail in espn_competition.get("details") or []:
                if not isinstance(detail, dict):
                    continue
                clock = detail.get("clock") if isinstance(detail.get("clock"), dict) else {}
                event_team = str((detail.get("team") or {}).get("id") or "")
                involved = detail.get("athletesInvolved") or []
                detail_events.append({
                    "minute": clock.get("displayValue") or clock.get("value"),
                    "type": (detail.get("type") or {}).get("text"),
                    "team": "home" if event_team and event_team == home_id else "away" if event_team and event_team == away_id else None,
                    "players": [{
                        "player_id": str(player.get("id")) if player.get("id") is not None else None,
                        "name": player.get("fullName") or player.get("displayName"),
                        "position": player.get("position"),
                    } for player in involved if isinstance(player, dict)],
                    "scoring_play": detail.get("scoringPlay") is True,
                    "yellow_card": detail.get("yellowCard") is True,
                    "red_card": detail.get("redCard") is True,
                    "penalty": detail.get("penaltyKick") is True,
                    "own_goal": detail.get("ownGoal") is True,
                })
            if detail_events:
                row["event_timeline"] = detail_events
        if league_key and date_value and home and away:
            season_part = f":{season_value}" if season_value else ""
            row["source_record_id"] = str(record.get("id") or f"{league_key}{season_part}:{date_value}:{home}:{away}")
            row["match_id"] = row["source_record_id"]
        if record.get("source"):
            row["_upstream_source"] = str(record.get("source"))
        row["_provider_fields"] = sorted(str(k) for k in record.keys())
        row["_data_categories"] = list(source_config.get("data_categories") or [])
        odds_quotes = _extract_odds_quotes(record, source_config)
        if odds_quotes:
            row["_odds_quotes"] = odds_quotes
        normalized.append(row)
    return normalized