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


EXCLUDED_PROVIDER_MARKERS = ("sportradar", "api_football", "api-football", "football-data.co.uk", "oddsportal", "betexplorer", "oddschecker")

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
            "refresh_interval_minutes": 60,
            "data_categories": ["01_match_basics", "02_team_identity"],
            "provided_fields": {"01_match_basics": ["match_id", "competition_name", "kickoff_utc", "match_status"], "02_team_identity": ["home_team_name_en", "away_team_name_en"]},
            "required_fields": ["home_team", "away_team", "kickoff_utc"],
            "url": f"{_PUBLIC_SOURCE_BASE}/{folder}/fixtures_2627.csv",
            "format": "csv",
            "timezone": tz,
            "competition_scope": "adult_men_first_team",
        }, {
            "name": "open-matchday-results",
            "provider": "open-matchday",
            "refresh_interval_minutes": 15,
            "url": f"{_PUBLIC_SOURCE_BASE}/{folder}/results_2627.csv",
            "format": "csv",
            "timezone": tz,
            "competition_scope": "adult_men_first_team",
        }]
        # Supplement the same match identity with goal events and player box scores.
        # These are post-match observations only; they are never treated as confirmed
        # pre-match lineups or pre-match player availability.
        if league in {"EPL", "EFL_CHAMPIONSHIP", "LALIGA", "SERIE_A", "BUNDESLIGA", "LIGUE_1", "J_LEAGUE", "A_LEAGUE_MEN"}:
            feeds[1]["record_kind"] = "results_stats"
            feeds[1]["data_categories"] = ["05_result_labels", "16_postmatch_team_stats"]
            feeds[1]["provided_fields"] = {
                "05_result_labels": ["full_time_score", "half_time_score", "result_1x2"],
                "16_postmatch_team_stats": ["possession", "shots", "shots_on_target", "passes", "pass_completion_rate", "fouls", "corners", "offsides", "yellow_cards", "red_cards", "xg"],
            }
            feeds.append({
                "name": "open-matchday-goals", "provider": "open-matchday",
                "refresh_interval_minutes": 60, "url": f"{_PUBLIC_SOURCE_BASE}/{folder}/goals_2627.csv",
                "format": "csv", "record_kind": "goal_events", "timezone": tz,
                "competition_scope": "adult_men_first_team", "historical_only": True,
                "data_categories": ["18_event_timeline"],
                "provided_fields": {"18_event_timeline": ["goals", "event_time", "player", "team", "event_sequence"]},
            })
            feeds.append({
                "name": "open-matchday-players", "provider": "open-matchday",
                "refresh_interval_minutes": 60, "url": f"{_PUBLIC_SOURCE_BASE}/{folder}/players_2627.csv",
                "format": "csv", "record_kind": "player_box_scores", "timezone": tz,
                "competition_scope": "adult_men_first_team", "historical_only": True,
                "data_categories": ["17_postmatch_player_stats"],
                "provided_fields": {"17_postmatch_player_stats": ["minutes", "goals", "assists", "shots", "saves"]},
            })
            feeds.append({
                "name": "open-matchday-odds-fixtures", "provider": "open-matchday",
                "refresh_interval_minutes": 5, "url": f"{_PUBLIC_SOURCE_BASE}/{folder}/odds_fixtures_2627.csv",
                "format": "csv", "record_kind": "odds_fixture_index", "timezone": tz,
                "competition_scope": "adult_men_first_team", "pre_match_only": True,
                "data_categories": ["15_market_movement"],
                "provided_fields": {"15_market_movement": ["line_change_timestamp"]},
            })
            feeds.append({
                "name": "open-matchday-odds-1x2", "provider": "open-matchday",
                "refresh_interval_minutes": 5, "url": f"{_PUBLIC_SOURCE_BASE}/{folder}/odds_1x2_2627.csv",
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
                "refresh_interval_minutes": 5, "url": f"{_PUBLIC_SOURCE_BASE}/{folder}/odds_markets_2627.csv",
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
                "refresh_interval_minutes": 360,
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
                "data_categories": ["01_match_basics", "02_team_identity", "03_venue", "04_referee", "05_result_labels"],
                "provided_fields": {
                    "01_match_basics": ["match_id", "competition_name", "kickoff_utc", "match_status"],
                    "02_team_identity": ["home_team_name_en", "away_team_name_en"],
                    "03_venue": ["venue_name", "venue_city", "venue_country", "venue_capacity"],
                    "04_referee": ["referee_name", "referee_country"],
                    "05_result_labels": ["full_time_score", "half_time_score"],
                },
                "required_fields": ["home_team", "away_team", "kickoff_utc"],
                "url": f"https://site.api.espn.com/apis/site/v2/sports/soccer/{espn_slugs[league]}/scoreboard",
                "format": "json",
                "timezone": tz,
                "competition_scope": "adult_men_first_team",
                "record_kind": "fixture_and_result",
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
                "refresh_interval_minutes": 5,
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
        sportmonks_leagues = {
            "EPL": ("Premier League", ["Premier League"]),
            "EFL_CHAMPIONSHIP": ("Championship", ["Championship", "EFL Championship"]),
            "LALIGA": ("La Liga", ["La Liga", "Primera Division"]),
            "SERIE_A": ("Serie A", ["Serie A"]),
            "BUNDESLIGA": ("Bundesliga", ["Bundesliga"]),
            "LIGUE_1": ("Ligue 1", ["Ligue 1"]),
            "J_LEAGUE": ("J1 League", ["J1 League", "J League"]),
            "A_LEAGUE_MEN": ("A-League", ["A-League", "A-League Men"]),
        }
        league_name, league_aliases = sportmonks_leagues[league]
        feeds.append({
            "name": "SportMonks odds and match detail",
            "provider": "sportmonks",
            "refresh_interval_minutes": 5,
            "url": "https://api.sportmonks.com/v3/football/fixtures/between/{past_week_iso}/{week_ahead_iso}",
            "format": "json",
            "record_kind": "sportmonks_fixture_odds",
            "league_name": league_name,
            "league_aliases": league_aliases,
            "auth_env_var": "SPORTMONKS_API_TOKEN",
            "auth_header": "Authorization",
            "competition_scope": "adult_men_first_team",
            "data_categories": ["03_venue", "04_referee", "10_lineup", "14_odds", "15_market_movement", "16_postmatch_team_stats", "17_postmatch_player_stats", "18_event_timeline", "19_shot_map"],
            "provided_fields": {
                "03_venue": ["venue_name", "venue_city", "venue_country", "venue_capacity"],
                "04_referee": ["referee_id", "referee_name", "referee_country"],
                "10_lineup": ["lineup_confirmed", "lineup_published_at", "formation", "starting_xi", "substitutes", "player_positions", "shirt_numbers", "captain", "absent_players", "injury_suspension_list"],
                "14_odds": ["european_1x2_odds", "asian_handicap_odds", "over_under_odds", "bookmaker", "multi_bookmaker_average"],
                "15_market_movement": ["current_line", "current_water", "line_change_timestamp", "bookmaker_disagreement", "odds_volatility"],
                "16_postmatch_team_stats": ["possession", "shots", "shots_on_target", "passes", "pass_completion_rate", "fouls", "corners", "offsides", "yellow_cards", "red_cards", "xg"],
                "17_postmatch_player_stats": ["minutes", "goals", "assists", "shots", "tackles", "interceptions", "clearances", "blocks", "saves", "xg", "xa"],
                "18_event_timeline": ["goals", "yellow_cards", "red_cards", "substitutions", "var", "penalties", "own_goals", "event_time", "player", "team", "event_sequence"],
                "19_shot_map": ["shot_location", "goal_location", "shot_scored", "shot_blocked", "shot_zone", "shot_xg"],
            },
        })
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
            if any(marker.replace("_", "") .replace("-", "") in provider_identity.replace("_", "").replace("-", "") for marker in EXCLUDED_PROVIDER_MARKERS):
                # Excluded provider registrations are silently omitted from the active registry.
                continue
            if not isinstance(source.get("field_map", {}), dict):
                raise SourceConfigError(f"field_map for {league}/{source['name']} must be an object")
            clean.append(source)
        registry[league_key] = clean
    # Provider APIs are deliberately excluded. Only independent public feeds
    # explicitly registered per league may be collected.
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
                    "raw": {"market_cell": cells[2], "price_role": "opening" if idx == 0 else "current"},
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
                    "raw": {"market_cell": cells[4], "price_role": "opening" if idx == 0 else "current"},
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
                "cross_completion_rate": {"home": num("home_crosses_acc"), "away": num("away_crosses_acc")},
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
                "historical_only": True,
                "match_status": "finished" if home_score is not None and away_score is not None else "scheduled",
                "result_label": {
                    "home_score": home_score, "away_score": away_score,
                    "half_home_score": ht_home, "half_away_score": ht_away,
                },
                "postmatch_team_stats": stats,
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
                    "raw": {"price_role": "current", "source_quote_timestamp": None},
                },
            ]
            output.append({
                "source_record_id": f"{match_id}:{bookmaker}",
                "openmatchday_match_id": str(match_id),
                "match_id": str(match_id),
                "bookmaker": str(bookmaker),
                "_odds_quotes": quotes,
                "feature_scope": "prematch_odds_only",
            })
        return output

    if kind == "odds_markets":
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
        raw_market_rows: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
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
            raw_market_rows.setdefault(key, []).append({
                "bookmaker": bookmaker, "market": market, "scope": scope,
                "line": line or None, "selection": selection,
                "odds": record.get("odds"), "odds_open": record.get("odds_open"),
            })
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
            row_key = (match_id, bookmaker, market_type, line)
            output.append({
                "source_record_id": f"{match_id}:{bookmaker}:{market_type}:{line}",
                "openmatchday_match_id": match_id, "match_id": match_id,
                "bookmaker": bookmaker, "_odds_quotes": quotes,
                "_market_quotes": raw_market_rows.get(row_key, []),
                "feature_scope": "prematch_market_observation",
            })
        return output
    return []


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
        text = payload.decode("utf-8-sig")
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
        if source_config.get("timezone"):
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
