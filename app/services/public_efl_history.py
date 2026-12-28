"""Cross-check adult EFL Championship history against licensed public archives.

Primary: England Football Results (CC BY 4.0).
Secondary: OpenFootball (public domain) and Matchday Nightly (CC BY 4.0).
A match is accepted only when date, home/away identity and full-time score agree
between the primary archive and at least one secondary publisher.
"""
from __future__ import annotations

import csv
import io
import re
import time
import urllib.request
from urllib.error import HTTPError, URLError
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

CSV_URL = "https://raw.githubusercontent.com/seanelvidge/England-football-results/main/League_Results.csv"
OPENFOOTBALL_BASE = "https://raw.githubusercontent.com/openfootball/england/master"
MATCHDAY_NIGHTLY_ARCHIVE_URL = "https://raw.githubusercontent.com/nightlydata-official/english-football-analytics-open-data/main/data/results-archive.csv"
MATCHDAY_NIGHTLY_CURRENT_URL = "https://raw.githubusercontent.com/nightlydata-official/english-football-analytics-open-data/main/data/matches.csv"
SOURCE_NAME = "seanelvidge/England-football-results+openfootball+matchdaynightly/england"
MIN_CROSS_CHECKED_RECORDS = 5000
MIN_CROSS_CHECK_RATE = 0.85
ALLOWED_DIVISIONS = {"Football League Championship", "EFL Championship"}
DATE_RE = re.compile(r"^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2})(?:\s+(\d{4}))?$")
MATCH_RE = re.compile(
    r"^\s*(?:(\d{1,2}:\d{2})\s+)?(.+?)\s{2,}(\d+)-(\d+)"
    r"(?:\s+\((\d+)-(\d+)\))?(?:\s{2,}(.+?))?\s*$"
)
MATCH_RE_NEW = re.compile(
    r"^\s*(?:(\d{1,2}:\d{2})\s+)?(.+?)\s+v\s+(.+?)\s+(\d+)-(\d+)"
    r"(?:\s+\((\d+)-(\d+)\))?\s*$"
)
MONTHS = {name: number for number, name in enumerate(
    ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), 1
)}


def _fetch_text(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "FootballAIPro-EFL-HistoryImporter/1.0"})
    transient_http_statuses = {408, 425, 429, 500, 502, 503, 504}
    for attempt in range(1, 7):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                if response.status != 200:
                    raise RuntimeError(f"Unexpected HTTP {response.status} for {url}")
                return response.read().decode("utf-8-sig")
        except HTTPError as exc:
            if exc.code not in transient_http_statuses or attempt == 6:
                raise
            delay = min(60, 5 * (2 ** (attempt - 1)))
            print(f"Transient source HTTP {exc.code}; retry {attempt}/6 in {delay}s: {url}", flush=True)
            time.sleep(delay)
        except (TimeoutError, URLError) as exc:
            if attempt == 6:
                raise
            delay = min(60, 5 * (2 ** (attempt - 1)))
            print(f"Transient source network error; retry {attempt}/6 in {delay}s: {url} ({exc})", flush=True)
            time.sleep(delay)
    raise RuntimeError(f"Could not fetch public history source after retries: {url}")


def normalize_team(name: str) -> str:
    value = name.casefold().replace("&", " and ")
    value = re.sub(r"\b(?:football club|f\.c\.|a\.f\.c\.|fc|afc)\b", " ", value)
    return re.sub(r"[^a-z0-9]", "", value)


def _season_directory(label: str) -> str:
    match = re.fullmatch(r"(\d{4})/(\d{4})", label.strip())
    if not match:
        raise ValueError(f"Unexpected season label: {label!r}")
    start, end = match.groups()
    if int(end) != int(start) + 1:
        raise ValueError(f"Non-consecutive season label: {label!r}")
    return f"{start}-{end[-2:]}"


def parse_openfootball_results(content: str, season_start_year: int) -> dict[tuple[str, str, str], dict[str, Any]]:
    current_date = None
    results: dict[tuple[str, str, str], dict[str, Any]] = {}
    for line in content.splitlines():
        date_match = DATE_RE.match(line.strip())
        if date_match:
            month, day, explicit_year = date_match.groups()
            year = int(explicit_year) if explicit_year else (season_start_year if MONTHS[month] >= 7 else season_start_year + 1)
            current_date = datetime(year, MONTHS[month], int(day)).date().isoformat()
            continue
        if current_date is None:
            continue
        match_new = MATCH_RE_NEW.match(line)
        if match_new:
            _, home, away, hg, ag, ht_home, ht_away = match_new.groups()
        else:
            match_old = MATCH_RE.match(line)
            if not match_old:
                continue
            _, home, hg, ag, ht_home, ht_away, away = match_old.groups()
        if not home or not away:
            continue
        key = (current_date, normalize_team(home.strip()), normalize_team(away.strip()))
        if key in results:
            raise ValueError(f"Duplicate OpenFootball match identity: {key}")
        results[key] = {
            "home": home.strip(), "away": away.strip(),
            "home_score": int(hg), "away_score": int(ag),
            "half_time_home_score": int(ht_home) if ht_home is not None else None,
            "half_time_away_score": int(ht_away) if ht_away is not None else None,
        }
    return results


def parse_matchday_nightly_results(content: str) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Parse licensed Matchday Nightly result rows; scheduled fixtures are ignored."""
    results: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in csv.DictReader(io.StringIO(content)):
        if (row.get("competition") or "").strip().casefold() != "championship":
            continue
        status = (row.get("status") or "").strip().casefold()
        if status and status not in {"played", "finished", "complete", "completed"}:
            continue
        date = (row.get("date_uk") or row.get("date") or "").strip()
        home, away = (row.get("home") or "").strip(), (row.get("away") or "").strip()
        try:
            home_score, away_score = int(row.get("home_score", "")), int(row.get("away_score", ""))
        except (TypeError, ValueError):
            continue
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) or not home or not away:
            continue
        key = (date, normalize_team(home), normalize_team(away))
        item = {
            "home": home,
            "away": away,
            "home_score": home_score,
            "away_score": away_score,
            "half_time_home_score": _optional_int(row.get("half_time_home") or row.get("half_time_home_score")),
            "half_time_away_score": _optional_int(row.get("half_time_away") or row.get("half_time_away_score")),
            "match_id": (row.get("match_id") or "").strip() or None,
            "kickoff_utc": (row.get("kickoff_utc") or "").strip() or None,
        }
        previous = results.get(key)
        if previous and (previous["home_score"], previous["away_score"]) != (home_score, away_score):
            raise ValueError(f"Conflicting Matchday Nightly scores for match identity: {key}")
        results[key] = item
    return results


def _optional_int(value: Any) -> int | None:
    try:
        return int(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def collect_cross_checked_efl_history() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    primary_text = _fetch_text(CSV_URL)
    primary_rows = list(csv.DictReader(io.StringIO(primary_text)))
    eligible = [
        row for row in primary_rows
        if (row.get("Tier") or "").strip() == "2"
        and (row.get("Division") or "").strip() in ALLOWED_DIVISIONS
        and (row.get("Expunged") or "0").strip() != "1"
        and (row.get("Date") or "").strip() >= "2004-07-01"
        and (row.get("Season") or "").strip()
    ]
    if not eligible:
        raise RuntimeError("No EFL Championship tier-2 records were found.")
    by_season: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in eligible:
        by_season[row["Season"].strip()].append(row)

    # Matchday Nightly is a separately published CC BY 4.0 dataset. Its archive
    # covers selected seasons through 2025/26; its current-season table covers
    # completed 2026/27 fixtures. It fills gaps where OpenFootball has no score.
    matchday_archive = parse_matchday_nightly_results(_fetch_text(MATCHDAY_NIGHTLY_ARCHIVE_URL))
    matchday_current = parse_matchday_nightly_results(_fetch_text(MATCHDAY_NIGHTLY_CURRENT_URL))
    matchday_results = dict(matchday_archive)
    for key, value in matchday_current.items():
        previous = matchday_results.get(key)
        if previous and (previous["home_score"], previous["away_score"]) != (value["home_score"], value["away_score"]):
            raise ValueError(f"Conflicting Matchday Nightly archive/current scores for match identity: {key}")
        matchday_results[key] = value

    observed_at = datetime.now(timezone.utc).isoformat()
    records: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "primary_rows": len(eligible),
        "cross_checked": 0,
        "mismatches": 0,
        "score_conflicts": 0,
        "unmatched": 0,
        "cross_checked_by_source": {"openfootball": 0, "matchdaynightly": 0},
        "three_way_cross_checked": 0,
        "secondary_dataset_rows": {
            "matchdaynightly_archive": len(matchday_archive),
            "matchdaynightly_current": len(matchday_current),
        },
        "seasons": {},
        "source_licenses": {
            "england_football_results": "CC BY 4.0",
            "openfootball": "Public domain",
            "matchday_nightly": "CC BY 4.0",
        },
    }
    for season, season_rows in sorted(by_season.items()):
        directory = _season_directory(season)
        secondary_url = f"{OPENFOOTBALL_BASE}/{directory}/2-championship.txt"
        secondary = parse_openfootball_results(_fetch_text(secondary_url), int(directory[:4]))
        season_matched = 0
        season_openfootball = 0
        season_matchday = 0
        season_three_way = 0
        season_conflicts = 0
        season_unmatched = 0
        for row in season_rows:
            date = row["Date"].strip()
            home, away = row["HomeTeam"].strip(), row["AwayTeam"].strip()
            try:
                home_score, away_score = int(row["hGoal"]), int(row["aGoal"])
            except (TypeError, ValueError):
                continue
            key = (date, normalize_team(home), normalize_team(away))
            openfootball_match = secondary.get(key)
            matchday_match = matchday_results.get(key)
            secondary_sources: list[str] = []
            source_urls: dict[str, str] = {}
            score_conflict = False

            if openfootball_match:
                if (openfootball_match["home_score"], openfootball_match["away_score"]) == (home_score, away_score):
                    secondary_sources.append("openfootball_season_txt")
                    source_urls["openfootball"] = secondary_url
                    season_openfootball += 1
                    report["cross_checked_by_source"]["openfootball"] += 1
                else:
                    score_conflict = True

            if matchday_match:
                if (matchday_match["home_score"], matchday_match["away_score"]) == (home_score, away_score):
                    secondary_sources.append("matchdaynightly_results")
                    source_urls["matchdaynightly"] = (
                        MATCHDAY_NIGHTLY_CURRENT_URL if key in matchday_current else MATCHDAY_NIGHTLY_ARCHIVE_URL
                    )
                    season_matchday += 1
                    report["cross_checked_by_source"]["matchdaynightly"] += 1
                else:
                    score_conflict = True

            if score_conflict:
                season_conflicts += 1
                report["score_conflicts"] += 1
                continue
            if not secondary_sources:
                season_unmatched += 1
                report["unmatched"] += 1
                continue

            home_slug, away_slug = normalize_team(home), normalize_team(away)
            raw_record: dict[str, Any] = {
                "date": date,
                "season": season,
                "division": row["Division"].strip(),
                "tier": 2,
                "expunged": 0,
                "kickoff_precision": "date_only",
                "cross_check": {
                    "matched": True,
                    "sources": ["england_results_csv", *secondary_sources],
                    "date_and_home_away_match": True,
                    "home_score_match": True,
                    "away_score_match": True,
                    "secondary_source_count": len(secondary_sources),
                    "upstream_feed_identity": "Matchday Nightly upstream feed not disclosed; publisher-level corroboration recorded.",
                },
                "source_urls": {"primary": CSV_URL, **source_urls},
                "source_licenses": {
                    "england_football_results": "CC BY 4.0",
                    **({"openfootball": "Public domain"} if openfootball_match else {}),
                    **({"matchday_nightly": "CC BY 4.0"} if matchday_match else {}),
                },
            }
            half_time_home = half_time_away = None
            if openfootball_match:
                raw_record["openfootball_team_names"] = {
                    "home": openfootball_match["home"], "away": openfootball_match["away"]
                }
                half_time_home = openfootball_match["half_time_home_score"]
                half_time_away = openfootball_match["half_time_away_score"]
            if matchday_match:
                raw_record["matchdaynightly_match_id"] = matchday_match["match_id"]
                if half_time_home is None or half_time_away is None:
                    half_time_home = matchday_match["half_time_home_score"]
                    half_time_away = matchday_match["half_time_away_score"]
            if half_time_home is not None and half_time_away is not None:
                raw_record["half_time_home_score"] = half_time_home
                raw_record["half_time_away_score"] = half_time_away

            records.append({
                "league_key": "EFL_CHAMPIONSHIP",
                "provider_match_id": f"efl-championship:{date}:{home_slug}:{away_slug}",
                "kickoff_utc": f"{date}T00:00:00+00:00",
                "home_team_id": f"efl-team:{home_slug}",
                "home_team": home,
                "away_team_id": f"efl-team:{away_slug}",
                "away_team": away,
                "home_score": home_score,
                "away_score": away_score,
                "match_status": "finished",
                "is_adult_competition": True,
                "gender": "male",
                "age_category": "adult",
                "source": SOURCE_NAME,
                "evidence_status": "independently_cross_checked",
                "observed_at": observed_at,
                "raw_record": raw_record,
            })
            season_matched += 1
            report["cross_checked"] += 1
            if len(secondary_sources) == 2:
                season_three_way += 1
                report["three_way_cross_checked"] += 1

        report["seasons"][season] = {
            "primary_rows": len(season_rows),
            "cross_checked": season_matched,
            "cross_checked_by_openfootball": season_openfootball,
            "cross_checked_by_matchdaynightly": season_matchday,
            "three_way_cross_checked": season_three_way,
            "score_conflicts": season_conflicts,
            "unmatched": season_unmatched,
            "secondary_source": secondary_url,
        }

    report["mismatches"] = len(eligible) - report["cross_checked"]
    report["cross_check_rate"] = report["cross_checked"] / len(eligible)
    if report["cross_checked"] < MIN_CROSS_CHECKED_RECORDS or report["cross_check_rate"] < MIN_CROSS_CHECK_RATE:
        raise RuntimeError(
            f"Cross-source coverage below acceptance threshold: {report['cross_checked']} "
            f"rows, rate={report['cross_check_rate']:.3f}, conflicts={report['score_conflicts']}, "
            f"unmatched={report['unmatched']}"
        )
    ids = [item["provider_match_id"] for item in records]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate canonical EFL match IDs detected.")
    return records, report
