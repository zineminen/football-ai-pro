"""Two-source cross-check for adult EFL Championship history (2004/05 onward).

Primary archive: England Football League results CSV (CC BY 4.0).
Independent cross-check: OpenFootball England season text files (public domain).
Only date, home/away identity and full-time score matches are accepted.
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
SOURCE_NAME = "seanelvidge/England-football-results+openfootball/england"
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


def collect_cross_checked_efl_history() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    primary_text = _fetch_text(CSV_URL)
    primary_rows = list(csv.DictReader(io.StringIO(primary_text)))
    eligible = [
        row for row in primary_rows
        if row.get("Tier", "").strip() == "2"
        and row.get("Division", "").strip() in ALLOWED_DIVISIONS
        and row.get("Expunged", "0").strip() != "1"
        and row.get("Date", "").strip() >= "2004-07-01"
        and row.get("Season", "").strip()
    ]
    if not eligible:
        raise RuntimeError("No EFL Championship tier-2 records were found.")
    by_season: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in eligible:
        by_season[row["Season"].strip()].append(row)

    observed_at = datetime.now(timezone.utc).isoformat()
    records: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "primary_rows": len(eligible), "cross_checked": 0, "mismatches": 0, "seasons": {}
    }
    for season, season_rows in sorted(by_season.items()):
        directory = _season_directory(season)
        secondary_url = f"{OPENFOOTBALL_BASE}/{directory}/2-championship.txt"
        secondary = parse_openfootball_results(_fetch_text(secondary_url), int(directory[:4]))
        matched = 0
        for row in season_rows:
            date = row["Date"].strip()
            home, away = row["HomeTeam"].strip(), row["AwayTeam"].strip()
            try:
                home_score, away_score = int(row["hGoal"]), int(row["aGoal"])
            except (TypeError, ValueError):
                continue
            counterpart = secondary.get((date, normalize_team(home), normalize_team(away)))
            if not counterpart or (
                counterpart["home_score"], counterpart["away_score"]
            ) != (home_score, away_score):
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
                    "sources": ["england_results_csv", "openfootball_season_txt"],
                    "date_and_home_away_match": True,
                    "home_score_match": True,
                    "away_score_match": True,
                },
                "source_urls": {"primary": CSV_URL, "secondary": secondary_url},
                "openfootball_team_names": {
                    "home": counterpart["home"], "away": counterpart["away"]
                },
            }
            if counterpart["half_time_home_score"] is not None and counterpart["half_time_away_score"] is not None:
                raw_record["half_time_home_score"] = counterpart["half_time_home_score"]
                raw_record["half_time_away_score"] = counterpart["half_time_away_score"]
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
            matched += 1
        report["seasons"][season] = {
            "primary_rows": len(season_rows),
            "cross_checked": matched,
            "mismatches": len(season_rows) - matched,
            "secondary_source": secondary_url,
        }
        report["cross_checked"] += matched
    report["mismatches"] = len(eligible) - report["cross_checked"]
    report["cross_check_rate"] = report["cross_checked"] / len(eligible)
    if report["cross_checked"] < 5000 or report["cross_check_rate"] < 0.85:
        raise RuntimeError(
            f"Cross-source coverage below acceptance threshold: {report['cross_checked']} "
            f"rows, rate={report['cross_check_rate']:.3f}"
        )
    ids = [item["provider_match_id"] for item in records]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate canonical EFL match IDs detected.")
    return records, report
