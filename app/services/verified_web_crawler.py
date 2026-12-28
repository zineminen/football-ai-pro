"""Permission-aware football crawler with a mandatory quarantine/release gate.

Only the public OpenFootball football.json repository is enabled here. Its data is
CC0-1.0. This collector stores completed match results in quarantine; it never
imports a crawler result into the trusted historical set on its own.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any

import httpx
from sqlalchemy.orm import Session

from app.models_history import HistoricalMatchRecord

SOURCE_REPOSITORY = "https://github.com/openfootball/football.json"
SOURCE_RAW = "https://raw.githubusercontent.com/openfootball/football.json/master"
SOURCE_NAME = "openfootball_cc0_crawler"
SOURCE_LICENSE = "CC0-1.0"

# Dataset filenames are explicit. Missing files are reported as unavailable;
# the crawler never guesses a neighboring competition or youth dataset.
TARGET_DATASETS = {
    "EPL": ("en.1.json", "Premier League"),
    "EFL_CHAMPIONSHIP": ("en.2.json", "Championship"),
    "LALIGA": ("es.1.json", "La Liga"),
    "SERIE_A": ("it.1.json", "Serie A"),
    "BUNDESLIGA": ("de.1.json", "Bundesliga"),
    "LIGUE_1": ("fr.1.json", "Ligue 1"),
    "J_LEAGUE": ("jp.1.json", "J1 League"),
    "A_LEAGUE_MEN": ("au.1.json", "A-League"),
    "PRIMEIRA_LIGA": ("pt.1.json", "Primeira Liga"),
}
SEASON_RE = re.compile(r"^20\d{2}-\d{2}$")


def _score(item: dict[str, Any]) -> tuple[int | None, int | None]:
    score = item.get("score")
    if isinstance(score, dict):
        score = score.get("ft")
    if isinstance(score, list) and len(score) == 2:
        home, away = score
        if all(type(v) is int and 0 <= v <= 30 for v in (home, away)):
            return home, away
    return None, None


def normalize_dataset(payload: dict[str, Any], league_key: str, season: str) -> list[dict[str, Any]]:
    if league_key not in TARGET_DATASETS:
        raise ValueError("league is not in the adult men's allowlist")
    if not SEASON_RE.fullmatch(season):
        raise ValueError("season must use YYYY-YY format")
    expected_name = TARGET_DATASETS[league_key][1].casefold()
    competition = str(payload.get("name") or "").casefold()
    if expected_name not in competition or any(marker in competition for marker in ("women", "womens", " u19", "u-19", "youth", "reserve", "academy")):
        raise ValueError("dataset competition title does not match requested adult league")
    rows = payload.get("matches")
    if not isinstance(rows, list):
        raise ValueError("dataset has no matches array")

    output: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        home, away, date_text = row.get("team1"), row.get("team2"), row.get("date")
        if not all(isinstance(v, str) and v.strip() for v in (home, away, date_text)):
            continue
        if home.strip().casefold() == away.strip().casefold():
            continue
        try:
            kickoff = datetime.strptime(date_text, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        home_score, away_score = _score(row)
        # Completed results only. Upcoming fixtures are not historical labels.
        if home_score is None or away_score is None:
            continue
        identity = (kickoff.date().isoformat(), home.strip().casefold(), away.strip().casefold())
        if identity in seen:
            continue
        seen.add(identity)
        record = {
            "league_key": league_key,
            "season": season,
            "kickoff_utc": kickoff.isoformat(),
            "home_team": home.strip(),
            "away_team": away.strip(),
            "home_score": home_score,
            "away_score": away_score,
            "match_status": "finished_unverified",
        }
        record["provider_match_id"] = "of:" + hashlib.sha256(
            json.dumps(record, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()[:32]
        output.append(record)
    return output


async def crawl_season(
    db: Session,
    league_key: str,
    season: str,
    *,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Fetch one allowlisted public CC0 dataset and persist only quarantined rows."""
    if league_key not in TARGET_DATASETS:
        raise ValueError("league is not in the adult men's allowlist")
    if not SEASON_RE.fullmatch(season):
        raise ValueError("season must use YYYY-YY format")
    filename, _ = TARGET_DATASETS[league_key]
    url = f"{SOURCE_RAW}/{season}/{filename}"
    own_client = client is None
    http = client or httpx.AsyncClient(timeout=20.0, follow_redirects=True, headers={
        "User-Agent": "FootballAIProResearchCrawler/1.0",
        "Accept": "application/json",
    })
    try:
        response = await http.get(url)
        response.raise_for_status()
        raw = response.content
        payload = response.json()
    finally:
        if own_client:
            await http.aclose()

    records = normalize_dataset(payload, league_key, season)
    raw_hash = hashlib.sha256(raw).hexdigest()
    observed = datetime.now(timezone.utc)
    inserted = duplicates = 0
    for record in records:
        fingerprint = hashlib.sha256(
            json.dumps(record, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        exists = db.query(HistoricalMatchRecord.id).filter_by(
            league_key=league_key,
            provider_match_id=record["provider_match_id"],
            record_fingerprint=fingerprint,
        ).first()
        if exists:
            duplicates += 1
            continue
        db.add(HistoricalMatchRecord(
            league_key=league_key,
            dataset_key=league_key.lower(),
            provider_match_id=record["provider_match_id"],
            kickoff_utc=datetime.fromisoformat(record["kickoff_utc"]),
            home_team=record["home_team"],
            away_team=record["away_team"],
            home_score=record["home_score"],
            away_score=record["away_score"],
            match_status="finished_unverified",
            source=SOURCE_NAME,
            evidence_status="third_party_pending_independent_verification",
            validation_status="quarantined",
            quarantine_reasons=["awaiting_independent_source_match_identity_and_score"],
            record_fingerprint=fingerprint,
            raw_record={
                **record,
                "source_url": url,
                "source_repository": SOURCE_REPOSITORY,
                "source_license": SOURCE_LICENSE,
                "source_raw_sha256": raw_hash,
                "retrieved_at": observed.isoformat(),
            },
            observed_at=observed,
        ))
        inserted += 1
    db.commit()
    return {
        "status": "collected_quarantined",
        "league_key": league_key,
        "season": season,
        "source": SOURCE_NAME,
        "license": SOURCE_LICENSE,
        "source_url": url,
        "raw_sha256": raw_hash,
        "records_seen": len(records),
        "inserted_quarantined": inserted,
        "duplicates": duplicates,
        "released_to_training": 0,
    }


def verify_and_release(
    db: Session,
    record_id: int,
    evidence: dict[str, Any],
) -> dict[str, Any]:
    """Release a quarantined result only after exact independent-source agreement."""
    record = db.get(HistoricalMatchRecord, record_id)
    if record is None:
        raise ValueError("quarantined record not found")
    if record.validation_status != "quarantined":
        raise ValueError("only quarantined records can be reviewed")
    required = ("source", "source_url", "verified_at", "home_team", "away_team",
                "kickoff_date", "home_score", "away_score")
    if any(key not in evidence or evidence[key] is None or evidence[key] == "" for key in required):
        raise ValueError("independent evidence is incomplete")
    if evidence["source"] == SOURCE_NAME or evidence["source_url"].startswith(
        "https://raw.githubusercontent.com/openfootball/football.json/"
    ):
        raise ValueError("verification must use a different independent source")
    expected_date = record.kickoff_utc.date().isoformat()
    exact = (
        str(evidence["home_team"]).strip().casefold() == str(record.home_team).strip().casefold()
        and str(evidence["away_team"]).strip().casefold() == str(record.away_team).strip().casefold()
        and str(evidence["kickoff_date"]) == expected_date
        and type(evidence["home_score"]) is int and evidence["home_score"] == record.home_score
        and type(evidence["away_score"]) is int and evidence["away_score"] == record.away_score
    )
    if not exact:
        record.validation_status = "rejected"
        record.evidence_status = "independent_source_conflict"
        record.quarantine_reasons = ["independent_source_identity_or_score_mismatch"]
        record.raw_record = {**(record.raw_record or {}), "verification_evidence": evidence}
        db.commit()
        return {"status": "rejected", "record_id": record_id, "released_to_training": False}

    record.validation_status = "verified"
    record.evidence_status = "independently_verified"
    record.quarantine_reasons = []
    record.raw_record = {**(record.raw_record or {}), "verification_evidence": evidence}
    db.commit()
    return {"status": "verified", "record_id": record_id, "released_to_training": True}
