"""CC0 OpenFootball Primeira Liga historical-data collector.

Records are deliberately quarantined pending independent result verification;
this source does not provide lineups, injuries, xG, odds or event-level data.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, time, timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from sqlalchemy.orm import Session

from app.models_history import HistoricalMatchRecord

SOURCE_URL = "https://raw.githubusercontent.com/openfootball/football.json/master/{season}/pt.1.json"
SOURCE_NAME = "openfootball_football_json_cc0"
SOURCE_LICENSE = "CC0-1.0"
LISBON = ZoneInfo("Europe/Lisbon")


def _score(match: dict[str, Any]) -> tuple[int | None, int | None]:
    score = match.get("score")
    if isinstance(score, dict):
        score = score.get("ft")
    if isinstance(score, list) and len(score) == 2:
        a, b = score
        if all(isinstance(x, int) and x >= 0 for x in (a, b)):
            return a, b
    return None, None


def normalize_primeira_liga_payload(payload: dict[str, Any], season: str) -> list[dict[str, Any]]:
    """Normalize only the top-flight pt.1.json dataset; never infer other competitions."""
    title = str(payload.get("name") or "").lower()
    if "primeira liga" not in title and "portuguese" not in title:
        raise ValueError("source competition title is not Primeira Liga")
    matches = payload.get("matches")
    if not isinstance(matches, list):
        raise ValueError("source payload has no matches array")

    normalized = []
    for item in matches:
        if not isinstance(item, dict):
            continue
        home, away = item.get("team1"), item.get("team2")
        date_text = item.get("date")
        if not all(isinstance(v, str) and v.strip() for v in (home, away, date_text)):
            continue
        try:
            kickoff_date = datetime.strptime(date_text, "%Y-%m-%d").date()
        except ValueError:
            continue
        time_text = item.get("time")
        try:
            kickoff_time = datetime.strptime(time_text, "%H:%M").time() if isinstance(time_text, str) else time(12, 0)
        except ValueError:
            kickoff_time = time(12, 0)
        kickoff = datetime.combine(kickoff_date, kickoff_time, tzinfo=LISBON).astimezone(timezone.utc)
        home_score, away_score = _score(item)
        if home_score is None or away_score is None:
            continue
        canonical = {
            "season": season,
            "round": str(item.get("round") or ""),
            "kickoff_utc": kickoff.isoformat(),
            "home_team": home.strip(),
            "away_team": away.strip(),
            "home_score": home_score,
            "away_score": away_score,
        }
        canonical["provider_match_id"] = "of:" + hashlib.sha256(
            json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()[:32]
        normalized.append(canonical)
    return normalized


async def collect_primeira_liga_history(
    db: Session,
    season: str,
    *,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Fetch and append an auditable, non-training quarantine batch for one season."""
    if not isinstance(season, str) or not __import__("re").fullmatch(r"20\d{2}-\d{2}", season):
        raise ValueError("season must look like 2025-26")
    owns_client = client is None
    client = client or httpx.AsyncClient(timeout=20.0, follow_redirects=True)
    try:
        response = await client.get(SOURCE_URL.format(season=season))
        response.raise_for_status()
        raw_bytes = response.content
        payload = response.json()
    finally:
        if owns_client:
            await client.aclose()

    records = normalize_primeira_liga_payload(payload, season)
    raw_hash = hashlib.sha256(raw_bytes).hexdigest()
    observed_at = datetime.now(timezone.utc)
    inserted = 0
    duplicates = 0
    for record in records:
        fingerprint = hashlib.sha256(
            json.dumps(record, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        exists = db.query(HistoricalMatchRecord.id).filter_by(
            league_key="PRIMEIRA_LIGA",
            provider_match_id=record["provider_match_id"],
            record_fingerprint=fingerprint,
        ).first()
        if exists:
            duplicates += 1
            continue
        db.add(HistoricalMatchRecord(
            league_key="PRIMEIRA_LIGA",
            dataset_key="primeira_liga",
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
            quarantine_reasons=["openfootball_result_not_independently_verified"],
            record_fingerprint=fingerprint,
            raw_record={
                **record,
                "source_url": SOURCE_URL.format(season=season),
                "source_license": SOURCE_LICENSE,
                "source_raw_sha256": raw_hash,
                "retrieved_at": observed_at.isoformat(),
            },
            observed_at=observed_at,
        ))
        inserted += 1
    db.commit()
    return {
        "status": "collected_quarantined",
        "league_key": "PRIMEIRA_LIGA",
        "season": season,
        "source": SOURCE_NAME,
        "license": SOURCE_LICENSE,
        "source_url": SOURCE_URL.format(season=season),
        "raw_sha256": raw_hash,
        "records_seen": len(records),
        "inserted_quarantined": inserted,
        "duplicates": duplicates,
        "eligible_for_training": 0,
        "limitations": ["no_lineups", "no_injuries", "no_xg", "no_shots", "no_odds", "no_match_events"],
    }
