"""Allowlisted football-data crawler with quarantine-first validation.

Only public, explicitly allowlisted sources are fetched. Every row is staged first;
no crawler result is promoted to the training/prediction tables by this module.
"""
from __future__ import annotations

import csv
import io
import json
import re
import secrets
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, Header, HTTPException, Query
from sqlalchemy import DateTime, Integer, JSON, String, Text, select
from sqlalchemy.orm import Mapped, mapped_column

from app.config import settings
from app.database import Base, SessionLocal
from app.leagues import LEAGUES
from app.models import utcnow

router = APIRouter()

# Twenty data domains matching the supplied specification image.
DATA_MODULES = {
    "01_match_base": ["match_id", "competition", "season", "round", "stage", "group", "match_status", "kickoff_utc", "timezone"],
    "02_teams": ["home_team_id", "away_team_id", "home_team", "away_team", "country"],
    "03_venue": ["venue", "city", "country", "capacity", "home_ground", "neutral_venue", "surface", "venue_type"],
    "04_referee": ["referee_id", "referee", "country", "appointments", "yellow_cards", "red_cards", "penalties", "fouls"],
    "05_result_labels": ["home_score", "away_score", "half_home_score", "half_away_score", "total_goals", "goal_difference", "btts", "over_under_labels"],
    "06_team_prematch_state": ["home_last5", "home_last10", "away_last5", "away_last10", "points", "home_points", "away_points", "home_goals_for", "home_goals_against", "away_goals_for", "away_goals_against"],
    "07_team_technical_trends": ["rolling_shots", "shots_on_target", "conversion_rate", "possession", "tackles", "interceptions", "xg", "xga", "set_piece_trends"],
    "08_player_prematch_state": ["player_minutes", "starts", "goals", "assists", "ratings", "availability", "injury_status"],
    "09_player_load": ["last7_days_minutes", "last14_days_minutes", "last30_days_minutes", "rest_days", "consecutive_starts", "travel_load"],
    "10_lineups": ["lineup_confirmed", "lineup_published_at", "formation", "starting11", "substitutes", "missing_players"],
    "11_squad_strength": ["starting_xi_strength", "bench_strength", "average_age", "experience", "depth_score"],
    "12_schedule_density": ["previous_match_at", "next_match_at", "matches_last7_days", "matches_last14_days", "matches_last30_days", "travel_distance"],
    "13_table_pressure": ["rank", "points", "goal_difference", "points_to_title", "points_to_relegation", "remaining_matches"],
    "14_odds": ["bookmaker", "market", "selection", "decimal_odds", "captured_at", "is_closing"],
    "15_market_movement": ["opening_line", "current_line", "line_movement", "opening_odds", "current_odds", "water_change", "captured_at"],
    "16_postmatch_team_stats": ["post_shots", "post_shots_on_target", "post_possession", "post_corners", "post_fouls", "post_xg", "post_xga"],
    "17_postmatch_player_stats": ["player_id", "post_minutes", "post_goals", "post_assists", "post_shots", "post_passes", "post_tackles", "post_xg", "post_xa"],
    "18_event_timeline": ["event_id", "event_type", "minute", "added_time", "team_id", "player_id", "event_detail"],
    "19_shot_map": ["shot_id", "minute", "player_id", "x", "y", "shot_type", "body_part", "outcome", "xg"],
    "20_data_quality": ["available_at", "pulled_at", "is_pre_kickoff", "quality_status", "source_url", "source_name", "confidence", "missing_rate", "update_status"],
}

# Only sources with stable public endpoints and a clear machine-readable format.
# football-data.co.uk historical CSVs cover these European competitions; Japan and
# Australia are deliberately not fabricated where no equivalent free feed is configured.
LEAGUE_TIMEZONES = {\n    "EPL": "Europe/London", "EFL_CHAMPIONSHIP": "Europe/London",\n    "LALIGA": "Europe/Madrid", "SERIE_A": "Europe/Rome",\n    "BUNDESLIGA": "Europe/Berlin", "LIGUE_1": "Europe/Paris",\n    "PRIMEIRA_LIGA": "Europe/Lisbon",\n}\nFOOTBALL_DATA_CODES = {
    "EPL": "E0", "EFL_CHAMPIONSHIP": "E1", "LALIGA": "SP",
    "SERIE_A": "I1", "BUNDESLIGA": "D1", "LIGUE_1": "F1",
    "PRIMEIRA_LIGA": "P1",
}
SOURCE_HOSTS = {"www.football-data.co.uk", "football-data.co.uk", "api.openligadb.de"}
YOUTH_MARKERS = re.compile(r"(^|[^a-z0-9])(u\s?1[789]|u\s?2[013]|women|female|youth|reserve|academy)([^a-z0-9]|$)", re.I)


class CrawlerRecord(Base):
    __tablename__ = "crawler_quarantine_records"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    league_key: Mapped[str] = mapped_column(String(32), index=True)
    source_name: Mapped[str] = mapped_column(String(80))
    source_url: Mapped[str] = mapped_column(Text)
    source_record_id: Mapped[str] = mapped_column(String(200), index=True)
    status: Mapped[str] = mapped_column(String(24), default="quarantined", index=True)
    quality_score: Mapped[int] = mapped_column(Integer, default=0)
    reasons: Mapped[list] = mapped_column(JSON, default=list)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    pulled_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    review_note: Mapped[str | None] = mapped_column(Text, nullable=True)


def _authorize(token: str | None) -> None:
    expected = settings.fap_collection_token
    if not expected:
        raise HTTPException(status_code=503, detail={"status": "crawler_not_configured"})
    if not token or not secrets.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail={"status": "unauthorized"})


def _safe_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme == "https" and parsed.hostname in SOURCE_HOSTS and not parsed.username and not parsed.password


def validate_record(league_key: str, row: dict[str, Any], source_url: str, source_name: str) -> tuple[int, list[str]]:
    reasons: list[str] = []
    league = LEAGUES.get(league_key)
    if not league or not league.get("dataset"):
        reasons.append("unknown_league")
    if row.get("is_adult_competition") is not True:
        reasons.append("adult_men_competition_not_confirmed")
    competition = " ".join(str(row.get(k) or "") for k in ("competition", "home_team", "away_team"))
    if YOUTH_MARKERS.search(competition):
        reasons.append("youth_or_women_competition_excluded")
    for field in ("source_record_id", "home_team", "away_team", "kickoff_utc"):
        if not row.get(field):
            reasons.append(f"missing_{field}")
    if row.get("home_team") and row.get("away_team") and str(row["home_team"]).strip().casefold() == str(row["away_team"]).strip().casefold():
        reasons.append("same_home_and_away_team")
    try:
        kickoff = datetime.fromisoformat(str(row.get("kickoff_utc", "")).replace("Z", "+00:00"))
        if kickoff.tzinfo is None:
            reasons.append("kickoff_timezone_missing")
    except (TypeError, ValueError):
        reasons.append("invalid_kickoff_utc")
    if not _safe_url(source_url):
        reasons.append("source_not_allowlisted")
    # Scores/results and post-match stats may only be stored as post-match labels.
    if row.get("match_status") in {"scheduled", "not_started"} and any(row.get(k) is not None for k in ("home_score", "away_score", "post_xg", "post_shots")):
        reasons.append("postmatch_fields_on_prematch_record")
    if row.get("match_status") in {"finished", "closed", "ended"} and (row.get("home_score") is None or row.get("away_score") is None):
        reasons.append("finished_match_missing_final_score")
    present = sum(1 for value in row.values() if value not in (None, "", [], {}))
    completeness = min(100, int(present / max(1, len(row)) * 100))
    score = max(0, completeness - len(reasons) * 20)
    return score, reasons


def _parse_fd_csv(content: str, league_key: str, source_url: str, season: str) -> list[dict[str, Any]]:
    code = FOOTBALL_DATA_CODES[league_key]
    reader = csv.DictReader(io.StringIO(content))
    output = []
    for index, raw in enumerate(reader):
        date_value = (raw.get("Date") or "").strip()
        time_value = (raw.get("Time") or "15:00").strip()
        kickoff = None
        for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%y %H:%M"):
            try:
                kickoff = datetime.strptime(f"{date_value} {time_value}", fmt).replace(tzinfo=ZoneInfo(LEAGUE_TIMEZONES[league_key])).astimezone(timezone.utc).isoformat()
                break
            except ValueError:
                continue
        if not kickoff:
            continue
        home, away = (raw.get("HomeTeam") or "").strip(), (raw.get("AwayTeam") or "").strip()
        if not home or not away:
            continue
        status = "finished" if raw.get("FTHG") not in (None, "") and raw.get("FTAG") not in (None, "") else "scheduled"
        row: dict[str, Any] = {
            "source_record_id": f"{league_key}:{season}:{date_value}:{home}:{away}",
            "match_id": f"{league_key}:{season}:{date_value}:{home}:{away}",
            "competition": league_key, "season": season, "home_team": home, "away_team": away,
            "kickoff_utc": kickoff, "match_status": status, "is_adult_competition": True,
            "home_score": int(raw["FTHG"]) if status == "finished" else None,
            "away_score": int(raw["FTAG"]) if status == "finished" else None,
            "half_home_score": int(raw["HTHG"]) if raw.get("HTHG") not in (None, "") else None,
            "half_away_score": int(raw["HTAG"]) if raw.get("HTAG") not in (None, "") else None,
            "referee": raw.get(" referee") or raw.get("Referee"),
            "home_shots": raw.get("HS"), "away_shots": raw.get("AS"),
            "home_shots_on_target": raw.get("HST"), "away_shots_on_target": raw.get("AST"),
            "home_corners": raw.get("HC"), "away_corners": raw.get("AC"),
            "home_fouls": raw.get("HF"), "away_fouls": raw.get("AF"),
            "home_yellows": raw.get("HY"), "away_yellows": raw.get("AY"),
            "home_reds": raw.get("HR"), "away_reds": raw.get("AR"),
            "odds": {k: raw.get(k) for k in ("B365H","B365D","B365A","BWH","BWD","BWA","PSH","PSD","PSA") if raw.get(k)},
            "source_fields": sorted(raw.keys()),
        }
        output.append(row)
    return output


@router.post("/v1/crawler/collect/{league_key}")
async def collect_public_data(
    league_key: str,
    seasons: str = Query(default="2627", description="Comma-separated football-data.co.uk season codes"),
    dry_run: bool = Query(default=False),
    x_collection_token: str | None = Header(default=None),
):
    """Fetch only configured public CSV sources and quarantine every parsed row."""
    _authorize(x_collection_token)
    key = league_key.upper()
    if key not in LEAGUES:
        raise HTTPException(status_code=400, detail={"status": "unsupported_league"})
    if key not in FOOTBALL_DATA_CODES:
        return {"status": "source_not_configured", "league_key": key, "stored": 0,
                "reason": "No verified free machine-readable source is configured for this league; no substitute source is guessed."}
    code = FOOTBALL_DATA_CODES[key]
    season_list = [s.strip() for s in seasons.split(",") if re.fullmatch(r"\d{4}", s.strip())][:6]
    if not season_list:
        raise HTTPException(status_code=400, detail={"status": "invalid_season_codes"})
    results = []
    async with httpx.AsyncClient(timeout=25, follow_redirects=False, headers={"User-Agent": "FootballAIPro-DataCollector/1.0"}) as client:
        for season in season_list:
            url = f"https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
            if not _safe_url(url):
                continue
            try:
                response = await client.get(url)
                if response.status_code == 404:
                    results.append({"season": season, "status": "not_published"})
                    continue
                response.raise_for_status()
                if len(response.content) > 15_000_000:
                    results.append({"season": season, "status": "rejected", "reason": "response_too_large"})
                    continue
                text_body = response.content.decode("utf-8-sig", errors="replace")
                rows = _parse_fd_csv(text_body, key, url, season)
                inserted = 0
                accepted_gate = 0
                with SessionLocal() as db:
                    for row in rows:
                        score, reasons = validate_record(key, row, url, "football-data.co.uk")
                        # Rows are quarantined even when their quality score is high.
                        duplicate = db.scalar(select(CrawlerRecord).where(
                            CrawlerRecord.league_key == key,
                            CrawlerRecord.source_record_id == row["source_record_id"],
                        ))
                        if duplicate:
                            continue
                        db.add(CrawlerRecord(
                            league_key=key, source_name="football-data.co.uk", source_url=url,
                            source_record_id=row["source_record_id"],
                            status="quarantined" if not reasons else "rejected",
                            quality_score=score, reasons=reasons, payload=row,
                        ))
                        inserted += 1
                        if not reasons and score >= 60:
                            accepted_gate += 1
                    if not dry_run:
                        db.commit()
                    else:
                        db.rollback()
                results.append({"season": season, "status": "parsed", "rows_seen": len(rows),
                                "quarantined_or_rejected": inserted, "passed_quality_gate": accepted_gate,
                                "dry_run": dry_run})
            except httpx.HTTPStatusError as exc:
                results.append({"season": season, "status": "source_http_error", "http_status": exc.response.status_code})
            except (httpx.HTTPError, UnicodeError) as exc:
                results.append({"season": season, "status": "source_fetch_error", "error": type(exc).__name__})
    return {"status": "completed", "league_key": key, "source": "football-data.co.uk",
            "training_imported": 0, "results": results,
            "note": "All saved records remain quarantined; this endpoint never promotes data into training or prediction tables."}


@router.get("/v1/crawler/quarantine")
def list_quarantine(
    league_key: str | None = None,
    status: str = "quarantined",
    limit: int = Query(default=50, ge=1, le=200),
    x_collection_token: str | None = Header(default=None),
):
    _authorize(x_collection_token)
    with SessionLocal() as db:
        query = select(CrawlerRecord).where(CrawlerRecord.status == status)
        if league_key:
            query = query.where(CrawlerRecord.league_key == league_key.upper())
        rows = list(db.scalars(query.order_by(CrawlerRecord.id.desc()).limit(limit)))
        return {"count": len(rows), "items": [
            {"id": r.id, "league_key": r.league_key, "source": r.source_name,
             "source_record_id": r.source_record_id, "status": r.status,
             "quality_score": r.quality_score, "reasons": r.reasons, "payload": r.payload,
             "pulled_at": r.pulled_at.isoformat()}
            for r in rows
        ]}


@router.post("/v1/crawler/review/{record_id}")
def review_quarantine_record(
    record_id: int,
    decision: str = Query(..., pattern="^(accept|reject)$"),
    note: str = Query(default="", max_length=500),
    x_collection_token: str | None = Header(default=None),
):
    """Human review changes quarantine status only; no automatic training promotion."""
    _authorize(x_collection_token)
    with SessionLocal() as db:
        row = db.get(CrawlerRecord, record_id)
        if row is None:
            raise HTTPException(status_code=404, detail={"status": "record_not_found"})
        row.status = "review_accepted" if decision == "accept" else "rejected"
        row.reviewed_at = datetime.now(timezone.utc)
        row.review_note = note
        db.commit()
        return {"id": row.id, "status": row.status,
                "note": "Review status recorded. Explicit, separately validated import is still required; no model dataset was modified."}
