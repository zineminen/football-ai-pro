"""Allowlisted football-data crawler with quarantine-first validation.

Only public, explicitly allowlisted sources are fetched. Every row is staged first;
no crawler result is promoted to the training/prediction tables by this module.
"""
from __future__ import annotations

import asyncio
import csv
import gc
import io
import json
import logging
import os
import ipaddress
import socket
import re
import secrets
import threading
import unicodedata
from datetime import date, datetime, timezone, timedelta
from zoneinfo import ZoneInfo
from typing import Any
from urllib.parse import quote, urlparse, urljoin

import httpx
from fastapi import APIRouter, Header, HTTPException, Query
from sqlalchemy import DateTime, Integer, JSON, String, Text, Boolean, select, UniqueConstraint, func, text, update, or_
from sqlalchemy.orm import Mapped, mapped_column

from app.config import settings
from app.database import Base, SessionLocal
from app.services.resource_gate import acquire_heavy_operation, release_heavy_operation, heavy_operation_owner
from app.leagues import LEAGUES
from app.models import utcnow, Match, DataSnapshot, OddsMarketSnapshot
from app.services.prediction_snapshot_builder import build_recent_baseline_snapshots
from app.services.espn_availability import collect_espn_availability

router = APIRouter()

logger = logging.getLogger(__name__)

# Crawl scope is derived only from the existing league registry.
# No new competition can be introduced by a crawler URL or page.
_SPORTMONKS_LEAGUE_ID_CACHE: dict[str, int] = {}

CRAWLER_LEAGUES = frozenset(
    key for key, cfg in LEAGUES.items()
    if cfg.get("dataset") and cfg.get("provider_collection_enabled") is True
)
YOUTH_MARKERS = re.compile(
    r"(^|[^a-z0-9])(u\s?1[0-9]|u\s?2[0-3]|women|womens|female|girls|youth|reserve|reserves|academy|\bii\b|\bb\s?team\b|\bdevelopment\b)([^a-z0-9]|$)",
    re.I,
)

LEAGUE_TIMEZONES = {
    "EPL": "Europe/London", "EFL_CHAMPIONSHIP": "Europe/London",
    "LALIGA": "Europe/Madrid", "SERIE_A": "Europe/Rome",
    "BUNDESLIGA": "Europe/Berlin", "LIGUE_1": "Europe/Paris",
    "PRIMEIRA_LIGA": "Europe/Lisbon", "J_LEAGUE": "Asia/Tokyo",
    "A_LEAGUE_MEN": "Australia/Sydney",
}
# Completed crawler records remain eligible as lagged inputs after promotion.
# Moving a row out of quarantine must not erase it from future pre-match derivation.
FEATURE_DERIVATION_RECORD_STATUSES = ("quarantined", "review_accepted", "training_promoted")


FOOTBALL_DATA_CODES = {
    "EPL": "E0", "EFL_CHAMPIONSHIP": "E1", "LALIGA": "SP1",
    "SERIE_A": "I1", "BUNDESLIGA": "D1", "LIGUE_1": "F1",
    "PRIMEIRA_LIGA": "P1",
}



class CrawlerSourceState(Base):
    __tablename__ = "crawler_source_states"
    __table_args__ = (UniqueConstraint("league_key", "source_name", name="uq_crawler_source_state_league_source"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    league_key: Mapped[str] = mapped_column(String(32), index=True)
    source_name: Mapped[str] = mapped_column(String(80))
    last_attempt_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_success_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_status: Mapped[str] = mapped_column(String(24), default="never_run")
    last_rows_seen: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)


def _source_gap_flags(db, league_key: str, sources: list[dict[str, Any]]) -> dict[str, bool]:
    """Scan once per league instead of deserializing every payload per source."""
    flags = {str(source.get("name")): False for source in sources}
    # Historical-only result archives are intentionally ignored below; exclude
    # them in PostgreSQL instead of deserializing thousands of JSON payloads and
    # then discarding them in Python. Keep the cursor bounded for the 512 MiB worker.
    statement = select(CrawlerRecord.payload).where(
        CrawlerRecord.league_key == league_key,
        CrawlerRecord.canonical_match_key.is_not(None),
        CrawlerRecord.status == "quarantined",
        CrawlerRecord.payload["historical_only"].as_string().is_distinct_from("true"),
    ).execution_options(stream_results=True, yield_per=64)
    result = db.execute(statement)
    try:
        for row in result:
            payload = row[0] or {}
            if payload.get("historical_only") is True:
                continue
            match_status = str(payload.get("match_status", "")).lower()
            for source in sources:
                name = str(source.get("name"))
                if flags.get(name):
                    continue
                if source.get("pre_match_only") and match_status in {"finished", "closed", "ended"}:
                    continue
                required = source.get("required_fields") or []
                if (required and any(payload.get(field) in (None, "", [], {}) for field in required)) or source_category_gaps(payload, source):
                    flags[name] = True
    finally:
        result.close()
    gc.collect()
    return flags


def _source_refresh_due(
    db, league_key: str, source: dict[str, Any], now: datetime,
    has_gaps: bool | None = None,
) -> tuple[bool, str]:
    interval = max(0, int(source.get("refresh_interval_minutes", 60)))
    state = db.scalar(select(CrawlerSourceState).where(
        CrawlerSourceState.league_key == league_key,
        CrawlerSourceState.source_name == source["name"],
    ))
    if state is None:
        return True, "first_collection"
    # Recover interrupted source runs after a bounded lease. Deploys/restarts can
    # leave a row in "fetching" forever; treating that as a first-time failure
    # imposed a 24-hour backoff and prevented later sources from being reached.
    if state.last_status == "fetching":
        attempted = state.last_attempt_at
        if attempted is not None:
            if attempted.tzinfo is None:
                attempted = attempted.replace(tzinfo=timezone.utc)
            elapsed_since_attempt = (now - attempted.astimezone(timezone.utc)).total_seconds() / 60
            stale_fetch_minutes = max(5, int(source.get("stale_fetch_retry_interval_minutes", 30)))
            if elapsed_since_attempt < stale_fetch_minutes:
                return False, "fetch_still_within_execution_lease"
            return True, "stale_fetch_interrupted_retry_due"
        return True, "stale_fetch_without_attempt_timestamp"
    # A source that has failed must not be hammered on every collection cycle.
    # Back off from the last attempt even when it has never had a successful fetch.
    failed_statuses = {
        "http_error", "parse_or_fetch_error", "isolated_source_failure",
        "missing_credentials", "coverage_missing", "league_lookup_error",
        "unsafe_url", "source_state_write_failed",
    }
    if state.last_status in failed_statuses or state.last_success_at is None:
        attempted = state.last_attempt_at
        if attempted is not None:
            if attempted.tzinfo is None:
                attempted = attempted.replace(tzinfo=timezone.utc)
            elapsed_since_attempt = (now - attempted.astimezone(timezone.utc)).total_seconds() / 60
            retry_after = max(60, int(source.get("error_retry_interval_minutes", 1440)))
            if elapsed_since_attempt < retry_after:
                return False, "failed_source_retry_backoff"
            return True, "failed_source_retry_due"
        return True, "first_collection"
    last = state.last_success_at
    if last.tzinfo is None:
        last = last.replace(tzinfo=timezone.utc)
    elapsed_minutes = (now - last.astimezone(timezone.utc)).total_seconds() / 60
    if has_gaps is None:
        has_gaps = _source_gap_flags(db, league_key, [source]).get(source["name"], False)
    if has_gaps:
        # Missing evidence gets its own retry cadence; it must not inherit the
        # long normal refresh interval, otherwise a newly fixed parser waits a week.
        missing_retry = max(1, int(source.get("missing_retry_interval_minutes", interval)))
        if elapsed_minutes >= missing_retry:
            return True, "missing_or_incomplete_fields_retry_due"
        return False, "missing_fields_retry_backoff"
    if elapsed_minutes >= interval:
        return True, "refresh_interval_elapsed"
    return False, "fresh_and_complete"



def _store_odds_quotes(db, league_key: str, match_key: str, row: dict[str, Any],
                       source_name: str, observed_at: datetime,
                       snapshot_cache: dict | None = None) -> int:
    kickoff_raw = row.get("kickoff_utc")
    if not kickoff_raw:
        return 0
    try:
        kickoff = datetime.fromisoformat(str(kickoff_raw).replace("Z", "+00:00"))
    except ValueError:
        return 0
    stored = 0
    for quote in row.get("_odds_quotes") or []:
        bookmaker = str(quote.get("bookmaker") or "").strip()
        market_type = quote.get("market_type")
        odds = quote.get("decimal_odds")
        line = quote.get("handicap_line")
        if not bookmaker or not isinstance(odds, dict):
            continue
        raw_quote = dict(quote.get("raw") or {})
        quote_timestamp_raw = (
            quote.get("source_quote_timestamp") or quote.get("captured_at")
            or raw_quote.get("source_quote_timestamp")
            or raw_quote.get("source_opening_timestamp")
            or raw_quote.get("captured_at")
        )
        source_timestamp_raw = quote_timestamp_raw or raw_quote.get("source_file_updated_at")
        quote_timestamp = None
        source_timestamp = None
        if quote_timestamp_raw:
            try:
                quote_timestamp = datetime.fromisoformat(str(quote_timestamp_raw).replace("Z", "+00:00"))
            except ValueError:
                quote_timestamp = None
        if source_timestamp_raw:
            try:
                source_timestamp = datetime.fromisoformat(str(source_timestamp_raw).replace("Z", "+00:00"))
            except ValueError:
                source_timestamp = None
        quote_timestamp_present = quote_timestamp is not None
        source_timestamp_present = source_timestamp is not None
        captured = observed_at
        source_age_minutes = (
            max(0.0, (observed_at - source_timestamp).total_seconds() / 60.0)
            if source_timestamp is not None else None
        )
        stage = classify_snapshot_stage(
            kickoff, captured,
            source_marks_opening=quote.get("source_marks_opening") is True,
        )
        if stage is None:
            continue
        try:
            normalized = validate_market_snapshot(
                str(market_type), str(line) if line is not None else None,
                odds, is_pre_kickoff=captured < kickoff,
            )
        except (TypeError, ValueError):
            continue
        line_key = str(line) if line is not None else ""
        cache_key = (match_key, source_name, bookmaker, str(market_type), line_key, stage)
        cached = snapshot_cache.get(cache_key) if snapshot_cache is not None else None
        snapshot_id = cached if isinstance(cached, int) else None
        snapshot = cached if cached is not None and snapshot_id is None else None
        if snapshot_cache is None:
            snapshot = db.scalar(select(OddsMarketSnapshot).where(
                OddsMarketSnapshot.league_key == league_key,
                OddsMarketSnapshot.canonical_match_key == match_key,
                OddsMarketSnapshot.source_name == source_name,
                OddsMarketSnapshot.bookmaker == bookmaker,
                OddsMarketSnapshot.market_type == market_type,
                OddsMarketSnapshot.handicap_line == line_key,
                OddsMarketSnapshot.snapshot_stage == stage,
            ))
        if snapshot is None and snapshot_id is None:
            snapshot = OddsMarketSnapshot(
                league_key=league_key, canonical_match_key=match_key,
                source_name=source_name, bookmaker=bookmaker,
                market_type=market_type, handicap_line=line_key,
                snapshot_stage=stage, captured_at=captured, kickoff_utc=kickoff,
            )
            db.add(snapshot)
            if snapshot_cache is not None:
                snapshot_cache[cache_key] = snapshot

        if quote.get("source_marks_opening") is True:
            quality_status = "opening_observed" if quote_timestamp_present else "opening_ts_missing"
        elif not source_timestamp_present:
            page_refresh_interval = raw_quote.get("source_page_refresh_interval_minutes")
            page_freshness_basis = raw_quote.get("freshness_basis")
            if (quote.get("source_marks_opening") is not True
                    and page_freshness_basis == "published_page_refresh_cadence"
                    and isinstance(page_refresh_interval, (int, float))
                    and 0 < page_refresh_interval <= 10):
                quality_status = "accessible"
                raw_quote["quality_status_basis"] = "public_page_observed_within_published_refresh_cadence"
            else:
                quality_status = "timestamp_missing"
        elif source_age_minutes is not None and source_age_minutes <= 30:
            quality_status = "accessible"
        else:
            quality_status = "stale_source_timestamp"

        raw_payload = raw_quote
        raw_payload.update({
            "source_quote_timestamp": str(quote_timestamp_raw) if quote_timestamp_raw else None,
            "source_file_updated_at": str(raw_quote.get("source_file_updated_at")) if raw_quote.get("source_file_updated_at") else None,
            "crawler_captured_at": observed_at.isoformat(),
            "source_timestamp_present": source_timestamp_present,
            "quote_timestamp_present": quote_timestamp_present,
            "source_age_minutes": round(source_age_minutes, 2) if source_age_minutes is not None else None,
        })
        values = {
            "captured_at": captured,
            "kickoff_utc": kickoff,
            "decimal_odds": normalized["decimal_odds"],
            "no_vig_probabilities": normalized["no_vig_probabilities"],
            "overround": normalized["overround"],
            "is_pre_kickoff": captured < kickoff,
            "quality_status": quality_status,
            "raw_payload": raw_payload,
        }
        if snapshot_id is not None:
            # Existing odds rows are indexed as scalar primary keys. Update them
            # directly instead of loading tens of thousands of ORM objects.
            db.execute(
                update(OddsMarketSnapshot)
                .where(OddsMarketSnapshot.id == snapshot_id)
                .values(**values)
            )
        else:
            for field, value in values.items():
                setattr(snapshot, field, value)
        stored += 1
    return stored


FIXTURE_IDENTITY_SOURCE_ALLOWLIST = {
    # open-matchday odds feeds share the same upstream provider/repository and
    # therefore cannot count as independent fixture-identity corroboration.
    "ESPN", "openfootball", "open-matchday",
    "Odds History Pinnacle", "football-data.co.uk",
}
_FIXTURE_SOURCE_PRIORITY = (
    "open-matchday", "openfootball", "ESPN",
    "Odds History Pinnacle", "football-data.co.uk",
)


def _prioritize_fixture_identity_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Verify fixture identity first, then prioritize public website odds over API feeds."""
    identity_priority = {name: index for index, name in enumerate(_FIXTURE_SOURCE_PRIORITY)}
    odds_priority = {
        # Historical odds enrichment is cheap and independent of the long
        # identity/detail backfills. Run it before those feeds so a slow source
        # cannot prevent the newly registered Championship exchange prices.
        "MinMaxxxer Betfair Exchange closing odds 2025-26": -1,
        "Odds History Pinnacle": 0,
        "open-matchday-odds-1x2": 1,
        "open-matchday-odds-markets": 2,
        "open-matchday-odds-fixtures": 3,
    }
    api_providers = {"sportmonks", "sportradar", "api_football", "api-football"}
    indexed = list(enumerate(sources))

    def order(item):
        original_index, source = item
        name = str(source.get("name") or "")
        provider = str(source.get("provider") or "").strip().lower()
        if name == "MinMaxxxer Betfair Exchange closing odds 2025-26":
            return (-1, 0, original_index)
        if name in identity_priority:
            return (0, identity_priority[name], original_index)
        if provider in api_providers:
            return (2, 0, original_index)
        categories = set(source.get("data_categories") or [])
        if "14_odds" in categories or "15_market_movement" in categories:
            return (1, odds_priority.get(name, 50), original_index)
        return (1, 100, original_index)

    return [source for _, source in sorted(indexed, key=order)]


def _parse_aware_utc(value: Any) -> datetime | None:
    """Parse an explicitly timezone-aware source timestamp and normalize it to UTC."""
    if value in (None, ""):
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _fixture_identity_evidence(
    league_key: str, payload: dict[str, Any], record_source_name: str,
    canonical: str,
) -> dict[str, Any] | None:
    """Require two independent identity sources and two agreeing UTC kickoff sources.

    Date-only or timezone-unknown sources can corroborate fixture identity, but
    they cannot satisfy the independent kickoff confirmation requirement.
    """
    parts = canonical.split(":", 2)
    target_date = _date_key(payload.get("match_date") or (parts[1] if len(parts) > 1 else None))
    home = _identity_team(payload.get("home_team"), league_key)
    away = _identity_team(payload.get("away_team"), league_key)
    if not target_date or not home or not away:
        return None

    identity_sources: set[str] = set()
    kickoff_candidates: dict[datetime, set[str]] = {}
    observations = payload.get("_source_observations") or []
    sources_with_field_values = {
        str(item.get("source")) for item in observations
        if isinstance(item, dict) and isinstance(item.get("field_values"), dict)
        and item.get("field_values")
    }
    # Only sources whose current observation contains a parseable kickoff may
    # contribute precise kickoff evidence from legacy conflict records.
    sources_with_current_kickoff = {
        str(item.get("source"))
        for item in observations
        if isinstance(item, dict) and isinstance(item.get("field_values"), dict)
        and _parse_aware_utc(item["field_values"].get("kickoff_utc")) is not None
    }
    for observation in observations:
        if not isinstance(observation, dict):
            continue
        source = observation.get("source")
        if source not in FIXTURE_IDENTITY_SOURCE_ALLOWLIST:
            continue
        values = observation.get("field_values") or {}
        # Older quarantine rows did not persist field_values. Their primary
        # source can be reconstructed from the row only for that source.
        if (not values and source == record_source_name
                and str(source) not in sources_with_field_values):
            values = {
                field: payload.get(field) for field in (
                    "home_team", "away_team", "match_date", "kickoff_utc",
                    "match_status", "is_adult_competition", "historical_only",
                ) if payload.get(field) not in (None, "", [], {})
            }
        if values.get("is_adult_competition") is not True or values.get("historical_only") is True:
            continue
        if (_identity_team(values.get("home_team"), league_key) != home
                or _identity_team(values.get("away_team"), league_key) != away):
            continue
        if str(values.get("match_status") or "").lower() not in {"scheduled", "not_started"}:
            continue
        parsed_kickoff = _parse_aware_utc(values.get("kickoff_utc"))
        observed_date = _date_key(values.get("match_date"))
        if not observed_date and parsed_kickoff:
            observed_date = _league_local_match_date(league_key, parsed_kickoff)
        if observed_date != target_date:
            continue
        identity_sources.add(str(source))
        if parsed_kickoff:
            kickoff_candidates.setdefault(parsed_kickoff, set()).add(str(source))

    # Explicit time disagreements are retained as conflicts and block promotion.
    for conflict in payload.get("_field_conflicts") or []:
        if not isinstance(conflict, dict) or conflict.get("field") != "kickoff_utc":
            continue
        source = str(conflict.get("incoming_source") or "")
        if source not in identity_sources or source not in sources_with_current_kickoff:
            continue
        parsed_kickoff = _parse_aware_utc(conflict.get("incoming_value"))
        if parsed_kickoff:
            kickoff_candidates.setdefault(parsed_kickoff, set()).add(str(source))

    if len(identity_sources) < 2 or not kickoff_candidates:
        return None
    ordered_times = sorted(kickoff_candidates)
    # Allow small source precision/rounding differences, but never a timezone-sized
    # or material rescheduling conflict.
    if ordered_times[-1] - ordered_times[0] > timedelta(minutes=5):
        return None
    kickoff_sources = set().union(*kickoff_candidates.values())
    if len(kickoff_sources) < 2:
        return None
    source_priority = {
        "ESPN": 0, "open-matchday": 1,
        "Odds History Pinnacle": 2, "football-data.co.uk": 3,
    }
    selected = min(
        (source_priority.get(source, 99), timestamp, source)
        for timestamp, sources_at_time in kickoff_candidates.items()
        for source in sources_at_time
    )
    _, kickoff, selected_source = selected
    kickoff_source_times = [
        {"source": source, "kickoff_utc": timestamp.isoformat()}
        for timestamp, sources_at_time in sorted(kickoff_candidates.items())
        for source in sorted(sources_at_time)
    ]
    return {
        "match_date": target_date,
        "identity_sources": identity_sources,
        "kickoff_sources": kickoff_sources,
        "kickoff_source_times": kickoff_source_times,
        "kickoff_selected_source": selected_source,
        "kickoff": kickoff,
        "kickoff_verification": "multi_source_within_5m_tolerance",
    }


def promote_verified_upcoming_fixtures(league_key: str) -> dict[str, int]:
    """Promote upcoming adult fixtures after independent identity/date checks and a verified UTC kickoff."""
    key = league_key.upper()
    if key not in CRAWLER_LEAGUES:
        return {"fixtures_promoted": 0, "fixtures_skipped_unverified": 0}
    now = datetime.now(timezone.utc)
    promoted = 0
    skipped = 0
    with SessionLocal() as db:
        # Retract crawler-created scheduled rows that were previously admitted
        # with only one exact kickoff source. Keep them for audit, but block
        # prediction until two independent sources agree on UTC kickoff.
        prior_snapshots = db.scalars(
            select(DataSnapshot).join(Match, DataSnapshot.match_id == Match.id).where(
                Match.league_key == key,
                Match.provider_match_id.like("crawler:%"),
                DataSnapshot.source == "public_multi_source_crawler",
            ).execution_options(stream_results=True, yield_per=25)
        ).yield_per(25)
        verified_snapshot_match_ids = {
            item.match_id for item in prior_snapshots
            if (item.payload or {}).get("kickoff_verification") in {
                "multi_source", "multi_source_within_5m_tolerance"
            }
        }
        for prior_snapshot in prior_snapshots:
            if prior_snapshot.match_id in verified_snapshot_match_ids:
                continue
            prior_match = db.get(Match, prior_snapshot.match_id)
            if prior_match and prior_match.status in {"scheduled", "not_started"}:
                prior_match.status = "pending_verification"
                prior_snapshot.source_status = "pending_verification"
                prior_snapshot.notes = (
                    "Pending: fixture identity may be corroborated, but two independent "
                    "sources have not yet confirmed the same timezone-normalized kickoff."
                )

        records = db.scalars(select(CrawlerRecord).where(
            CrawlerRecord.league_key == key,
            CrawlerRecord.status == "quarantined",
            CrawlerRecord.canonical_match_key.is_not(None),
        ).order_by(CrawlerRecord.id.asc()).execution_options(
            stream_results=True, yield_per=25,
        )).yield_per(25)
        for record in records:
            payload = record.payload or {}
            if payload.get("historical_only") is True or payload.get("is_adult_competition") is not True:
                continue
            if str(payload.get("match_status") or "").lower() not in {"scheduled", "not_started"}:
                continue
            competition_text = " ".join(str(payload.get(field) or "") for field in ("competition", "home_team", "away_team"))
            if YOUTH_MARKERS.search(competition_text):
                continue
            home = str(payload.get("home_team") or "").strip()
            away = str(payload.get("away_team") or "").strip()
            if not home or not away:
                skipped += 1
                continue
            canonical = canonical_match_key(key, payload)
            if not canonical or canonical != record.canonical_match_key:
                skipped += 1
                continue
            evidence = _fixture_identity_evidence(key, payload, record.source_name, canonical)
            if evidence is None:
                skipped += 1
                continue
            kickoff = evidence["kickoff"]
            if kickoff <= now:
                continue
            match_date = evidence["match_date"]
            if _league_local_match_date(key, kickoff) != match_date:
                skipped += 1
                continue
            provider_id = "crawler:" + canonical
            crawler_match = db.scalar(select(Match).where(
                Match.league_key == key,
                Match.provider_match_id == provider_id,
            ))
            nearby_matches = db.scalars(select(Match).where(
                Match.league_key == key,
                Match.is_adult_competition.is_(True),
                Match.status.in_(["scheduled", "not_started", "pending_verification"]),
                Match.kickoff_utc >= kickoff - timedelta(minutes=5),
                Match.kickoff_utc <= kickoff + timedelta(minutes=5),
            )).all()
            identity_matches = [
                candidate for candidate in nearby_matches
                if (_identity_team(candidate.home_team, key) == _identity_team(home, key)
                    and _identity_team(candidate.away_team, key) == _identity_team(away, key))
            ]
            primary_matches = [
                candidate for candidate in identity_matches
                if not str(candidate.provider_match_id or "").startswith("crawler:")
            ]
            primary_matches.sort(key=lambda candidate: (
                0 if str(candidate.provider_match_id or "").startswith("sr:") else 1,
                candidate.id,
            ))
            if primary_matches:
                match = primary_matches[0]
            elif crawler_match and crawler_match.status != "duplicate":
                match = crawler_match
            else:
                match = identity_matches[0] if identity_matches else None

            is_new = match is None
            if is_new:
                match = Match(
                    provider_match_id=provider_id, league_key=key,
                    home_team=home, away_team=away, kickoff_utc=kickoff,
                    status="scheduled", is_adult_competition=True,
                )
                db.add(match)
                db.flush()
            else:
                if match.kickoff_utc is None:
                    match.kickoff_utc = kickoff
                if match.status not in {"not_started", "in_progress", "closed"}:
                    match.status = "scheduled"
                match.is_adult_competition = True

            # Keep an existing provider/API match as the canonical row and
            # deactivate any earlier crawler-created duplicate for this fixture.
            crawler_duplicates = [
                candidate for candidate in identity_matches
                if candidate.id != match.id
                and str(candidate.provider_match_id or "").startswith("crawler:")
            ]
            for duplicate in crawler_duplicates:
                duplicate.status = "duplicate"
                duplicate_snapshots = db.scalars(select(DataSnapshot).where(
                    DataSnapshot.match_id == duplicate.id,
                    DataSnapshot.source == "public_multi_source_crawler",
                )).all()
                for duplicate_snapshot in duplicate_snapshots:
                    duplicate_payload = dict(duplicate_snapshot.payload or {})
                    duplicate_payload["duplicate_of_match_id"] = match.id
                    duplicate_snapshot.payload = duplicate_payload
                    duplicate_snapshot.source_status = "duplicate_merged"
                    duplicate_snapshot.notes = (
                        f"Duplicate crawler match merged into canonical provider match {match.id}."
                    )
            snapshot_payload = {
                "canonical_match_key": canonical,
                "corroborating_sources": sorted(evidence["identity_sources"]),
                "kickoff_sources": sorted(evidence["kickoff_sources"]),
                "kickoff_verification": evidence["kickoff_verification"],
                "kickoff_source_times": evidence["kickoff_source_times"],
                "kickoff_selected_source": evidence["kickoff_selected_source"],
                "source_observations": payload.get("_source_observations") or [],
                "source_field_conflicts": payload.get("_field_conflicts") or [],
                "competition": payload.get("competition"),
                "competition_category": payload.get("competition_category"),
                "kickoff_utc": (match.kickoff_utc or kickoff).isoformat(),
                "canonical_match_id": match.id,
                "canonical_provider_match_id": match.provider_match_id,
                "captured_at": now.isoformat(),
            }
            verification_snapshot = db.scalar(
                select(DataSnapshot).where(
                    DataSnapshot.match_id == match.id,
                    DataSnapshot.source == "public_multi_source_crawler",
                ).order_by(DataSnapshot.captured_at.desc()).limit(1)
            )
            if verification_snapshot is None:
                verification_snapshot = DataSnapshot(
                    match_id=match.id, source="public_multi_source_crawler",
                    source_status="cross_checked", payload=snapshot_payload,
                    notes="Two independent sources agree within five minutes after timezone normalization; selected kickoff is retained from the recorded source timestamp.",
                )
                db.add(verification_snapshot)
            else:
                verification_snapshot.source_status = "cross_checked"
                verification_snapshot.payload = snapshot_payload
                verification_snapshot.captured_at = now
                verification_snapshot.notes = (
                    "Two independent sources agree within five minutes after timezone normalization; selected kickoff is retained from the recorded source timestamp."
                )
            promoted += 1
        db.commit()
    baseline = build_recent_baseline_snapshots(key)
    return {"fixtures_promoted": promoted, "fixtures_skipped_unverified": skipped,
            **baseline}



def _record_source_state(league_key: str, source_name: str, *, status: str,
                         rows_seen: int = 0, error: str | None = None,
                         success: bool = False, attempted_at: datetime | None = None) -> None:
    now = attempted_at or datetime.now(timezone.utc)
    with SessionLocal() as db:
        state = db.scalar(select(CrawlerSourceState).where(
            CrawlerSourceState.league_key == league_key,
            CrawlerSourceState.source_name == source_name,
        ))
        if state is None:
            state = CrawlerSourceState(league_key=league_key, source_name=source_name)
            db.add(state)
        state.last_attempt_at = now
        state.last_status = status
        state.last_rows_seen = rows_seen
        state.last_error = error
        if success:
            state.last_success_at = now
        db.commit()


class CrawlerRecord(Base):
    __tablename__ = "crawler_quarantine_records"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    league_key: Mapped[str] = mapped_column(String(32), index=True)
    source_name: Mapped[str] = mapped_column(String(80))
    source_url: Mapped[str] = mapped_column(Text)
    source_record_id: Mapped[str] = mapped_column(String(200), index=True)
    canonical_match_key: Mapped[str | None] = mapped_column(String(320), index=True, nullable=True)
    canonical_identity_checked: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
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
    """Allow public HTTPS sources; keep credentials in request headers, never URLs."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        return False
    host = parsed.hostname.rstrip(".").lower()
    if host in {"localhost", "localhost.localdomain"}:
        return False
    try:
        addresses = {item[4][0] for item in socket.getaddrinfo(host, None)}
        return bool(addresses) and all(
            (ip := ipaddress.ip_address(address)).is_global for address in addresses
        )
    except (OSError, ValueError):
        return False

_ENGLISH_LEAGUE_TEAM_ALIASES = {
    "manutd": "manchesterunited", "manchesterutd": "manchesterunited",
    "mancity": "manchestercity",
    "nottmforest": "nottinghamforest", "nottforest": "nottinghamforest",
    "coventry": "coventrycity", "spurs": "tottenhamhotspur",
    "tottenham": "tottenhamhotspur", "brighton": "brightonhovealbion",
    "newcastle": "newcastleunited", "westham": "westhamunited",
    "wolves": "wolverhamptonwanderers", "ipswich": "ipswichtown",
    "leeds": "leedsunited", "qpr": "queensparkrangers",
    "westbrom": "westbromwichalbion", "sheffutd": "sheffieldunited",
    "sheffwed": "sheffieldwednesday", "sheffieldutd": "sheffieldunited",
    "sheffieldwed": "sheffieldwednesday", "norwich": "norwichcity",
    "hull": "hullcity", "stoke": "stokecity", "derby": "derbycounty",
    "blackburn": "blackburnrovers", "preston": "prestonnorthend",
    "charlton": "charltonathletic", "oxford": "oxfordunited",
    "swansea": "swanseacity", "cardiff": "cardiffcity",
    "luton": "lutontown", "plymouth": "plymouthargyle",
    "birmingham": "birminghamcity",
}


def _identity_team(value: Any, league_key: str | None = None) -> str:
    text = unicodedata.normalize('NFKD', str(value or '')).encode('ascii', 'ignore').decode('ascii')
    text = re.sub(r'\b(fc|cf|afc|sc|club)\b', ' ', text, flags=re.I)
    normalized = re.sub(r'[^a-z0-9]+', '', text.casefold())
    if (league_key or "").upper() in {"EPL", "EFL_CHAMPIONSHIP"}:
        return _ENGLISH_LEAGUE_TEAM_ALIASES.get(normalized, normalized)
    return normalized


def _league_local_match_date(league_key: str, kickoff: datetime) -> str:
    """Return the fixture date in the competition's local timezone, not a fixed global timezone."""
    return kickoff.astimezone(ZoneInfo(LEAGUE_TIMEZONES.get(league_key.upper(), "UTC"))).date().isoformat()


def canonical_match_key(league_key: str, row: dict[str, Any]) -> str | None:
    """Stable identity shared across sources; excludes provider-specific IDs."""
    home, away = _identity_team(row.get('home_team'), league_key), _identity_team(row.get('away_team'), league_key)
    kickoff, match_date = row.get('kickoff_utc'), row.get('match_date')
    if match_date:
        match_date = _date_key(match_date)
        if not match_date:
            return None
    elif kickoff:
        try:
            dt = datetime.fromisoformat(str(kickoff).replace('Z', '+00:00'))
            match_date = dt.astimezone(ZoneInfo(LEAGUE_TIMEZONES.get(league_key, 'UTC'))).date().isoformat()
        except (ValueError, TypeError):
            return None
    if not (home and away and match_date):
        return None
    return f'{league_key}:{str(match_date)[:10]}:{home}:{away}'


def _merge_availability_report(existing: Any, incoming: Any) -> dict[str, Any]:
    """Combine bilateral availability observations while retaining per-team times."""
    old = dict(existing) if isinstance(existing, dict) else {}
    new = dict(incoming) if isinstance(incoming, dict) else {}
    if not new:
        return old

    old_report_time = _parse_aware_utc(old.get("observed_at"))
    new_report_time = _parse_aware_utc(new.get("observed_at"))
    old_teams = old.get("teams") if isinstance(old.get("teams"), dict) else {}
    new_teams = new.get("teams") if isinstance(new.get("teams"), dict) else {}
    teams = dict(old_teams)
    team_times = []

    for side in ("home", "away"):
        previous = dict(old_teams.get(side) or {}) if isinstance(old_teams.get(side), dict) else {}
        incoming_team = dict(new_teams.get(side) or {}) if isinstance(new_teams.get(side), dict) else {}
        if previous and not previous.get("observed_at") and old_report_time:
            previous["observed_at"] = old_report_time.isoformat()
        if incoming_team and not incoming_team.get("observed_at") and new_report_time:
            incoming_team["observed_at"] = new_report_time.isoformat()
        previous_time = _parse_aware_utc(previous.get("observed_at"))
        incoming_time = _parse_aware_utc(incoming_team.get("observed_at"))
        if previous:
            teams[side] = previous
        if incoming_team:
            merged_team = dict(previous)
            for field, value in incoming_team.items():
                if value in (None, "", [], {}):
                    continue
                if field not in merged_team or merged_team.get(field) in (None, "", [], {}):
                    merged_team[field] = value
                elif incoming_time is not None and (
                    previous_time is None or incoming_time >= previous_time
                ):
                    merged_team[field] = value
            teams[side] = merged_team
        final_team = teams.get(side)
        if isinstance(final_team, dict):
            observed = _parse_aware_utc(final_team.get("observed_at"))
            if observed is not None:
                team_times.append(observed)

    result = dict(old)
    for field, value in new.items():
        if field in {"teams", "observed_at", "source_status"} or value in (None, "", [], {}):
            continue
        if field not in result or result.get(field) in (None, "", [], {}):
            result[field] = value
    if teams:
        result["teams"] = teams
    observed_candidates = [value for value in (old_report_time, new_report_time, *team_times) if value is not None]
    if observed_candidates:
        result["observed_at"] = max(observed_candidates).isoformat()
    if all(
        isinstance(teams.get(side), dict)
        and teams[side].get("status") == "third_party_reported"
        and _parse_aware_utc(teams[side].get("observed_at")) is not None
        for side in ("home", "away")
    ):
        result["source_status"] = "third_party_reported"
    else:
        result["source_status"] = new.get("source_status") or old.get("source_status") or "incomplete"
    return result


def _merge_observed_nested(
    old: Any, new: Any, field_path: str, source_name: str,
    source_url: str, observed_at: str, conflicts: list[dict[str, Any]],
) -> Any:
    """Fill nested stat gaps without discarding populated home/away observations."""
    if old in (None, "", [], {}):
        return new
    if new in (None, "", [], {}):
        return old
    if isinstance(old, dict) and isinstance(new, dict):
        merged = dict(old)
        for key, value in new.items():
            merged[key] = _merge_observed_nested(
                merged.get(key), value, f"{field_path}.{key}", source_name,
                source_url, observed_at, conflicts,
            )
        return merged
    if isinstance(old, list) and isinstance(new, list):
        merged = list(old)
        if field_path.rsplit(".", 1)[-1] in {
            "player_rows", "players", "postmatch_player_stats",
            "starting_xi", "expected_starting_xi", "substitutes",
        }:
            for item in new:
                if not isinstance(item, dict):
                    if item not in merged:
                        merged.append(item)
                    continue
                identity = item.get("player_id") or item.get("id") or item.get("player")
                found = next((
                    index for index, previous in enumerate(merged)
                    if isinstance(previous, dict) and identity not in (None, "")
                    and str(previous.get("player_id") or previous.get("id") or previous.get("player") or "") == str(identity)
                ), None)
                if found is None:
                    if item not in merged:
                        merged.append(item)
                else:
                    merged[found] = _merge_observed_nested(
                        merged[found], item, f"{field_path}[{identity}]",
                        source_name, source_url, observed_at, conflicts,
                    )
            return merged
        for item in new:
            if item not in merged:
                merged.append(item)
        return merged
    if old != new:
        conflict = {
            "field": field_path, "existing_value": old, "incoming_value": new,
            "incoming_source": source_name, "incoming_source_url": source_url,
            "observed_at": observed_at,
        }
        if conflict not in conflicts:
            conflicts.append(conflict)
    return old


def _merge_source_observation(existing: dict[str, Any], incoming: dict[str, Any], source_name: str,
                              source_url: str, source_record_id: str,
                              league_key: str | None = None) -> dict[str, Any]:
    """Fill missing values only; preserve disagreements with source attribution."""
    merged = dict(existing)
    observations = list(merged.get('_source_observations') or [])
    conflicts = list(merged.get('_field_conflicts') or [])
    observed_at = datetime.now(timezone.utc).isoformat()
    observation = next((item for item in observations if item.get("source") == source_name
                        and item.get("source_record_id") == source_record_id), None)
    observation_data = {
        "source": source_name, "source_url": source_url, "source_record_id": source_record_id,
        "observed_at": observed_at,
        "data_categories": list(incoming.get("_data_categories") or []),
        "provided_fields": incoming.get("_provided_fields") or {},
        "field_values": {
            field: incoming.get(field) for field in (
                "home_team", "away_team", "match_date", "kickoff_utc",
                "match_status", "competition", "competition_category",
                "is_adult_competition", "historical_only", "identity_only_date",
                "source_time_raw", "source_timezone_status",
            ) if incoming.get(field) not in (None, "", [], {})
        },
        "data_values": {
            field: incoming.get(field) for field in (
                "result_label", "postmatch_team_stats", "postmatch_player_stats",
                "_odds_quotes", "lineup_confirmed", "lineup_published_at",
                "formation", "starting_xi", "substitutes", "absent_players",
                "injury_suspension_list", "expected_starting_xi",
                "availability_report", "availability_observed_at",
            ) if incoming.get(field) not in (None, "", [], {})
        },
        "provider": incoming.get("_source_provider"), "domain": incoming.get("_source_domain"),
    }
    if observation is None:
        observations.append(observation_data)
    else:
        observation.update(observation_data)
    already_seen = observation is not None
    # Upgrade a date-only identity row when an independent source later supplies
    # its actual timezone-aware kickoff timestamp. Never manufacture a time from
    # a date-only archive or replace an already verified kickoff.
    incoming_kickoff = incoming.get("kickoff_utc")
    if incoming_kickoff and incoming.get("identity_only_date") is not True:
        try:
            parsed_kickoff = datetime.fromisoformat(str(incoming_kickoff).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            parsed_kickoff = None
        if (parsed_kickoff is not None and parsed_kickoff.tzinfo is not None
                and parsed_kickoff.utcoffset() is not None
                and (not merged.get("kickoff_utc") or merged.get("identity_only_date") is True
                     or merged.get("source_timezone_status") == "unknown_not_used_for_kickoff")):
            merged["kickoff_utc"] = parsed_kickoff.astimezone(timezone.utc).isoformat()
            merged.pop("identity_only_date", None)
            merged.pop("source_timezone_status", None)
    # Supplementary exports (goals/player box scores) are marked historical_only
    # because their rows are post-match observations. That flag describes the
    # export, not the canonical fixture. A verified match/results feed must be
    # allowed to clear it on the merged match record.
    if (merged.get("historical_only") is True
            and incoming.get("historical_only") is not True
            and (incoming.get("result_label") or incoming.get("match_status"))):
        merged.pop("historical_only", None)
    protected = {'_source_observations', '_field_conflicts', '_odds_quotes', '_market_quotes', '_block_payloads', '_data_categories', '_provided_fields', '_source_provider', '_source_domain', 'historical_only', 'goal_events', 'event_timeline', 'shot_map', 'postmatch_player_stats', 'postmatch_team_stats', 'odds_opening', 'availability_report', 'availability_observed_at'}
    incoming_quotes = incoming.get("_odds_quotes") if isinstance(incoming.get("_odds_quotes"), list) else []
    if incoming_quotes:
        retained_quotes = [q for q in (merged.get("_odds_quotes") or [])
                           if not isinstance(q, dict) or q.get("_source_name") != source_name]
        retained_quotes.extend({**quote, "_source_name": source_name} for quote in incoming_quotes
                               if isinstance(quote, dict))
        merged["_odds_quotes"] = retained_quotes
    incoming_market_quotes = incoming.get("_market_quotes") if isinstance(incoming.get("_market_quotes"), list) else []
    if incoming_market_quotes:
        retained_market_quotes = [q for q in (merged.get("_market_quotes") or [])
                                  if not isinstance(q, dict) or q.get("_source_name") != source_name]
        retained_market_quotes.extend({**quote, "_source_name": source_name} for quote in incoming_market_quotes
                                      if isinstance(quote, dict))
        merged["_market_quotes"] = retained_market_quotes
    if source_name == "open-matchday-odds-markets":
        # Aggregated _odds_quotes are persisted in odds_market_snapshots;
        # discard the duplicated raw selection matrix from legacy payloads.
        merged.pop("_market_quotes", None)
    for list_field in ("goal_events", "event_timeline", "shot_map", "postmatch_player_stats"):
        incoming_items = incoming.get(list_field)
        if isinstance(incoming_items, list) and incoming_items:
            current_items = list(merged.get(list_field) or [])
            if list_field == "postmatch_player_stats":
                # Re-collected ESPN rows may add team/side attribution to older
                # rows. Merge by stable player ID so the repaired row upgrades
                # the old row instead of creating duplicate player appearances.
                positions = {
                    str(item.get("player_id") or item.get("id")): index
                    for index, item in enumerate(current_items)
                    if isinstance(item, dict) and (item.get("player_id") or item.get("id")) not in (None, "")
                }
                for item in incoming_items:
                    if not isinstance(item, dict):
                        continue
                    player_id = item.get("player_id") or item.get("id")
                    index = positions.get(str(player_id)) if player_id not in (None, "") else None
                    if index is None:
                        current_items.append(item)
                        if player_id not in (None, ""):
                            positions[str(player_id)] = len(current_items) - 1
                    else:
                        old_item = current_items[index] if isinstance(current_items[index], dict) else {}
                        upgraded = dict(old_item)
                        for field, value in item.items():
                            if value not in (None, "", [], {}):
                                if isinstance(upgraded.get(field), dict) and isinstance(value, dict):
                                    upgraded[field] = {**upgraded[field], **value}
                                else:
                                    upgraded[field] = value
                        current_items[index] = upgraded
            else:
                for item in incoming_items:
                    if item not in current_items:
                        current_items.append(item)
            merged[list_field] = current_items
    incoming_blocks = incoming.get("_block_payloads")
    if isinstance(incoming_blocks, dict) and incoming_blocks:
        current_blocks = dict(merged.get("_block_payloads") or {})
        for block_name, block_payload in incoming_blocks.items():
            if not isinstance(block_payload, dict) or not block_payload:
                continue
            current_blocks[block_name] = _merge_observed_nested(
                current_blocks.get(block_name), block_payload,
                f"_block_payloads.{block_name}", source_name,
                source_url, observed_at, conflicts,
            )
        merged["_block_payloads"] = current_blocks
    incoming_availability = incoming.get("availability_report")
    if isinstance(incoming_availability, dict) and incoming_availability:
        merged["availability_report"] = _merge_availability_report(
            merged.get("availability_report"), incoming_availability
        )
    for dict_field in ("postmatch_team_stats", "odds_opening"):
        incoming_obj = incoming.get(dict_field)
        if isinstance(incoming_obj, dict) and incoming_obj:
            current_obj = dict(merged.get(dict_field) or {})
            for field_name, field_value in incoming_obj.items():
                current_obj[field_name] = _merge_observed_nested(
                    current_obj.get(field_name), field_value,
                    f"{dict_field}.{field_name}", source_name,
                    source_url, observed_at, conflicts,
                )
            merged[dict_field] = current_obj
    if incoming.get("lineup_confirmed") is True:
        incoming_lineup_time = incoming.get("lineup_published_at") or ""
        existing_lineup_time = merged.get("lineup_published_at") or ""
        if not existing_lineup_time or incoming_lineup_time >= existing_lineup_time:
            for lineup_field in ("lineup_confirmed", "lineup_published_at", "formation", "starting_xi", "substitutes", "player_positions", "shirt_numbers", "captain"):
                if incoming.get(lineup_field) not in (None, "", [], {}):
                    merged[lineup_field] = incoming[lineup_field]
    for field, value in incoming.items():
        if field == "odds_update_utc" and value:
            current_timestamp = merged.get(field) or ""
            if str(value) >= str(current_timestamp):
                merged[field] = value
            continue
        if field in protected or value in (None, '', [], {}):
            continue
        current = merged.get(field)
        if current in (None, '', [], {}):
            merged[field] = value
        elif current != value and not already_seen:
            if (league_key and field in {"home_team", "away_team"}
                    and _identity_team(current, league_key) == _identity_team(value, league_key)):
                continue
            conflicts.append({'field': field, 'existing_value': current,
                              'incoming_value': value, 'incoming_source': source_name,
                              'incoming_source_url': source_url, 'observed_at': observed_at})
    merged['_source_observations'] = observations
    if conflicts:
        merged['_field_conflicts'] = conflicts
    return merged

def validate_record(league_key: str, row: dict[str, Any], source_url: str, source_name: str) -> tuple[int, list[str]]:
    reasons: list[str] = []
    league = LEAGUES.get(league_key)
    if league_key not in CRAWLER_LEAGUES or not league or not league.get("dataset") or league.get("provider_collection_enabled") is not True:
        reasons.append("league_not_enabled_for_collection")
    if row.get("is_adult_competition") is not True:
        reasons.append("adult_men_competition_not_confirmed")
    competition = " ".join(str(row.get(k) or "") for k in ("competition", "home_team", "away_team"))
    if YOUTH_MARKERS.search(competition):
        reasons.append("youth_or_women_competition_excluded")
    for field in ("source_record_id", "home_team", "away_team"):
        if not row.get(field):
            reasons.append(f"missing_{field}")
    if row.get("historical_only") is True or row.get("identity_only_date") is True:
        if not row.get("match_date"):
            reasons.append("missing_match_date")
    elif not row.get("kickoff_utc"):
        reasons.append("missing_kickoff_utc")
    if row.get("home_team") and row.get("away_team") and str(row["home_team"]).strip().casefold() == str(row["away_team"]).strip().casefold():
        reasons.append("same_home_and_away_team")
    if row.get("kickoff_utc"):
        try:
            kickoff = datetime.fromisoformat(str(row.get("kickoff_utc", "")).replace("Z", "+00:00"))
            if kickoff.tzinfo is None:
                reasons.append("kickoff_timezone_missing")
        except (TypeError, ValueError):
            reasons.append("invalid_kickoff_utc")
    if not _safe_url(source_url):
        reasons.append("source_url_not_public_https")
    # Scores/results and post-match stats may only be stored as post-match labels.
    if any(k in row for k in ("post_xg", "post_shots", "home_shots", "away_shots", "home_corners", "away_corners", "odds")):
        reasons.append("postmatch_or_unverified_timing_fields_not_allowed")
    labels = row.get("result_label") or {}
    if row.get("match_status") in {"finished", "closed", "ended"} and (labels.get("home_score") is None or labels.get("away_score") is None):
        reasons.append("finished_match_missing_final_score")
    present = sum(1 for value in row.values() if value not in (None, "", [], {}))
    completeness = min(100, int(present / max(1, len(row)) * 100))
    score = max(0, completeness - len(reasons) * 20)
    return score, reasons



def _date_key(value: Any) -> str | None:
    """Normalize supported source date formats to ISO YYYY-MM-DD; reject unknown formats."""
    if not value:
        return None
    raw = str(value).strip()
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).date().isoformat()
    except (TypeError, ValueError):
        pass
    for date_format in ("%d/%m/%Y", "%d/%m/%y", "%Y/%m/%d"):
        try:
            return datetime.strptime(raw, date_format).date().isoformat()
        except (TypeError, ValueError):
            continue
    return None


def derive_pre_match_features(target: dict[str, Any], league_payloads: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive pre-match features only for verified adult first-team fixtures."""
    if target.get("is_adult_competition") is not True:
        return {}
    if YOUTH_MARKERS.search(" ".join(
        str(target.get(field) or "")
        for field in ("competition", "home_team", "away_team")
    )):
        return {}
    target_date = _date_key(target.get("match_date") or target.get("kickoff_utc"))
    if not target_date:
        return {}
    teams = {"home": target.get("home_team"), "away": target.get("away_team")}
    prior = []
    for payload in league_payloads:
        # Enforce the adult first-team boundary at the feature derivation layer,
        # not only at final training admission. Missing age/category evidence is
        # not treated as adult, and youth markers are excluded explicitly.
        if payload.get("is_adult_competition") is not True:
            continue
        if YOUTH_MARKERS.search(" ".join(
            str(payload.get(field) or "")
            for field in ("competition", "home_team", "away_team")
        )):
            continue
        match_date = _date_key(payload.get("match_date") or payload.get("kickoff_utc"))
        labels = payload.get("result_label") if isinstance(payload.get("result_label"), dict) else {}
        if (match_date and match_date < target_date
                and str(payload.get("match_status", "")).lower() in {"finished", "closed", "ended"}
                and labels.get("home_score") is not None and labels.get("away_score") is not None):
            prior.append((match_date, payload))
    prior.sort(key=lambda item: item[0], reverse=True)

    target_kickoff_dt = None
    try:
        target_kickoff_dt = datetime.fromisoformat(str(target.get("kickoff_utc")).replace("Z", "+00:00")) if target.get("kickoff_utc") else None
    except ValueError:
        target_kickoff_dt = None
    target_match_key = target.get("canonical_match_key")
    future_by_team: dict[str, list[dict[str, Any]]] = {side: [] for side in teams}
    target_is_upcoming = (target_kickoff_dt is not None and target_kickoff_dt > datetime.now(timezone.utc)) or (
        target_kickoff_dt is None and target_date >= datetime.now(timezone.utc).date().isoformat()
    )
    for fixture in league_payloads if target_is_upcoming else []:
        if str(fixture.get("match_status", "")).lower() not in {"scheduled", "not_started", "fixture", "upcoming"}:
            continue
        fixture_date = _date_key(fixture.get("match_date") or fixture.get("kickoff_utc"))
        if not fixture_date:
            continue
        fixture_dt = None
        try:
            fixture_dt = datetime.fromisoformat(str(fixture.get("kickoff_utc")).replace("Z", "+00:00")) if fixture.get("kickoff_utc") else datetime.fromisoformat(fixture_date + "T00:00:00+00:00")
        except ValueError:
            continue
        if target_kickoff_dt and fixture_dt < target_kickoff_dt:
            continue
        if not target_kickoff_dt and fixture_date < target_date:
            continue
        fixture_home, fixture_away = fixture.get("home_team"), fixture.get("away_team")
        for side, team_name in teams.items():
            if team_name and _identity_team(team_name) in {_identity_team(fixture_home), _identity_team(fixture_away)}:
                future_by_team[side].append({
                    "date": fixture_date, "kickoff": fixture_dt,
                    "time": fixture.get("kickoff_utc") or fixture_date,
                    "is_target": (bool(target_match_key) and fixture.get("canonical_match_key") == target_match_key) or (
                        fixture_date == target_date and _identity_team(fixture_home) == _identity_team(teams.get("home"))
                        and _identity_team(fixture_away) == _identity_team(teams.get("away"))
                    ),
                })
    for side in future_by_team:
        future_by_team[side].sort(key=lambda item: item["kickoff"])

    team_entries: dict[str, list[dict[str, Any]]] = {side: [] for side in teams}
    standings: dict[str, dict[str, float]] = {}
    for match_date, payload in prior:
        labels = payload.get("result_label") or {}
        home_name, away_name = payload.get("home_team"), payload.get("away_team")
        hs, aws = labels.get("home_score"), labels.get("away_score")
        if hs is None or aws is None:
            continue
        for side, team_name, gf, ga, is_home in (
            ("home", home_name, hs, aws, True), ("away", away_name, aws, hs, False)
        ):
            if not team_name:
                continue
            entry = {
                "date": match_date, "goals_for": gf, "goals_against": ga,
                "points": 3 if gf > ga else 1 if gf == ga else 0,
                "result": "W" if gf > ga else "D" if gf == ga else "L",
                "is_home": is_home,
                "stats": payload.get("postmatch_team_stats") or {},
            }
            for target_side, target_team in teams.items():
                if target_team and _identity_team(team_name) == _identity_team(target_team):
                    team_entries[target_side].append(entry)
            row = standings.setdefault(_identity_team(team_name), {
                "team": team_name, "points": 0, "played": 0, "gf": 0, "ga": 0,
            })
            row["points"] += entry["points"]
            row["played"] += 1
            row["gf"] += gf
            row["ga"] += ga

    derived_form: dict[str, Any] = {}
    derived_technical: dict[str, Any] = {}
    derived_schedule: dict[str, Any] = {}
    derived_pressure: dict[str, Any] = {}
    derived_workload: dict[str, Any] = {}
    derived_player_form: dict[str, Any] = {}

    for side, team_name in teams.items():
        entries = team_entries[side]
        last5, last10 = entries[:5], entries[:10]
        if entries:
            derived_form.setdefault("last5_results", {})[side] = [x["result"] for x in last5]
            derived_form.setdefault("last10_results", {})[side] = [x["result"] for x in last10]
            derived_form.setdefault("goals_for", {})[side] = sum(x["goals_for"] for x in last5)
            derived_form.setdefault("goals_against", {})[side] = sum(x["goals_against"] for x in last5)
            derived_form.setdefault("points", {})[side] = sum(x["points"] for x in last5)
            derived_form.setdefault("avg_goals_for", {})[side] = round(sum(x["goals_for"] for x in last5) / len(last5), 3)
            derived_form.setdefault("avg_goals_against", {})[side] = round(sum(x["goals_against"] for x in last5) / len(last5), 3)
            derived_form.setdefault("home_away_form", {})[side] = [x["result"] for x in last10 if x["is_home"] == (side == "home")]
            derived_form.setdefault("form_cycle", {})[side] = [x["result"] for x in last5]

        if not team_name:
            continue
        date_deltas = []
        for entry in entries:
            delta = (datetime.fromisoformat(target_date) - datetime.fromisoformat(entry["date"])).days
            date_deltas.append((delta, entry))
        for window in (7, 14, 30):
            derived_schedule.setdefault(f"matches_{window}d", {})[side] = sum(1 for delta, _ in date_deltas if 0 <= delta <= window)
        if entries:
            derived_schedule.setdefault("previous_match_time", {})[side] = entries[0]["date"]
            consecutive_away = 0
            for entry in entries:
                if entry["is_home"]:
                    break
                consecutive_away += 1
            derived_schedule.setdefault("consecutive_away_matches", {})[side] = consecutive_away
            if side == "away":
                derived_form["away_fatigue"] = {
                    "matches_last_7d": sum(1 for delta, _ in date_deltas if 0 <= delta <= 7),
                    "days_since_last_match": date_deltas[0][0] if date_deltas else None,
                }
        future_rows = future_by_team.get(side, [])
        if future_rows:
            derived_pressure.setdefault("matches_remaining", {})[side] = len(future_rows)
            next_after_target = [item for item in future_rows if not item["is_target"] and (
                target_kickoff_dt is None or item["kickoff"] > target_kickoff_dt
            )]
            if next_after_target:
                derived_schedule.setdefault("next_match_time", {})[side] = next_after_target[0]["time"]

        metric_map = {
            "shots": "shots", "shots_on_target": "shots_on_target",
            "fouls": "fouls", "corners": "corners", "rolling_possession": "possession",
            "pass_completion_rate": "pass_completion_rate", "xg": "xg",
            "tackles": "tackles", "interceptions": "interceptions", "blocked_shots": "blocked_shots",
            "saves": "saves", "crosses": "crosses", "crosses_completed": "crosses_completed", "cross_completion_rate": "cross_completion_rate",
            "offsides": "offsides", "yellow_cards": "yellow_cards", "red_cards": "red_cards",
            "xgot": "xgot", "xa": "xa", "big_chances": "big_chances",
            "box_shots": "box_shots", "box_touches": "box_touches",
        }
        for target_field, source_field in metric_map.items():
            values = []
            for entry in last5:
                pair = (entry.get("stats") or {}).get(source_field)
                if isinstance(pair, dict):
                    value = pair.get("home" if entry["is_home"] else "away")
                    if value is not None:
                        values.append(float(value))
            if values:
                derived_technical.setdefault(target_field, {})[side] = round(sum(values) / len(values), 3)
        xga_values = []
        for entry in last5:
            pair = (entry.get("stats") or {}).get("xg")
            if isinstance(pair, dict):
                value = pair.get("away" if entry["is_home"] else "home")
                if value is not None:
                    xga_values.append(float(value))
        if xga_values:
            derived_technical.setdefault("xga", {})[side] = round(sum(xga_values) / len(xga_values), 3)

    # League table is rebuilt only from final scores dated before the target fixture.
    ranked = sorted(standings.values(), key=lambda x: (-x["points"], -(x["gf"] - x["ga"]), -x["gf"], str(x["team"])))
    for side, team_name in teams.items():
        if not team_name:
            continue
        index = next((i for i, item in enumerate(ranked) if _identity_team(item["team"]) == _identity_team(team_name)), None)
        if index is not None:
            item = ranked[index]
            derived_pressure.setdefault("pre_match_rank", {})[side] = index + 1
            derived_pressure.setdefault("pre_match_points", {})[side] = int(item["points"])
            if index > 0:
                derived_pressure.setdefault("gap_to_team_above", {})[side] = int(ranked[index - 1]["points"] - item["points"])

    # Player workload and form use only player box scores from prior match dates.
    player_history: dict[str, dict[str, list[tuple[str, dict[str, Any]]]]] = {side: {} for side in teams}
    for match_date, payload in prior:
        players = payload.get("postmatch_player_stats") if isinstance(payload.get("postmatch_player_stats"), list) else []
        for player in players:
            if not isinstance(player, dict) or player.get("appearances") is False:
                continue
            player_team = player.get("team")
            if not player_team:
                continue
            for side, target_team in teams.items():
                if target_team and _identity_team(player_team) == _identity_team(target_team):
                    pid = str(player.get("player_id") or player.get("name") or "")
                    if pid:
                        rows_for_player = player_history[side].setdefault(pid, [])
                        existing_index = next(
                            (index for index, (existing_date, _) in enumerate(rows_for_player)
                             if existing_date == match_date),
                            None,
                        )
                        if existing_index is None:
                            rows_for_player.append((match_date, player))
                        else:
                            existing_player = rows_for_player[existing_index][1]
                            def player_row_quality(item):
                                return (
                                    sum(1 for value in item.values() if value not in (None, "", [], {})),
                                    float(item.get("minutes") or 0),
                                )
                            if player_row_quality(player) > player_row_quality(existing_player):
                                rows_for_player[existing_index] = (match_date, player)
    for side, players_by_id in player_history.items():
        workload_rows, form_rows = [], []
        for pid, appearances in players_by_id.items():
            appearances.sort(key=lambda x: x[0], reverse=True)
            last30 = [(d, p) for d, p in appearances
                      if 0 <= (datetime.fromisoformat(target_date) - datetime.fromisoformat(d)).days <= 30]
            last14 = [(d, p) for d, p in last30
                      if (datetime.fromisoformat(target_date) - datetime.fromisoformat(d)).days <= 14]
            last7 = [(d, p) for d, p in last30
                     if (datetime.fromisoformat(target_date) - datetime.fromisoformat(d)).days <= 7]
            latest_date = appearances[0][0]
            rest_days = (datetime.fromisoformat(target_date) - datetime.fromisoformat(latest_date)).days
            appearance_by_date = {date: player for date, player in appearances}
            team_last10_dates = [entry["date"] for entry in team_entries[side][:10]]
            consecutive_appearances = 0
            consecutive_starts = 0
            consecutive_substitute_appearances = 0
            for match_date in team_last10_dates:
                player = appearance_by_date.get(match_date)
                if player is None:
                    break
                consecutive_appearances += 1
                if player.get("starter") is not True:
                    break
                consecutive_starts += 1
            for match_date in team_last10_dates:
                player = appearance_by_date.get(match_date)
                if player is None or player.get("starter") is not False:
                    break
                consecutive_substitute_appearances += 1
            substitute_to_start_count = 0
            for newer_date, older_date in zip(team_last10_dates, team_last10_dates[1:]):
                newer, older = appearance_by_date.get(newer_date), appearance_by_date.get(older_date)
                if newer is not None and older is not None and newer.get("starter") is True and older.get("starter") is False:
                    substitute_to_start_count += 1
            workload_rows.append({
                "player_id": pid, "appearances_7d": len(last7), "appearances_14d": len(last14),
                "appearances_30d": len(last30),
                "minutes_7d": sum(int(p.get("minutes") or 0) for _, p in last7),
                "minutes_14d": sum(int(p.get("minutes") or 0) for _, p in last14),
                "minutes_30d": sum(int(p.get("minutes") or 0) for _, p in last30),
                "rest_days": rest_days, "consecutive_starts": consecutive_starts,
                "consecutive_appearances": consecutive_appearances,
                "consecutive_substitute_appearances": consecutive_substitute_appearances,
                "substitute_to_start_count": substitute_to_start_count,
            })
            form_row = {
                "player_id": pid, "name": appearances[0][1].get("name"),
                "last5_appearances": [p for _, p in appearances[:5]],
                "last10_appearances": [p for _, p in appearances[:10]],
                "starts": sum(1 for _, p in appearances[:5] if p.get("starter") is True),
                "minutes": sum(int(p.get("minutes") or 0) for _, p in appearances[:5]),
                "goals": sum(int(p.get("goals") or 0) for _, p in appearances[:5]),
                "assists": sum(int(p.get("assists") or 0) for _, p in appearances[:5]),
                "shots": sum(int(p.get("shots") or 0) for _, p in appearances[:5]),
                "yellow_cards": sum(int(p.get("yellow") or 0) for _, p in appearances[:5]),
                "red_cards": sum(int(p.get("red") or 0) for _, p in appearances[:5]),
            }
            for metric in ("rating", "passes", "tackles", "xg", "xa"):
                metric_values = [float(p[metric]) for _, p in appearances[:5] if p.get(metric) is not None]
                if metric_values:
                    form_row["ratings" if metric == "rating" else metric] = round(sum(metric_values) / len(metric_values), 3)
            form_rows.append(form_row)
        if workload_rows:
            for field_name in ("appearances_7d", "appearances_14d", "appearances_30d",
                               "minutes_7d", "minutes_14d", "minutes_30d",
                               "rest_days", "consecutive_starts", "consecutive_appearances",
                               "consecutive_substitute_appearances", "substitute_to_start_count"):
                derived_workload.setdefault(field_name, {})[side] = [
                    item.get(field_name) for item in workload_rows
                ]
        if form_rows:
            field_map = {
                "player_last5_appearances": "last5_appearances",
                "player_last10_appearances": "last10_appearances",
                "starts": "starts", "minutes": "minutes", "goals": "goals",
                "assists": "assists", "shots": "shots",
                "yellow_cards": "yellow_cards", "red_cards": "red_cards",
                "ratings": "ratings", "passes": "passes", "tackles": "tackles",
                "xg": "xg", "xa": "xa",
            }
            for target_field, source_field in field_map.items():
                derived_player_form.setdefault(target_field, {})[side] = [
                    item.get(source_field) for item in form_rows
                ]

    output = {}
    if derived_form: output["derived_team_form"] = derived_form
    if derived_technical: output["derived_team_technical_trends"] = derived_technical
    if derived_schedule: output["derived_schedule_density"] = derived_schedule
    if derived_pressure: output["derived_table_pressure"] = derived_pressure
    if derived_workload: output["derived_player_workload"] = derived_workload
    if derived_player_form: output["derived_player_form"] = derived_player_form
    output["derived_pre_match_source"] = "same_league_completed_matches_strictly_before_fixture"
    output["derived_as_of_match_date"] = target_date
    output["derived_max_input_match_date"] = max((date for date, _ in prior), default=None)
    return output


def _compact_derivation_payload(
    payload: dict[str, Any], stats_cutoff_date: str | None = None,
    stats_ceiling_date: str | None = None,
    detailed_team_keys: set[str] | None = None,
    league_key: str | None = None,
) -> dict[str, Any]:
    """Keep outcomes for all history, detailed stats only in the relevant recent window."""
    match_day = None
    raw_match_date = str(payload.get("match_date") or "")[:10]
    for date_format in ("%Y-%m-%d", "%d/%m/%Y", "%d/%m/%y"):
        try:
            match_day = datetime.strptime(raw_match_date, date_format).date()
            break
        except ValueError:
            continue
    if match_day is None and payload.get("kickoff_utc"):
        try:
            match_day = datetime.fromisoformat(
                str(payload.get("kickoff_utc")).replace("Z", "+00:00")
            ).date()
        except ValueError:
            pass
    retain_match_stats = True
    if stats_cutoff_date:
        try:
            retain_match_stats = bool(
                match_day and match_day >= datetime.fromisoformat(stats_cutoff_date).date()
            )
        except ValueError:
            retain_match_stats = False
    if stats_ceiling_date:
        try:
            retain_match_stats = bool(
                retain_match_stats
                and match_day
                and match_day <= datetime.fromisoformat(stats_ceiling_date).date()
            )
        except ValueError:
            retain_match_stats = False
    if detailed_team_keys is not None:
        home_key = _identity_team(payload.get("home_team"), league_key)
        away_key = _identity_team(payload.get("away_team"), league_key)
        retain_match_stats = bool(
            retain_match_stats
            and ({home_key, away_key} & detailed_team_keys)
        )
    stats = payload.get("postmatch_team_stats") if retain_match_stats else {}
    stats = stats if isinstance(stats, dict) else {}
    stat_fields = (
        "shots", "shots_on_target", "fouls", "corners", "possession",
        "pass_completion_rate", "xg", "tackles", "interceptions",
        "blocked_shots", "saves", "crosses", "crosses_completed",
        "cross_completion_rate", "offsides", "yellow_cards", "red_cards",
        "xgot", "xa", "big_chances", "box_shots", "box_touches",
    )
    players = payload.get("postmatch_player_stats") if retain_match_stats else []
    player_fields = (
        "team", "player_id", "name", "starter", "appearances", "minutes", "goals",
        "assists", "shots", "yellow", "red", "rating", "passes",
        "tackles", "xg", "xa",
    )
    # ESPN frequently omits player.team/side from box-score rows while
    # returning the same match's home/away roster. Attribute only by exact
    # player ID membership in that same match; never infer from name alone.
    roster_team_by_player: dict[str, str] = {}
    for roster_field in ("postmatch_official_lineup", "starting_xi"):
        roster = payload.get(roster_field)
        if not isinstance(roster, dict):
            continue
        for side in ("home", "away"):
            team_name = payload.get("home_team") if side == "home" else payload.get("away_team")
            for roster_player in roster.get(side) or []:
                if not isinstance(roster_player, dict):
                    continue
                player_id = (
                    roster_player.get("player_id")
                    or roster_player.get("id")
                    or roster_player.get("player")
                )
                if player_id not in (None, "") and team_name:
                    roster_team_by_player.setdefault(str(player_id), str(team_name))
    compact_players = []
    if isinstance(players, list):
        for player in players:
            if not isinstance(player, dict):
                continue
            compact = {
                field: player.get(field) for field in player_fields if field in player
            }
            if not compact.get("name") and player.get("player_name"):
                compact["name"] = player["player_name"]
            if not compact.get("team"):
                player_id = player.get("player_id") or player.get("id")
                side = str(player.get("side") or "").strip().lower()
                if side in {"home", "away"}:
                    compact["team"] = (
                        payload.get("home_team") if side == "home"
                        else payload.get("away_team")
                    )
                elif player_id not in (None, ""):
                    compact["team"] = roster_team_by_player.get(str(player_id))
            compact_players.append(compact)
    return {
        "match_date": match_day.isoformat() if match_day else payload.get("match_date"),
        "kickoff_utc": payload.get("kickoff_utc"),
        "match_status": payload.get("match_status"),
        "is_adult_competition": payload.get("is_adult_competition"),
        "competition": payload.get("competition"),
        "result_label": payload.get("result_label"),
        "home_team": payload.get("home_team"),
        "away_team": payload.get("away_team"),
        "canonical_match_key": payload.get("canonical_match_key"),
        "postmatch_team_stats": {
            field: stats.get(field) for field in stat_fields if field in stats
        },
        "postmatch_player_stats": compact_players,
    }


def audit_data_blocks(payload: dict[str, Any], blocks: dict[str, dict[str, Any]],
                      source_observations: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per-block completeness, source independence, timing, identity and numeric sanity audit."""
    audit: dict[str, dict[str, Any]] = {}
    kickoff = payload.get("kickoff_utc")
    captured = payload.get("observed_at") or payload.get("pulled_at")
    kickoff_dt = None
    captured_dt = None
    try:
        kickoff_dt = datetime.fromisoformat(str(kickoff).replace("Z", "+00:00")) if kickoff else None
        if kickoff_dt is None and payload.get("match_date"):
            kickoff_dt = datetime.fromisoformat(str(payload.get("match_date"))[:10] + "T00:00:00+00:00")
        captured_dt = datetime.fromisoformat(str(captured).replace("Z", "+00:00")) if captured else None
    except ValueError:
        pass
    identity_ok = bool(payload.get("home_team") and payload.get("away_team")
                       and payload.get("match_date") and payload.get("canonical_match_key"))
    identity_conflicts = payload.get("_field_conflicts") if isinstance(payload.get("_field_conflicts"), list) else []
    for conflict in identity_conflicts:
        if conflict.get("field") == "match_date" and str(conflict.get("existing_value"))[:10] != str(conflict.get("incoming_value"))[:10]:
            identity_ok = False
        if conflict.get("field") in {"home_team", "away_team"} and _identity_team(conflict.get("existing_value")) != _identity_team(conflict.get("incoming_value")):
            identity_ok = False
    for block_key, spec in DATA_BLOCKS.items():
        block = blocks.get(block_key) or {}
        present_fields = [field for field in spec["fields"] if block.get(field) not in (None, "", [], {})]
        missing = [field for field in spec["fields"] if field not in present_fields]
        completeness = round(len(present_fields) / max(1, len(spec["fields"])), 4)
        derived_support = {
            "06_team_form": {"05_result_labels", "16_postmatch_team_stats"},
            "07_team_technical_trends": {"16_postmatch_team_stats"},
            "08_player_form": {"17_postmatch_player_stats"},
            "09_player_workload": {"17_postmatch_player_stats"},
            "12_schedule_density": {"01_match_basics", "05_result_labels"},
            "13_table_pressure": {"05_result_labels"},
        }
        relevant_categories = {block_key} | derived_support.get(block_key, set())
        independent_sources = sorted({
            str(item.get("provider") or item.get("domain") or
                (urlparse(str(item.get("source_url") or "")).netloc if item.get("source_url") else ""))
            for item in source_observations
            if (item.get("provider") or item.get("domain") or item.get("source_url"))
            and relevant_categories.intersection(set(item.get("data_categories") or []))
        })
        phase = spec["phase"]
        block_observations = [item for item in source_observations if relevant_categories.intersection(set(item.get("data_categories") or []))]
        observation_times = []
        for observation in block_observations:
            try:
                observed_value = observation.get("observed_at")
                if observed_value:
                    observation_times.append(datetime.fromisoformat(str(observed_value).replace("Z", "+00:00")))
            except ValueError:
                continue
        block_captured_dt = max(observation_times) if observation_times else captured_dt
        time_valid = None
        if kickoff_dt and block_captured_dt:
            if phase == "pre":
                time_valid = block_captured_dt < kickoff_dt
            elif phase == "post":
                time_valid = block_captured_dt >= kickoff_dt
            else:
                time_valid = True
        odds_quote_age_minutes = None
        if block_key in {"14_odds", "15_market_movement"}:
            all_quote_times = []
            current_quote_times = []
            for quote in payload.get("_odds_quotes") or []:
                if not isinstance(quote, dict) or not quote.get("captured_at"):
                    continue
                try:
                    quote_time = datetime.fromisoformat(str(quote.get("captured_at")).replace("Z", "+00:00"))
                    if kickoff_dt and quote_time < kickoff_dt:
                        all_quote_times.append(quote_time)
                        if quote.get("source_marks_opening") is not True:
                            current_quote_times.append(quote_time)
                except ValueError:
                    continue
            observation_time = block_captured_dt or captured_dt
            if kickoff_dt and observation_time and observation_time >= kickoff_dt:
                time_valid = bool(all_quote_times)
            elif not current_quote_times or observation_time is None:
                time_valid = False
            else:
                latest_quote_time = max(current_quote_times)
                odds_quote_age_minutes = round((observation_time - latest_quote_time).total_seconds() / 60.0, 2)
                time_valid = bool(time_valid is True and -5 <= odds_quote_age_minutes <= 30)
        if block_key == "10_lineup" and (payload.get("lineup_published_at") or payload.get("lineup_observed_at")):
            try:
                lineup_evidence_time = payload.get("lineup_published_at") or payload.get("lineup_observed_at")
                published_at = datetime.fromisoformat(str(lineup_evidence_time).replace("Z", "+00:00"))
                evidence_status = payload.get("lineup_source_status")
                evidence_valid = (
                    bool(payload.get("lineup_published_at"))
                    or evidence_status == "third_party_complete_team_sheets_observed_before_kickoff"
                )
                time_valid = bool(evidence_valid and kickoff_dt and published_at < kickoff_dt)
            except ValueError:
                time_valid = False
        if block_key in {"06_team_form", "07_team_technical_trends", "08_player_form", "09_player_workload", "12_schedule_density", "13_table_pressure"}:
            as_of_date = str(payload.get("derived_as_of_match_date") or "")[:10]
            max_input_date = str(payload.get("derived_max_input_match_date") or "")[:10]
            target_match_date = str(payload.get("match_date") or "")[:10]
            time_valid = bool(as_of_date and max_input_date and target_match_date == as_of_date and max_input_date < as_of_date)
        if payload.get("historical_only"):
            has_block_data = any(block.get(field) not in (None, "", [], {}) for field in spec["fields"])
            if block_key == "05_result_labels" and payload.get("match_status") == "finished":
                time_valid = bool(payload.get("result_label")) and has_block_data
            elif block_key == "16_postmatch_team_stats" and payload.get("match_status") == "finished":
                time_valid = has_block_data
            elif block_key == "17_postmatch_player_stats" and payload.get("match_status") == "player_detail":
                time_valid = has_block_data
            elif block_key == "18_event_timeline" and payload.get("match_status") == "event_detail":
                time_valid = has_block_data
            elif block_key == "19_shot_map" and payload.get("match_status") == "finished":
                time_valid = bool(block.get("shot_location"))
        numeric_issues = []
        def walk_numeric(field_name: str, value: Any):
            if isinstance(value, dict):
                for child_name, child_value in value.items():
                    yield from walk_numeric(f"{field_name}.{child_name}", child_value)
            elif isinstance(value, list):
                for child_value in value:
                    yield from walk_numeric(field_name, child_value)
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                yield field_name, value
        for field, value in block.items():
            for nested_field, item in walk_numeric(field, value):
                if item < 0 and not any(token in nested_field for token in ("line", "handicap", "movement", "change")):
                    numeric_issues.append(f"{nested_field}:negative")
                if ("rate" in nested_field or "possession" in nested_field) and item > 100:
                    numeric_issues.append(f"{nested_field}:over_100")
                if ("odds" in nested_field or "price" in nested_field) and item <= 1:
                    numeric_issues.append(f"{nested_field}:decimal_odds_not_above_1")
                # Player-form/workload blocks store cumulative minutes across
                # multiple prior appearances, not a single-match duration.
                minutes_limit = 650 if block_key == "08_player_form" else 900 if block_key == "09_player_workload" else 130
                if "minute" in nested_field and item > 130:
                    numeric_issues.append(f"{nested_field}:minute_out_of_range")
                if "minutes" in nested_field and item > minutes_limit:
                    numeric_issues.append(f"{nested_field}:minutes_out_of_range")
        source_independence_ok = len(independent_sources) >= 2 or block_key == "20_data_quality"
        if block_key == "20_data_quality":
            source_independence_status = "not_applicable_system_generated"
        else:
            source_independence_status = "passed" if len(independent_sources) >= 2 else "insufficient_independent_sources"
        data_origin = block.get("_data_origin") or ("derived" if block_key in {"06_team_form", "07_team_technical_trends", "08_player_form", "09_player_workload", "12_schedule_density", "13_table_pressure"} else "system_generated" if block_key == "20_data_quality" else "source_observed" if completeness > 0 else "missing")
        accepted = completeness == 1 and source_independence_ok and time_valid is True and identity_ok and not numeric_issues
        audit[block_key] = {
            "field_completeness": completeness,
            "missing_fields": [field for field in spec["fields"] if field not in block or block.get(field) in (None, "", [], {})],
            "independent_source_count": len(independent_sources),
            "independent_sources": independent_sources,
            "time_valid": time_valid,
            "odds_quote_age_minutes": odds_quote_age_minutes if block_key in {"14_odds", "15_market_movement"} else None,
            "match_identity_valid": identity_ok,
            "numeric_anomaly_checks": "failed" if numeric_issues else "passed",
            "numeric_anomalies": numeric_issues,
            "data_origin": data_origin,
            "source_independence_status": source_independence_status,
            "derived_as_of_match_date": payload.get("derived_as_of_match_date") if block_key in {"06_team_form", "07_team_technical_trends", "08_player_form", "09_player_workload", "12_schedule_density", "13_table_pressure"} else None,
            "acceptance_status": "accepted" if accepted else "incomplete_or_unverified",
        }
    return audit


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
            "kickoff_utc": kickoff, "match_status": status, "is_adult_competition": True, "feature_scope": "outcome_label_only",
            "result_label": {
                "home_score": int(raw["FTHG"]) if status == "finished" else None,
                "away_score": int(raw["FTAG"]) if status == "finished" else None,
                "half_home_score": int(raw["HTHG"]) if raw.get("HTHG") not in (None, "") else None,
                "half_away_score": int(raw["HTAG"]) if raw.get("HTAG") not in (None, "") else None,
            },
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
    raise HTTPException(status_code=410, detail={"status": "legacy_single_source_crawler_disabled", "use": "/v1/crawler/collect-registered/{league_key}"})
    key = league_key.upper()
    if key not in CRAWLER_LEAGUES:
        raise HTTPException(status_code=403, detail={"status": "league_not_enabled_for_collection"})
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
                response = await client.get(url, headers=request_headers, timeout=45 if request_headers else 25)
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
                            CrawlerRecord.source_name == name,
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
            "note": "All saved records remain quarantined; outcomes are labels only and never pre-match features."}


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



# Multi-source collection route. Sources are explicit per-league registrations, not
# discovered from arbitrary pages. Each source fails independently.
from app.services.source_adapters import load_source_registry, parse_source_payload, SourceConfigError
from app.services.odds_math import classify_snapshot_stage, validate_market_snapshot
from app.services.data_catalog import DATA_BLOCKS, build_block_payloads, missing_fields, source_category_gaps


@router.get("/v1/crawler/sources")
def list_registered_sources(x_collection_token: str | None = Header(default=None)):
    _authorize(x_collection_token)
    try:
        registry = load_source_registry()
    except SourceConfigError as exc:
        raise HTTPException(status_code=503, detail={"status": "invalid_source_registry", "reason": str(exc)})
    return {
        "registered_leagues": sorted(registry),
        "source_count": sum(len(items) for items in registry.values()),
        "sources": [
            {"league_key": league, "name": source["name"],
             "provider": source.get("provider", "public_feed"),
             "status": source.get("status", "registered"),
             "format": source.get("format"), "url": source.get("url")}
            for league, items in registry.items() for source in items
        ],
        "note": "Only explicitly registered public HTTPS sources are fetched. Empty registry means no registered multi-source feeds."
    }


def _has_observed_value(value):
    if isinstance(value, dict):
        return any(_has_observed_value(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_observed_value(item) for item in value)
    return value not in (None, "")


def _observed_categories_for_row(row: dict[str, Any], source: dict[str, Any]) -> list[str]:
    configured = list(source.get("data_categories") or [])
    observed = []
    for category in configured:
        present = False
        if category == "01_match_basics":
            present = bool(row.get("match_date") and row.get("home_team") and row.get("away_team"))
        elif category == "02_team_identity":
            present = bool(row.get("home_team_id") or row.get("away_team_id") or row.get("team_ids"))
        elif category == "03_venue":
            present = any(_has_observed_value(row.get(field)) for field in ("venue_name", "venue_city", "venue_country", "venue_capacity"))
        elif category == "04_referee":
            present = any(_has_observed_value(row.get(field)) for field in ("referee_id", "referee_name", "referee_country"))
        elif category == "05_result_labels":
            labels = row.get("result_label") if isinstance(row.get("result_label"), dict) else {}
            present = labels.get("home_score") is not None and labels.get("away_score") is not None
        elif category == "10_lineup":
            present = any(_has_observed_value(row.get(field)) for field in ("starting_xi", "expected_starting_xi", "substitutes", "absent_players", "injury_suspension_list"))
        elif category == "11_coach_tactics":
            present = any(_has_observed_value(row.get(field)) for field in ("coach_name", "coach_id", "coach_tactical_profile", "team_tactical_profile"))
        elif category == "14_odds":
            present = bool(row.get("_odds_quotes") or row.get("odds_opening"))
        elif category == "15_market_movement":
            present = bool(row.get("_odds_quotes") or row.get("_market_quotes"))
        elif category == "16_postmatch_team_stats":
            present = _has_observed_value(row.get("postmatch_team_stats"))
        elif category == "17_postmatch_player_stats":
            present = _has_observed_value(row.get("postmatch_player_stats"))
        elif category == "18_event_timeline":
            present = _has_observed_value(row.get("event_timeline") or row.get("goal_events"))
        elif category == "19_shot_map":
            present = _has_observed_value(row.get("shot_map"))
        else:
            field_map = source.get("provided_fields") if isinstance(source.get("provided_fields"), dict) else {}
            fields = field_map.get(category) or []
            present = any(_has_observed_value(row.get(field)) for field in fields)
        if present:
            observed.append(category)
    return observed

@router.post("/v1/crawler/collect-registered/{league_key}")
async def collect_registered_sources_endpoint(
    league_key: str,
    dry_run: bool = Query(default=False),
    x_collection_token: str | None = Header(default=None),
):
    def run_collection():
        return asyncio.run(collect_registered_sources(
            league_key, dry_run=dry_run, x_collection_token=x_collection_token
        ))
    return await asyncio.to_thread(run_collection)


_collection_state_lock = threading.Lock()
_collections_in_progress: set[str] = set()


async def collect_registered_sources(
    league_key: str,
    dry_run: bool = Query(default=False),
    x_collection_token: str | None = Header(default=None),
):
    """Serialize full-league collection with model training and deduplicate league refreshes."""
    key = league_key.upper()
    with _collection_state_lock:
        if key in _collections_in_progress:
            return {
                "status": "already_running",
                "league_key": key,
                "sources_attempted": 0,
                "stored": 0,
                "note": "A collection for this league is already active or waiting for the training memory gate.",
            }
        _collections_in_progress.add(key)
    acquired = False
    try:
        # Collection can parse many full-league pages and ORM records. Do not run
        # it concurrently with the model trainer on the 512 MiB service.
        owner_before_wait = heavy_operation_owner()
        acquired = await asyncio.to_thread(acquire_heavy_operation, f"crawler:{key}", 0)
        if not acquired:
            owner = heavy_operation_owner() or owner_before_wait
            logger.info("crawler memory gate busy league=%s owner=%s", key, owner)
            return {
                "status": "memory_gate_busy", "league_key": key,
                "memory_gate_owner": owner,
                "sources_attempted": 0, "stored": 0,
            }
        logger.info("crawler acquired memory gate league=%s", key)
        logger.info("crawler acquired memory gate league=%s", key)
        return await _collect_registered_sources_unlocked(
            league_key, dry_run=dry_run, x_collection_token=x_collection_token
        )
    finally:
        if acquired:
            release_heavy_operation(f"crawler:{key}")
        with _collection_state_lock:
            _collections_in_progress.discard(key)


async def _collect_registered_sources_unlocked(
    league_key: str,
    dry_run: bool = Query(default=False),
    x_collection_token: str | None = Header(default=None),
):
    """Fetch every explicitly registered source for a league, independently."""
    logger.info("crawler collection entered league=%s", league_key.upper())
    _authorize(x_collection_token)
    key = league_key.upper()
    if key not in CRAWLER_LEAGUES:
        raise HTTPException(status_code=403, detail={"status": "league_not_enabled_for_collection"})
    try:
        registry = load_source_registry()
    except SourceConfigError as exc:
        raise HTTPException(status_code=503, detail={"status": "invalid_source_registry", "reason": str(exc)})
    sources = registry.get(key, [])
    logger.info("crawler source registry loaded league=%s sources=%s", key, len(sources))
    if not sources:
        return {"status": "no_sources_registered", "league_key": key, "sources_attempted": 0,
                "stored": 0, "note": "No verified multi-source feed is registered for this league; no single-site fallback is presented as multi-source."}
    sources = _prioritize_fixture_identity_sources(sources)
    identity_source_count = sum(
        1 for source in sources if source.get("name") in FIXTURE_IDENTITY_SOURCE_ALLOWLIST
    )
    promotion_summary = None

    # Global one-time migration must run before any source can be skipped as fresh.
    # It consolidates duplicate observations across every enabled league, then adds
    # a database uniqueness guard so concurrent collection cannot reinsert a fixture.
    if not dry_run:
        migration_now = datetime.now(timezone.utc)
        with SessionLocal() as db:
            pending_identity_count = db.scalar(
                select(func.count()).select_from(CrawlerRecord).where(
                    CrawlerRecord.canonical_identity_checked.is_(False)
                )
            ) or 0
            if pending_identity_count:
                # Bound legacy identity migration memory on the 512 MiB Render instance.
                # Never materialize the entire crawler table or retain all ORM JSON payloads.
                last_legacy_id = 0
                migrated_count = 0
                while True:
                    legacy_batch = db.scalars(
                        select(CrawlerRecord)
                        .where(
                            CrawlerRecord.id > last_legacy_id,
                            CrawlerRecord.canonical_identity_checked.is_(False),
                        )
                        .order_by(CrawlerRecord.id.asc())
                        .limit(64)
                    ).all()
                    if not legacy_batch:
                        break
                    for legacy in legacy_batch:
                        last_legacy_id = legacy.id
                        legacy.payload = legacy.payload or {}
                        legacy_league = legacy.league_key
                        legacy_key = canonical_match_key(legacy_league, legacy.payload)
                        legacy.canonical_identity_checked = True
                        if not legacy_key:
                            migrated_count += 1
                            continue
                        prior = db.scalar(
                            select(CrawlerRecord)
                            .where(
                                CrawlerRecord.league_key == legacy_league,
                                CrawlerRecord.canonical_match_key == legacy_key,
                                CrawlerRecord.id != legacy.id,
                            )
                            .order_by(CrawlerRecord.id.asc())
                            .limit(1)
                        )
                        if prior is not None:
                            duplicate_payload = legacy.payload
                            prior.payload = _merge_source_observation(
                                prior.payload or {}, duplicate_payload, legacy.source_name,
                                legacy.source_url, legacy.source_record_id, legacy_league,
                            )
                            prior_observations = list(prior.payload.get("_source_observations") or [])
                            for observation in duplicate_payload.get("_source_observations") or []:
                                if observation not in prior_observations:
                                    prior_observations.append(observation)
                            prior.payload["_source_observations"] = prior_observations
                            prior_conflicts = list(prior.payload.get("_field_conflicts") or [])
                            for conflict in duplicate_payload.get("_field_conflicts") or []:
                                if conflict not in prior_conflicts:
                                    prior_conflicts.append(conflict)
                            if prior_conflicts:
                                prior.payload["_field_conflicts"] = prior_conflicts
                            score, reasons = validate_record(
                                legacy_league, prior.payload, prior.source_url, prior.source_name
                            )
                            prior.quality_score = max(score, prior.quality_score or 0, legacy.quality_score or 0)
                            prior.reasons = reasons
                            prior.status = "quarantined" if not reasons else "rejected"
                            db.delete(legacy)
                        else:
                            legacy.canonical_match_key = legacy_key
                        migrated_count += 1
                    db.commit()
                    db.expunge_all()
                    gc.collect()
                logger.info(
                    "crawler legacy identity migration complete league=%s processed=%s",
                    key, migrated_count,
                )
            db.execute(text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_crawler_match_identity "
                "ON crawler_quarantine_records (league_key, canonical_match_key)"
            ))
            db.commit()

    source_results = []
    total_seen = total_stored = 0
    # Re-derive only fixtures actually inserted or enriched in this collection pass.
    # The full league history remains a read-only feature input, not a repeated target set.
    touched_record_ids: set[int] = set()
    touched_match_dates: set[str] = set()
    # Backfill a bounded quarantine slice before network collection. This keeps
    # the history-complement loop progressing even when a slow provider/source
    # stalls later in the same league's collection pass.
    if not dry_run:
        try:
            from app.services.crawler_training_bridge import promote_completed_crawler_history
            early_backfill = promote_completed_crawler_history(key, max_records=50)
            logger.info(
                "crawler early history backlog league=%s promoted=%s partial=%s skipped_identity=%s",
                key,
                early_backfill.get("history_promoted", 0),
                early_backfill.get("history_partial_enrichment", 0),
                early_backfill.get("history_skipped_identity", 0),
            )
        except Exception:
            logger.exception("crawler early history backlog failed league=%s", key)
    logger.info("crawler source-gap scan start league=%s batch=64", key)
    with SessionLocal() as db:
        source_gap_flags = _source_gap_flags(db, key, sources)
    logger.info(
        "crawler source-gap scan complete league=%s incomplete_sources=%s",
        key, sum(1 for value in source_gap_flags.values() if value),
    )
    async with httpx.AsyncClient(timeout=25, follow_redirects=False,
                                 headers={"User-Agent": "FootballAIPro-DataCollector/2.0"}) as client:
        for source_index, source in enumerate(sources):
            # Once every configured identity source has been attempted (including
            # fresh skips and source errors), promote before slower optional feeds.
            if promotion_summary is None and source_index >= identity_source_count:
                promotion_summary = promote_verified_upcoming_fixtures(key)
            # Authorized provider APIs are permitted. Public-site crawler
            # registration remains restricted separately in source_adapters.
            name, fmt = source["name"], source["format"]
            provider = str(source.get("provider") or name).strip().lower()
            now_utc = datetime.now(timezone.utc)
            season_year = now_utc.year if now_utc.month >= 7 else now_utc.year - 1
            calendar_year = now_utc.year
            url = str(source["url"]).replace("{today}", now_utc.strftime("%Y%m%d")).replace(
                "{calendar_year}", str(calendar_year)).replace(
                "{past_180_days}", (now_utc - timedelta(days=180)).strftime("%Y%m%d")).replace(
                "{week_ahead}", (now_utc + timedelta(days=7)).strftime("%Y%m%d")).replace(
                "{past_week_iso}", (now_utc - timedelta(days=7)).date().isoformat()).replace(
                "{week_ahead_iso}", (now_utc + timedelta(days=7)).date().isoformat()).replace(
                "{season_year}", str(season_year))
            result = {"source": name, "provider": provider,
                      "format": fmt, "url": url, "status": "failed",
                      "rows_seen": 0, "stored": 0}
            try:
                with SessionLocal() as db:
                    due, due_reason = _source_refresh_due(
                        db, key, source, now_utc,
                        has_gaps=source_gap_flags.get(name, False),
                    )
            except Exception as exc:
                result.update({
                    "status": "source_state_check_failed",
                    "reason": f"isolated_source_state_failure:{type(exc).__name__}",
                })
                source_results.append(result)
                continue
            if not due:
                logger.info(
                    "crawler source skipped fresh league=%s source=%s reason=%s",
                    key, name, due_reason,
                )
                result.update({"status": "skipped_fresh", "skip_reason": due_reason})
                source_results.append(result)
                continue
            logger.info("crawler source start league=%s source=%s", key, name)
            try:
                _record_source_state(key, name, status="fetching", attempted_at=now_utc)
            except Exception as exc:
                result.update({
                    "status": "source_state_write_failed",
                    "reason": f"isolated_source_state_failure:{type(exc).__name__}",
                })
                source_results.append(result)
                continue
            request_headers = {}
            understat_errors = []
            if provider == "understat":
                request_headers = {
                    "User-Agent": "Mozilla/5.0 (compatible; FootballAIProCrawler/1.0)",
                    "X-Requested-With": "XMLHttpRequest",
                    "Referer": "https://understat.com/",
                    "Accept": "application/json, text/javascript, */*; q=0.01",
                }
            if provider == "sportmonks":
                token = os.getenv(str(source.get("auth_env_var") or "SPORTMONKS_API_TOKEN"), "")
                if not token:
                    result.update({"status": "missing_credentials", "reason": "SPORTMONKS_API_TOKEN_not_configured"})
                    _record_source_state(key, name, status="missing_credentials", error="SPORTMONKS_API_TOKEN_not_configured", attempted_at=now_utc)
                    source_results.append(result)
                    continue
                request_headers[str(source.get("auth_header") or "Authorization")] = token
                league_id = _SPORTMONKS_LEAGUE_ID_CACHE.get(key)
                if not league_id:
                    search_name = quote(str(source.get("league_name") or LEAGUES[key]["name"]))
                    search_url = f"https://api.sportmonks.com/v3/football/leagues/search/{search_name}?include=country&per_page=50"
                    if not _safe_url(search_url):
                        result.update({"status": "unsafe_url", "reason": "unsafe_SportMonks_league_lookup_URL"})
                        _record_source_state(key, name, status="unsafe_url", error=result["reason"], attempted_at=now_utc)
                        source_results.append(result)
                        continue
                    try:
                        search_response = await client.get(search_url, headers=request_headers)
                        search_response.raise_for_status()
                        search_payload = search_response.json()
                    except (httpx.HTTPError, ValueError) as exc:
                        result.update({"status": "league_lookup_error", "reason": type(exc).__name__})
                        _record_source_state(key, name, status="league_lookup_error", error=result["reason"], attempted_at=now_utc)
                        source_results.append(result)
                        continue
                    league_rows = search_payload.get("data", []) if isinstance(search_payload, dict) else []
                    aliases = {_identity_team(value) for value in (source.get("league_aliases") or [source.get("league_name")]) if value}
                    country_target = _identity_team(source.get("country_name") or "")
                    exact_rows = []
                    for league_row in league_rows if isinstance(league_rows, list) else []:
                        if not isinstance(league_row, dict) or _identity_team(league_row.get("name")) not in aliases:
                            continue
                        country_obj = league_row.get("country")
                        if isinstance(country_obj, dict) and isinstance(country_obj.get("data"), dict):
                            country_obj = country_obj["data"]
                        country_name = country_obj.get("name") if isinstance(country_obj, dict) else None
                        if country_target and country_name and _identity_team(country_name) == country_target:
                            exact_rows.append(league_row)
                        elif not country_name:
                            exact_rows.append(league_row)
                    if len(exact_rows) != 1 or exact_rows[0].get("id") is None:
                        result.update({"status": "coverage_missing", "reason": "league_not_uniquely_resolved_in_SportMonks"})
                        _record_source_state(key, name, status="coverage_missing", error=result["reason"], attempted_at=now_utc)
                        source_results.append(result)
                        continue
                    league_id = int(exact_rows[0]["id"])
                    _SPORTMONKS_LEAGUE_ID_CACHE[key] = league_id
                past_week = (now_utc - timedelta(days=7)).date().isoformat()
                week_ahead = (now_utc + timedelta(days=7)).date().isoformat()
                include = "odds.market;odds.bookmaker;participants;league;venue;referees.referee;referees.referee.country;referees.type;venue.country;lineups.player;lineups.type;lineups.position;lineups.details;lineups.details.type;expectedLineups.player;sidelined.player;sidelined.type;sidelined.sideline;sidelined.participant;events.type;events.player;events.related_player;statistics.type;formations;formations.participant;state;scores"
                url = (f"https://api.sportmonks.com/v3/football/fixtures/between/{past_week}/{week_ahead}"
                       f"?include={include}&filters=fixtureLeagues:{league_id}&filters=markets:1,4,6,80&per_page=50")
                result["url"] = url
            if not _safe_url(url):
                result["reason"] = "source_url_not_public_https"
                source_results.append(result)
                continue
            try:
                response = await client.get(url, headers=request_headers, timeout=45 if request_headers else 25)
                # Hugging Face may chain a resolve URL through multiple CDN/Xet
                # redirects. Follow a small bounded chain, validating every host;
                # all other providers retain strict no-redirect behavior.
                if provider == "minmaxxxer":
                    redirect_hops = 0
                    while response.status_code in {301, 302, 303, 307, 308}:
                        if redirect_hops >= 4:
                            raise RuntimeError("minmaxxxer_redirect_limit_exceeded")
                        location = response.headers.get("location")
                        redirected_url = urljoin(str(response.url), location) if location else ""
                        redirected_host = (urlparse(redirected_url).hostname or "").lower()
                        trusted_hf_host = (
                            redirected_host == "huggingface.co"
                            or redirected_host.endswith(".huggingface.co")
                            or redirected_host.endswith(".xethub.hf.co")
                            or redirected_host.endswith(".hf.co")
                        )
                        if not trusted_hf_host or not _safe_url(redirected_url):
                            raise RuntimeError("minmaxxxer_redirect_host_not_allowlisted")
                        response = await client.get(redirected_url, headers=request_headers, timeout=45)
                        redirect_hops += 1
                response.raise_for_status()
                if len(response.content) > 15_000_000:
                    result["reason"] = "response_too_large"
                    source_results.append(result)
                    continue
                if provider == "understat":
                    league_data = response.json()
                    match_items = league_data.get("dates", []) if isinstance(league_data, dict) else []
                    league_teams = league_data.get("teams", {}) if isinstance(league_data, dict) else {}
                    cutoff_date = (now_utc - timedelta(days=45)).date()
                    selected_matches = []
                    for match_item in match_items if isinstance(match_items, list) else []:
                        if not isinstance(match_item, dict) or not (match_item.get("isResult") is True or str(match_item.get("isResult") or "").lower() in {"true", "1"}):
                            continue
                        match_date_value = str(match_item.get("datetime") or match_item.get("date") or "")[:10]
                        try:
                            if datetime.fromisoformat(match_date_value).date() >= cutoff_date:
                                selected_matches.append(match_item)
                        except ValueError:
                            continue
                    semaphore = asyncio.Semaphore(4)
                    async def fetch_understat_match(match_item):
                        match_id = match_item.get("id")
                        if match_id is None:
                            return []
                        match_url = f"https://understat.com/getMatchData/{quote(str(match_id))}"
                        if not _safe_url(match_url):
                            understat_errors.append("unsafe_match_url")
                            return []
                        async with semaphore:
                            try:
                                match_response = await client.get(match_url, headers=request_headers, timeout=45)
                                if match_response.status_code != 200:
                                    understat_errors.append(f"match_{match_id}_http_{match_response.status_code}")
                                    return []
                                if len(match_response.content) > MAX_RESPONSE_BYTES:
                                    understat_errors.append(f"match_{match_id}_response_too_large")
                                    return []
                                match_record = {"match_meta": match_item, "league_teams": league_teams, "match_data": match_response.json()}
                                match_payload = json.dumps([match_record]).encode("utf-8")
                                return parse_source_payload(match_payload, "application/json", "json",
                                                            source_config=source, league_key=key)
                            except Exception as exc:
                                understat_errors.append(f"match_{match_id}_{type(exc).__name__}")
                                return []
                    match_results = await asyncio.gather(*(fetch_understat_match(item) for item in selected_matches))
                    rows = [row for group in match_results for row in group]
                    result["understat_matches_considered"] = len(selected_matches)
                    result["understat_match_fetch_errors"] = len(understat_errors)
                else:
                    rows = parse_source_payload(response.content, response.headers.get("content-type", ""),
                                                fmt, source.get("field_map", {}),
                                                source_config=source, league_key=key)
                if source.get("summary_enrichment") is True and provider == "espn":
                    match_rows = {}
                    for row in rows:
                        if not row.get("event_id"):
                            continue
                        should_enrich_finished = row.get("match_status") == "finished"
                        should_check_confirmed_lineup = False
                        if row.get("match_status") == "scheduled" and row.get("kickoff_utc"):
                            try:
                                upcoming_kickoff = datetime.fromisoformat(str(row["kickoff_utc"]).replace("Z", "+00:00"))
                                should_check_confirmed_lineup = (
                                    upcoming_kickoff.tzinfo is not None
                                    and now_utc < upcoming_kickoff <= now_utc + timedelta(hours=2)
                                    and row.get("lineup_confirmed") is not True
                                )
                            except (TypeError, ValueError):
                                should_check_confirmed_lineup = False
                        if not (should_enrich_finished or should_check_confirmed_lineup):
                            continue
                        match_key_for_summary = canonical_match_key(key, row)
                        if match_key_for_summary:
                            match_rows[match_key_for_summary] = row
                    def summary_players_have_team_attribution(player_rows):
                        if not isinstance(player_rows, list):
                            return False
                        valid = set()
                        starters = {"home": set(), "away": set()}
                        for player in player_rows:
                            if not isinstance(player, dict):
                                continue
                            player_id = player.get("player_id") or player.get("id")
                            side = str(player.get("side") or "").strip().lower()
                            if side not in {"home", "away"} or not player_id:
                                continue
                            if not (player.get("team") and (player.get("name") or player.get("player_name"))):
                                continue
                            if player.get("minutes") is None or not isinstance(player.get("starter"), bool):
                                continue
                            valid.add((side, str(player_id)))
                            if player.get("starter") is True:
                                starters[side].add(str(player_id))
                        return (
                            len(valid) >= 18
                            and len(starters["home"]) >= 8
                            and len(starters["away"]) >= 8
                        )

                    def summary_record_has_exact_kickoff(payload):
                        if not isinstance(payload, dict) or payload.get("identity_only_date") is True:
                            return False
                        raw_kickoff = payload.get("kickoff_utc")
                        try:
                            parsed_kickoff = datetime.fromisoformat(str(raw_kickoff).replace("Z", "+00:00"))
                        except (TypeError, ValueError):
                            return False
                        return parsed_kickoff.tzinfo is not None and parsed_kickoff.utcoffset() is not None

                    already_complete = set()
                    if match_rows:
                        with SessionLocal() as summary_lookup_db:
                            existing_summary_rows = summary_lookup_db.execute(select(
                                CrawlerRecord.canonical_match_key, CrawlerRecord.payload,
                            ).where(
                                CrawlerRecord.league_key == key,
                                CrawlerRecord.canonical_match_key.in_(list(match_rows.keys())),
                            ).execution_options(stream_results=True, yield_per=128))
                            for existing_key, existing_payload in existing_summary_rows:
                                existing_player_rows = (
                                    existing_payload.get("postmatch_player_stats")
                                    if isinstance(existing_payload, dict) else None
                                )
                                if (
                                    summary_players_have_team_attribution(existing_player_rows)
                                    and summary_record_has_exact_kickoff(existing_payload)
                                ):
                                    already_complete.add(existing_key)
                            existing_summary_rows.close()
                    summary_todo_all = [
                        (match_key, row) for match_key, row in match_rows.items()
                        if match_key not in already_complete
                        and not (
                            summary_players_have_team_attribution(row.get("postmatch_player_stats"))
                            and summary_record_has_exact_kickoff(row)
                        )
                    ]
                    # A full league season can contain hundreds of ESPN summaries.
                    # Loading every roster and box score in one pass exceeded the
                    # 512 MiB service limit and caused repeated OOM restarts. Persist
                    # a small deterministic page, then continue the remaining fixtures
                    # on the next missing-evidence scan.
                    summary_batch_limit = 24
                    summary_todo = summary_todo_all[:summary_batch_limit]
                    summary_deferred = max(0, len(summary_todo_all) - len(summary_todo))
                    summary_errors = []
                    summary_player_rows = 0
                    summary_semaphore = asyncio.Semaphore(2)

                    async def fetch_espn_summary(match_key, row):
                        nonlocal summary_player_rows
                        template = str(source.get("summary_url_template") or "")
                        summary_url = template.replace("{event_id}", quote(str(row.get("event_id"))))
                        if not _safe_url(summary_url):
                            summary_errors.append("unsafe_summary_url")
                            return
                        async with summary_semaphore:
                            try:
                                summary_response = await client.get(
                                    summary_url, headers={"Accept": "application/json"}, timeout=35,
                                )
                                summary_response.raise_for_status()
                                if len(summary_response.content) > 15_000_000:
                                    summary_errors.append("summary_response_too_large")
                                    return
                                summary_payload = summary_response.json()
                                if not isinstance(summary_payload, dict):
                                    summary_errors.append("summary_payload_not_object")
                                    return
                                # Upgrade date-only archive identities only from an exact,
                                # timezone-aware kickoff timestamp published in the ESPN summary.
                                summary_header = summary_payload.get("header") or {}
                                summary_competitions = summary_header.get("competitions") or []
                                kickoff_candidates = []
                                for summary_competition in summary_competitions if isinstance(summary_competitions, list) else []:
                                    if isinstance(summary_competition, dict):
                                        kickoff_candidates.extend([
                                            summary_competition.get("date"),
                                            summary_competition.get("startDate"),
                                        ])
                                game_info = summary_payload.get("gameInfo") or {}
                                if isinstance(game_info, dict):
                                    kickoff_candidates.extend([game_info.get("date"), game_info.get("startDate")])
                                for kickoff_candidate in kickoff_candidates:
                                    if not isinstance(kickoff_candidate, str) or "T" not in kickoff_candidate:
                                        continue
                                    try:
                                        exact_kickoff = datetime.fromisoformat(kickoff_candidate.replace("Z", "+00:00"))
                                    except ValueError:
                                        continue
                                    if exact_kickoff.tzinfo is None or exact_kickoff.utcoffset() is None:
                                        continue
                                    row["kickoff_utc"] = exact_kickoff.astimezone(timezone.utc).isoformat()
                                    row["kickoff_precision"] = "provider_exact"
                                    row["kickoff_source"] = "ESPN summary header"
                                    row.pop("identity_only_date", None)
                                    row.pop("source_timezone_status", None)
                                    break
                                boxscore = summary_payload.get("boxscore") or {}
                                if not result.get("summary_structure_logged"):
                                    result["summary_structure_logged"] = True
                                    players_shape = boxscore.get("players") if isinstance(boxscore, dict) else None
                                    first_player_group = (
                                        players_shape[0] if isinstance(players_shape, list) and players_shape
                                        else next(iter(players_shape.values()), None)
                                        if isinstance(players_shape, dict) and players_shape else None
                                    )
                                    first_statistics = (
                                        first_player_group.get("statistics")
                                        if isinstance(first_player_group, dict) else None
                                    )
                                    first_stat_group = (
                                        first_statistics[0] if isinstance(first_statistics, list) and first_statistics
                                        else next(iter(first_statistics.values()), None)
                                        if isinstance(first_statistics, dict) and first_statistics else None
                                    )
                                    first_athletes = (
                                        first_stat_group.get("athletes")
                                        if isinstance(first_stat_group, dict) else None
                                    )
                                    logger.info(
                                        "crawler ESPN summary schema league=%s top_keys=%s boxscore_type=%s boxscore_keys=%s players_type=%s players_keys=%s first_group_keys=%s statistics_type=%s first_stat_keys=%s athletes_type=%s plays_type=%s plays_keys=%s",
                                        key,
                                        sorted(summary_payload.keys())[:40],
                                        type(boxscore).__name__,
                                        sorted(boxscore.keys())[:40] if isinstance(boxscore, dict) else [],
                                        type(players_shape).__name__,
                                        sorted(players_shape.keys())[:30] if isinstance(players_shape, dict) else [],
                                        sorted(first_player_group.keys())[:30] if isinstance(first_player_group, dict) else [],
                                        type(first_statistics).__name__,
                                        sorted(first_stat_group.keys())[:30] if isinstance(first_stat_group, dict) else [],
                                        type(first_athletes).__name__,
                                        type(summary_payload.get("plays")).__name__,
                                        sorted(summary_payload.get("plays").keys())[:30]
                                        if isinstance(summary_payload.get("plays"), dict) else [],
                                    )
                                player_groups = boxscore.get("players") or []
                                player_group_rows = (
                                    list(player_groups.items()) if isinstance(player_groups, dict)
                                    else [("", item) for item in player_groups] if isinstance(player_groups, list) else []
                                )
                                team_forms_for_players = boxscore.get("form") or []
                                players_by_key = {}
                                for group_index, (group_key, player_group) in enumerate(player_group_rows):
                                    if not isinstance(player_group, dict):
                                        continue
                                    team = player_group.get("team") or {}
                                    form_group = (
                                        team_forms_for_players[group_index]
                                        if isinstance(team_forms_for_players, list) and group_index < len(team_forms_for_players)
                                        else {}
                                    )
                                    form_team = form_group.get("team") if isinstance(form_group, dict) else {}
                                    form_team = form_team if isinstance(form_team, dict) else {}
                                    team_id_value = team.get("id") or player_group.get("teamId") or form_team.get("id")
                                    team_id = str(team_id_value) if team_id_value is not None else None
                                    team_name = (
                                        team.get("displayName") or team.get("name")
                                        or form_team.get("displayName") or form_team.get("name")
                                    )
                                    group_key_text = str(group_key or "").strip()
                                    explicit_side = str(
                                        player_group.get("homeAway") or player_group.get("side")
                                        or player_group.get("location") or group_key_text or ""
                                    ).strip().lower()
                                    if explicit_side not in {"home", "away"}:
                                        if group_key_text.casefold() in {"home", "h", "1"}:
                                            explicit_side = "home"
                                        elif group_key_text.casefold() in {"away", "a", "2"}:
                                            explicit_side = "away"
                                        elif group_key_text and group_key_text == str(row.get("home_team_id") or ""):
                                            explicit_side = "home"
                                        elif group_key_text and group_key_text == str(row.get("away_team_id") or ""):
                                            explicit_side = "away"
                                        else:
                                            explicit_side = None
                                    if not team_id and explicit_side == "home":
                                        team_id = str(row.get("home_team_id") or "") or None
                                    elif not team_id and explicit_side == "away":
                                        team_id = str(row.get("away_team_id") or "") or None
                                    if not team_name and explicit_side == "home":
                                        team_name = row.get("home_team")
                                    elif not team_name and explicit_side == "away":
                                        team_name = row.get("away_team")
                                    for stat_group in player_group.get("statistics") or []:
                                        if not isinstance(stat_group, dict):
                                            continue
                                        stat_keys = (
                                            stat_group.get("keys") or stat_group.get("labels")
                                            or stat_group.get("names") or []
                                        )
                                        for athlete_row in stat_group.get("athletes") or []:
                                            if not isinstance(athlete_row, dict):
                                                continue
                                            athlete = athlete_row.get("athlete") or {}
                                            player_id = str(athlete.get("id")) if athlete.get("id") is not None else None
                                            player_name = athlete.get("fullName") or athlete.get("displayName")
                                            player_key = player_id or f"{team_id or team_name}:{player_name or len(players_by_key)}"
                                            player = players_by_key.setdefault(player_key, {
                                                "player_id": player_id,
                                                "player_name": player_name,
                                                "team_id": team_id,
                                                "team": team_name,
                                                "jersey": athlete.get("jersey"),
                                                "position": (
                                                    (athlete.get("position") or {}).get("abbreviation")
                                                    if isinstance(athlete.get("position"), dict)
                                                    else athlete.get("position")
                                                ),
                                                "stats": {},
                                                "stat_categories": [],
                                                "starter": athlete_row.get("starter") is True,
                                                "appearances": athlete_row.get("appearances"),
                                                "sub_ins": athlete_row.get("subIns", athlete_row.get("sub_ins")),
                                                "subbed_in": athlete_row.get("subbedIn", athlete_row.get("subbed_in")),
                                                "subbed_out": athlete_row.get("subbedOut", athlete_row.get("subbed_out")),
                                            })
                                            values = athlete_row.get("stats") or []
                                            # Preserve the provider's raw stat labels, but also expose
                                            # canonical numeric fields consumed by player-form derivation.
                                            stat_aliases = {
                                                "min": "minutes", "minutes": "minutes", "mins": "minutes",
                                                "g": "goals", "goals": "goals", "a": "assists", "assists": "assists",
                                                "sh": "shots", "shots": "shots", "sog": "shots_on_target",
                                                "shots on target": "shots_on_target", "kp": "key_passes",
                                                "key passes": "key_passes", "tck": "tackles", "tackles": "tackles",
                                                "int": "interceptions", "interceptions": "interceptions",
                                                "clr": "clearances", "clearances": "clearances",
                                                "blk": "blocks", "blocks": "blocks", "sv": "saves", "saves": "saves",
                                                "yc": "yellow", "yellow cards": "yellow", "rc": "red",
                                                "red cards": "red", "xg": "xg", "xa": "xa",
                                                "rating": "rating", "fouls committed": "fouls_committed",
                                            }
                                            for stat_index, stat_value in enumerate(values):
                                                stat_name = (
                                                    stat_keys[stat_index] if stat_index < len(stat_keys)
                                                    else f"stat_{stat_index}"
                                                )
                                                player["stats"][str(stat_name)] = stat_value
                                                canonical_stat = stat_aliases.get(str(stat_name).strip().casefold())
                                                if canonical_stat:
                                                    try:
                                                        numeric_value = float(str(stat_value).replace("%", "").strip())
                                                        player[canonical_stat] = (
                                                            int(numeric_value) if numeric_value.is_integer()
                                                            else numeric_value
                                                        )
                                                    except (TypeError, ValueError):
                                                        pass
                                            player["name"] = player.get("player_name")
                                            player["team"] = player.get("team") or team_name
                                            player["team_id"] = player.get("team_id") or team_id
                                            if explicit_side:
                                                player["side"] = explicit_side
                                            stat_category = stat_group.get("name")
                                            if stat_category and stat_category not in player["stat_categories"]:
                                                player["stat_categories"].append(stat_category)
                                player_stats = list(players_by_key.values())
                                # ESPN soccer summaries commonly expose the player roster
                                # under top-level rosters[], not boxscore.players[]. The
                                # previous parser only read the latter, yielding zero player
                                # rows even when the API returned both team sheets.
                                roster_lineups = {"home": [], "away": []}
                                if not player_stats:
                                    roster_groups = summary_payload.get("rosters") or []
                                    team_forms = boxscore.get("form") or []
                                    for roster_index, roster_group in enumerate(roster_groups if isinstance(roster_groups, list) else []):
                                        if not isinstance(roster_group, dict):
                                            continue
                                        form_group = team_forms[roster_index] if isinstance(team_forms, list) and roster_index < len(team_forms) else {}
                                        form_team = form_group.get("team") if isinstance(form_group, dict) else {}
                                        form_team = form_team if isinstance(form_team, dict) else {}
                                        team_id = str(form_team.get("id") or roster_group.get("teamId") or "")
                                        team_name = form_team.get("displayName") or form_team.get("name") or roster_group.get("teamName")
                                        side = (
                                            "home" if team_id and team_id == str(row.get("home_team_id") or "")
                                            else "away" if team_id and team_id == str(row.get("away_team_id") or "")
                                            else ("home" if roster_index == 0 else "away" if roster_index == 1 else None)
                                        )
                                        roster_players = roster_group.get("roster") or []
                                        for roster_player in roster_players if isinstance(roster_players, list) else []:
                                            if not isinstance(roster_player, dict):
                                                continue
                                            athlete = roster_player.get("athlete") or {}
                                            athlete = athlete if isinstance(athlete, dict) else {}
                                            player_id = str(athlete.get("id")) if athlete.get("id") is not None else None
                                            player_name = athlete.get("displayName") or athlete.get("fullName") or athlete.get("shortName")
                                            if not player_name:
                                                continue
                                            position_obj = roster_player.get("position") or athlete.get("position") or {}
                                            position = position_obj.get("name") or position_obj.get("abbreviation") if isinstance(position_obj, dict) else position_obj
                                            subbed_in = roster_player.get("subbedIn")
                                            subbed_out = roster_player.get("subbedOut")
                                            starter = roster_player.get("starter") is True
                                            subbed_in_flag = (
                                                subbed_in is True
                                                or (isinstance(subbed_in, dict) and subbed_in.get("didSub") is True)
                                            )
                                            player_minutes = roster_player.get("minutes")
                                            try:
                                                appeared_minutes = float(player_minutes or 0)
                                            except (TypeError, ValueError):
                                                appeared_minutes = 0
                                            has_appearance = bool(starter or subbed_in_flag or appeared_minutes > 0)
                                            player = {
                                                "player_id": player_id, "player_name": player_name, "name": player_name,
                                                "team_id": team_id, "team": team_name, "side": side,
                                                "jersey": athlete.get("jersey") or roster_player.get("jersey"),
                                                "position": position, "starter": starter,
                                                "appearances": has_appearance,
                                                "subbed_in": subbed_in, "subbed_out": subbed_out,
                                                "minutes": appeared_minutes if player_minutes not in (None, "") else None,
                                                "stats": {},
                                            }
                                            roster_stat_aliases = {
                                                "min": "minutes", "minutes": "minutes", "minutes played": "minutes",
                                                "total minutes": "minutes", "g": "goals", "goals": "goals",
                                                "total goals": "goals", "a": "assists", "assists": "assists",
                                                "goal assists": "assists", "sh": "shots", "shots": "shots",
                                                "total shots": "shots", "sog": "shots_on_target",
                                                "shots on target": "shots_on_target", "key passes": "key_passes",
                                                "kp": "key_passes", "tackles": "tackles", "interceptions": "interceptions",
                                                "clearances": "clearances", "blocks": "blocks", "saves": "saves",
                                                "yellow cards": "yellow", "yc": "yellow", "red cards": "red", "rc": "red",
                                                "own goals": "own_goals", "fouls committed": "fouls_committed",
                                                "fouls suffered": "fouls_suffered", "goals conceded": "goals_conceded",
                                                "shots faced": "shots_faced", "xg": "xg", "expected goals": "xg",
                                                "xa": "xa", "expected assists": "xa", "rating": "rating",
                                            }
                                            for stat_item in roster_player.get("stats") or []:
                                                if not isinstance(stat_item, dict):
                                                    continue
                                                stat_name = str(stat_item.get("name") or stat_item.get("label") or "").strip()
                                                canonical_stat = roster_stat_aliases.get(stat_name.casefold())
                                                raw_value = stat_item.get("value", stat_item.get("displayValue"))
                                                if canonical_stat and raw_value not in (None, ""):
                                                    try:
                                                        number = float(str(raw_value).replace("%", "").strip())
                                                        player[canonical_stat] = int(number) if number.is_integer() else number
                                                        player["stats"][stat_name] = raw_value
                                                    except (TypeError, ValueError):
                                                        pass
                                            for field_name in ("minutes", "goals", "assists", "shots", "shots_on_target",
                                                               "key_passes", "tackles", "interceptions", "clearances",
                                                               "blocks", "saves", "yellow", "red", "xg", "xa", "rating"):
                                                raw_value = roster_player.get(field_name)
                                                if raw_value not in (None, "") and player.get(field_name) is None:
                                                    try:
                                                        number = float(raw_value)
                                                        player[field_name] = int(number) if number.is_integer() else number
                                                    except (TypeError, ValueError):
                                                        pass
                                            def _event_minute(event_value):
                                                if not isinstance(event_value, dict):
                                                    return None
                                                clock_value = event_value.get("clock") or {}
                                                display = clock_value.get("displayValue") or event_value.get("displayValue") or ""
                                                import re as _re
                                                parts = _re.findall(r"\d+", str(display))
                                                return int(parts[0]) if parts else None
                                            if player.get("minutes") is None:
                                                start_minute = 0 if starter else _event_minute(subbed_in)
                                                end_minute = _event_minute(subbed_out)
                                                if start_minute is not None:
                                                    if end_minute is None and (starter or subbed_in_flag):
                                                        end_minute = 90
                                                    if end_minute is not None:
                                                        player["minutes"] = max(0, min(130, end_minute - start_minute))
                                            player_stats.append(player)
                                            if side and starter:
                                                roster_lineups[side].append({
                                                    "player_id": player_id, "player_name": player_name,
                                                    "position": position, "jersey": player["jersey"],
                                                })
                                # ESPN summary exposes team box-score statistics separately
                                # from scoreboard competitors on some soccer events. Normalize
                                # the bilateral core metrics before merging the summary into the
                                # canonical match record.
                                summary_team_stats = {}
                                summary_team_aliases = {
                                    "shots": "shots", "total shots": "shots",
                                    "shots on target": "shots_on_target", "shots on goal": "shots_on_target",
                                    "corners": "corners", "won corners": "corners",
                                    "possession": "possession", "possession pct": "possession",
                                    "ball possession": "possession", "fouls": "fouls",
                                    "fouls committed": "fouls",
                                }
                                summary_teams = boxscore.get("teams") or []
                                team_forms_for_stats = boxscore.get("form") or []
                                for team_index, team_group in enumerate(summary_teams if isinstance(summary_teams, list) else []):
                                    if not isinstance(team_group, dict):
                                        continue
                                    team_obj = team_group.get("team") or {}
                                    form_group = team_forms_for_stats[team_index] if isinstance(team_forms_for_stats, list) and team_index < len(team_forms_for_stats) else {}
                                    form_team = form_group.get("team") if isinstance(form_group, dict) else {}
                                    form_team = form_team if isinstance(form_team, dict) else {}
                                    team_id = str(team_obj.get("id") or team_group.get("teamId") or form_team.get("id") or "")
                                    team_name = team_obj.get("displayName") or form_team.get("displayName") or form_team.get("name")
                                    side = (
                                        "home" if team_id and team_id == str(row.get("home_team_id") or "")
                                        else "away" if team_id and team_id == str(row.get("away_team_id") or "")
                                        else "home" if team_name and _identity_team(team_name, key) == _identity_team(row.get("home_team"), key)
                                        else "away" if team_name and _identity_team(team_name, key) == _identity_team(row.get("away_team"), key)
                                        else None
                                    )
                                    if not side:
                                        continue
                                    for stat in team_group.get("statistics") or []:
                                        if not isinstance(stat, dict):
                                            continue
                                        stat_name = str(stat.get("name") or stat.get("label") or stat.get("abbreviation") or "").strip().casefold()
                                        target_stat = summary_team_aliases.get(stat_name)
                                        raw_value = stat.get("value", stat.get("displayValue"))
                                        if not target_stat or raw_value in (None, ""):
                                            continue
                                        try:
                                            summary_team_stats.setdefault(target_stat, {})[side] = float(str(raw_value).replace("%", "").strip())
                                        except (TypeError, ValueError):
                                            continue
                                for metric, sides in summary_team_stats.items():
                                    if set(sides) == {"home", "away"}:
                                        row.setdefault("postmatch_team_stats", {}).setdefault(metric, {}).update(sides)
                                official_lineups = {"home": [], "away": []}
                                substitutes = []
                                home_team_id = str(row.get("home_team_id") or "")
                                away_team_id = str(row.get("away_team_id") or "")
                                for player in player_stats:
                                    player_team_id = str(player.get("team_id") or "")
                                    player_team_name = str(player.get("team") or "").strip()
                                    player_side = (
                                        "home" if player_team_id and player_team_id == home_team_id
                                        else "away" if player_team_id and player_team_id == away_team_id
                                        else "home" if player_team_name and _identity_team(player_team_name, key) == _identity_team(row.get("home_team"), key)
                                        else "away" if player_team_name and _identity_team(player_team_name, key) == _identity_team(row.get("away_team"), key)
                                        else None
                                    )
                                    player["side"] = player_side
                                    if player_side == "home":
                                        player["team"] = row.get("home_team")
                                        if not player.get("team_id") and home_team_id:
                                            player["team_id"] = home_team_id
                                    elif player_side == "away":
                                        player["team"] = row.get("away_team")
                                        if not player.get("team_id") and away_team_id:
                                            player["team_id"] = away_team_id
                                    lineup_entry = {
                                        "player_id": player.get("player_id"),
                                        "player_name": player.get("player_name"),
                                        "position": player.get("position"),
                                        "jersey": player.get("jersey"),
                                    }
                                    if player.get("starter") is True and player_side:
                                        official_lineups[player_side].append(lineup_entry)
                                    elif player.get("subbed_in") or player.get("appearances"):
                                        substitutes.append({**lineup_entry, "side": player_side})
                                if player_stats:
                                    if row.get("match_status") == "finished":
                                        row["postmatch_player_stats"] = player_stats
                                    else:
                                        # Keep pre-kickoff team sheets separate from
                                        # post-match appearance statistics so the later
                                        # finished-match summary is still fetched.
                                        row["pre_match_roster"] = player_stats
                                    summary_player_rows += len(player_stats)
                                    row["_espn_summary_event_id"] = str(row.get("event_id"))
                                if any(roster_lineups.values()):
                                    official_lineups = roster_lineups
                                if any(official_lineups.values()):
                                    row["postmatch_official_lineup"] = official_lineups
                                # Only a roster observed while the fixture is still scheduled
                                # and before its verified kickoff can become pre-match lineup
                                # evidence. A finished-match roster remains post-match only.
                                if row.get("match_status") == "scheduled" and row.get("kickoff_utc"):
                                    try:
                                        verified_kickoff = datetime.fromisoformat(str(row["kickoff_utc"]).replace("Z", "+00:00"))
                                        if (verified_kickoff.tzinfo is not None and verified_kickoff > now_utc
                                                and len(official_lineups.get("home") or []) >= 11
                                                and len(official_lineups.get("away") or []) >= 11):
                                            row["lineup_confirmed"] = True
                                            # This is the collector's observation time,
                                            # not a fabricated provider publication time.
                                            row["lineup_observed_at"] = now_utc.isoformat()
                                            row["lineup_source_status"] = "third_party_complete_team_sheets_observed_before_kickoff"
                                            row["lineup_observation_status"] = "provider_publication_timestamp_not_exposed"
                                            row["starting_xi"] = official_lineups
                                            row["substitutes"] = substitutes or None
                                    except (TypeError, ValueError):
                                        pass
                                if substitutes:
                                    row["postmatch_substitutes"] = substitutes
                                summary_plays = (
                                    summary_payload.get("plays") or summary_payload.get("keyEvents")
                                    or summary_payload.get("key_events") or []
                                )
                                summary_timeline = []
                                summary_goals = []
                                summary_shots = []
                                for play in summary_plays if isinstance(summary_plays, list) else []:
                                    if not isinstance(play, dict):
                                        continue
                                    play_type = play.get("type") if isinstance(play.get("type"), dict) else {}
                                    type_text = play_type.get("text") or play_type.get("name") or play.get("typeText")
                                    type_slug = play_type.get("slug") or play_type.get("abbreviation")
                                    clock = play.get("clock") if isinstance(play.get("clock"), dict) else {}
                                    team_obj = play.get("team") if isinstance(play.get("team"), dict) else {}
                                    play_team_id = str(team_obj.get("id") or play.get("teamId") or "")
                                    play_side = (
                                        "home" if play_team_id and play_team_id == home_team_id
                                        else "away" if play_team_id and play_team_id == away_team_id
                                        else None
                                    )
                                    involved = play.get("athletesInvolved") or []
                                    involved_players = [{
                                        "player_id": str(person.get("id")) if person.get("id") is not None else None,
                                        "name": person.get("fullName") or person.get("displayName"),
                                    } for person in involved if isinstance(person, dict)]
                                    scoring_play = play.get("scoringPlay") is True
                                    event = {
                                        "minute": clock.get("displayValue") or clock.get("value") or play.get("clock"),
                                        "type": type_text,
                                        "type_slug": type_slug,
                                        "team": play_side,
                                        "players": involved_players,
                                        "scoring_play": scoring_play,
                                        "yellow_card": "yellow" in str(type_slug or type_text or "").lower(),
                                        "red_card": "red" in str(type_slug or type_text or "").lower(),
                                        "penalty": "penalty" in str(type_slug or type_text or "").lower(),
                                        "own_goal": "own-goal" in str(type_slug or type_text or "").lower(),
                                    }
                                    summary_timeline.append(event)
                                    if scoring_play:
                                        summary_goals.append(event)
                                    coordinate = (
                                        play.get("coordinate") if isinstance(play.get("coordinate"), dict)
                                        else play.get("fieldPosition") if isinstance(play.get("fieldPosition"), dict)
                                        else {}
                                    )
                                    x_raw = play.get("fieldPositionX", coordinate.get("x"))
                                    y_raw = play.get("fieldPositionY", coordinate.get("y"))
                                    try:
                                        shot_x = float(x_raw) if x_raw not in (None, "") else None
                                        shot_y = float(y_raw) if y_raw not in (None, "") else None
                                    except (TypeError, ValueError):
                                        shot_x = shot_y = None
                                    is_shot = (
                                        "shot" in str(type_slug or type_text or "").lower()
                                        or scoring_play
                                    )
                                    if is_shot and shot_x is not None and shot_y is not None:
                                        goal_x_raw = play.get("goalPositionX")
                                        goal_y_raw = play.get("goalPositionY")
                                        try:
                                            goal_location = (
                                                {"x": float(goal_x_raw), "y": float(goal_y_raw)}
                                                if goal_x_raw not in (None, "") and goal_y_raw not in (None, "")
                                                else None
                                            )
                                        except (TypeError, ValueError):
                                            goal_location = None
                                        summary_shots.append({
                                            "x": shot_x, "y": shot_y,
                                            "shot_location": {"x": shot_x, "y": shot_y},
                                            "goal_location": goal_location,
                                            "shot_foot_or_head": (
                                                "header" if "header" in str(type_text or "").lower() else None
                                            ),
                                            "shot_scored": scoring_play,
                                            "shot_blocked": "blocked" in str(type_slug or type_text or "").lower(),
                                            "shot_zone": type_slug or type_text,
                                            "shot_xg": None,
                                            "shot_assist_player": (
                                                involved_players[1]["name"] if len(involved_players) > 1 else None
                                            ),
                                            "player": involved_players[0]["name"] if involved_players else None,
                                            "side": play_side,
                                            "minute": event["minute"],
                                        })
                                if summary_timeline:
                                    row["event_timeline"] = summary_timeline
                                if summary_goals:
                                    row["goal_events"] = summary_goals
                                if summary_shots:
                                    row["shot_map"] = summary_shots
                                summary_box_teams = boxscore.get("teams") or []
                                metric_names = {
                                    "totalShots": "shots", "shotsOnTarget": "shots_on_target",
                                    "wonCorners": "corners", "possessionPct": "possession",
                                    "foulsCommitted": "fouls", "yellowCards": "yellow_cards",
                                    "redCards": "red_cards", "offsides": "offsides",
                                    "saves": "saves", "shotPct": "shot_pct",
                                    "penaltyKickGoals": "penalty_kick_goals",
                                    "penaltyKickShots": "penalty_kick_shots",
                                    "accuratePasses": "accurate_passes", "totalPasses": "total_passes",
                                    "passPct": "pass_pct", "accurateCrosses": "accurate_crosses",
                                    "totalCrosses": "total_crosses", "crossPct": "cross_pct",
                                    "totalLongBalls": "total_long_balls",
                                    "accurateLongBalls": "accurate_long_balls",
                                    "longballPct": "longball_pct", "blockedShots": "blocked_shots",
                                    "effectiveTackles": "effective_tackles", "totalTackles": "total_tackles",
                                    "tacklePct": "tackle_pct", "interceptions": "interceptions",
                                    "effectiveClearance": "effective_clearance",
                                    "totalClearance": "total_clearance",
                                }
                                side_values = {"home": {}, "away": {}}
                                for team_row in summary_box_teams if isinstance(summary_box_teams, list) else []:
                                    if not isinstance(team_row, dict):
                                        continue
                                    side = team_row.get("homeAway")
                                    if side not in ("home", "away"):
                                        continue
                                    for stat in team_row.get("statistics") or []:
                                        if not isinstance(stat, dict):
                                            continue
                                        metric = metric_names.get(str(stat.get("name") or ""))
                                        raw_value = stat.get("value", stat.get("displayValue"))
                                        if metric and raw_value not in (None, ""):
                                            try:
                                                side_values[side][metric] = float(raw_value)
                                            except (TypeError, ValueError):
                                                continue
                                team_stats = row.get("postmatch_team_stats")
                                team_stats = team_stats if isinstance(team_stats, dict) else {}
                                for metric in metric_names.values():
                                    if metric in side_values["home"] and metric in side_values["away"]:
                                        current = team_stats.get(metric)
                                        if not isinstance(current, dict) or not (
                                            current.get("home") is not None and current.get("away") is not None
                                        ):
                                            team_stats[metric] = {
                                                "home": side_values["home"][metric],
                                                "away": side_values["away"][metric],
                                            }
                                if team_stats:
                                    row["postmatch_team_stats"] = team_stats
                                header_competitions = (summary_payload.get("header") or {}).get("competitions") or []
                                if header_competitions:
                                    summary_competitors = header_competitions[0].get("competitors") or []
                                    half_scores = {}
                                    for competitor in summary_competitors:
                                        if not isinstance(competitor, dict):
                                            continue
                                        side = competitor.get("homeAway")
                                        linescores = competitor.get("linescores") or []
                                        if side in ("home", "away") and linescores:
                                            half_value = linescores[0].get("value", linescores[0].get("displayValue"))
                                            try:
                                                half_scores[side] = int(float(half_value))
                                            except (TypeError, ValueError):
                                                continue
                                    if len(half_scores) == 2:
                                        label = row.get("result_label")
                                        label = label if isinstance(label, dict) else {}
                                        label["half_home_score"] = half_scores["home"]
                                        label["half_away_score"] = half_scores["away"]
                                        row["result_label"] = label
                            except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
                                summary_errors.append(f"{row.get('event_id')}:{type(exc).__name__}")

                    # Complete one fixture's summary before requesting the next one.
                    # Bulk gather caused provider throttling and left many rows with
                    # partially populated player/team detail payloads.
                    summary_completed = 0
                    for match_key, row in summary_todo:
                        await fetch_espn_summary(match_key, row)
                        summary_completed += 1
                    result["summary_fetch_attempted"] = summary_completed
                    result["summary_player_rows"] = summary_player_rows
                    result["summary_fetch_errors"] = len(summary_errors)
                    result["summary_fetch_deferred"] = summary_deferred
                    logger.info(
                        "crawler ESPN summary enrichment league=%s attempted=%s deferred=%s player_rows=%s errors=%s already_complete=%s batch_limit=%s",
                        key, len(summary_todo), summary_deferred, summary_player_rows,
                        len(summary_errors), len(already_complete), summary_batch_limit,
                    )
                result["rows_seen"] = len(rows)
                logger.info(
                    "crawler source parsed league=%s source=%s rows=%s",
                    key, name, len(rows),
                )
                total_seen += len(rows)
                inserted = 0
                odds_stored = 0
                identity_rejected = 0
                with SessionLocal() as db:
                    # Keep the identity index scalar-only; full JSON payloads are
                    # loaded lazily only for fixtures that this source actually enriches.
                    external_ids = {
                        str(row.get("openmatchday_match_id")) for row in rows
                        if row.get("openmatchday_match_id")
                        and not (row.get("home_team") and row.get("away_team"))
                    }
                    existing_by_key: dict[str, int | CrawlerRecord] = {}
                    openmatchday_reference_map: dict[str, int] = {}
                    candidate_match_keys = {
                        candidate for row in rows
                        if (candidate := canonical_match_key(key, row))
                    }
                    if candidate_match_keys:
                        identity_rows = db.execute(select(
                            CrawlerRecord.id,
                            CrawlerRecord.canonical_match_key,
                        ).where(
                            CrawlerRecord.league_key == key,
                            CrawlerRecord.canonical_match_key.in_(candidate_match_keys),
                        ).execution_options(stream_results=True, yield_per=128))
                        for record_id, canonical_key in identity_rows:
                            if canonical_key:
                                existing_by_key.setdefault(canonical_key, record_id)
                        identity_rows.close()
                    if external_ids:
                        reference_rows = db.execute(select(
                            CrawlerRecord.id,
                            CrawlerRecord.payload["openmatchday_match_id"].as_string(),
                        ).where(
                            CrawlerRecord.league_key == key,
                            CrawlerRecord.payload["openmatchday_match_id"].as_string().in_(external_ids),
                        ).execution_options(stream_results=True, yield_per=64))
                        for record_id, external_id in reference_rows:
                            if external_id:
                                openmatchday_reference_map.setdefault(external_id, record_id)
                        reference_rows.close()

                    def load_existing(reference_id):
                        if isinstance(reference_id, CrawlerRecord):
                            return reference_id
                        return db.get(CrawlerRecord, reference_id) if reference_id is not None else None

                    # Index existing odds by scalar primary keys only. The previous
                    # implementation materialized 22k+ ORM snapshots per league/source,
                    # which exhausted the 512 MiB instance during each odds refresh.
                    odds_snapshot_cache: dict[tuple, int | OddsMarketSnapshot] = {}
                    if any(row.get("_odds_quotes") for row in rows):
                        existing_odds = db.execute(select(
                            OddsMarketSnapshot.id,
                            OddsMarketSnapshot.canonical_match_key,
                            OddsMarketSnapshot.source_name,
                            OddsMarketSnapshot.bookmaker,
                            OddsMarketSnapshot.market_type,
                            OddsMarketSnapshot.handicap_line,
                            OddsMarketSnapshot.snapshot_stage,
                        ).where(
                            OddsMarketSnapshot.league_key == key,
                            OddsMarketSnapshot.source_name == name,
                        ).execution_options(stream_results=True, yield_per=256))
                        for snapshot_id, canonical_key, snapshot_source, bookmaker, market_type, line, stage in existing_odds:
                            cache_key = (
                                canonical_key, snapshot_source, bookmaker, str(market_type),
                                line or "", stage,
                            )
                            odds_snapshot_cache.setdefault(cache_key, snapshot_id)
                        existing_odds.close()

                    # Bound ORM identity-map growth on the 512 MiB Render instance.
                    # Commit and detach every small row batch; keep only scalar IDs in indexes.
                    def commit_source_batch(row_index: int) -> None:
                        if row_index % 16 == 0:
                            db.commit()
                            db.expunge_all()
                            gc.collect()

                    # Resolve bookmaker-only rows from the scalar identity index.
                    for row_index, row in enumerate(rows, start=1):
                        # Resolve bookmaker-only rows against the earlier odds-fixture index.
                        external_match_id = row.get("openmatchday_match_id")
                        reference = None
                        if external_match_id and not (row.get("home_team") and row.get("away_team")):
                            reference = load_existing(openmatchday_reference_map.get(str(external_match_id)))
                            if reference is not None:
                                ref_payload = reference.payload or {}
                                for field_name in ("home_team", "away_team", "match_date", "kickoff_utc", "match_status"):
                                    if ref_payload.get(field_name) not in (None, ""):
                                        row[field_name] = ref_payload[field_name]
                                row["competition"] = ref_payload.get("competition") or LEAGUES[key]["name"]
                                row["competition_category"] = "adult_men_first_team"
                                row["is_adult_competition"] = True
                                row["odds_update_utc"] = ref_payload.get("odds_update_utc")
                                # Source file update time is preserved separately; crawler capture time is assigned below.
                        # Keep crawler capture time separate from the bookmaker/provider quote timestamp.
                        for odds_quote in row.get("_odds_quotes") or []:
                            if not isinstance(odds_quote, dict):
                                continue
                            raw_quote = odds_quote.setdefault("raw", {})
                            source_ts = (odds_quote.get("source_quote_timestamp") or raw_quote.get("source_quote_timestamp")
                                         or raw_quote.get("source_opening_timestamp"))
                            if source_ts:
                                odds_quote["source_quote_timestamp"] = str(source_ts)
                                if odds_quote.get("source_marks_opening") is True:
                                    raw_quote.setdefault("source_opening_timestamp", str(source_ts))
                                else:
                                    raw_quote.setdefault("source_quote_timestamp", str(source_ts))
                            if row.get("odds_update_utc"):
                                raw_quote.setdefault("source_file_updated_at", str(row.get("odds_update_utc")))
                            odds_quote["captured_at"] = now_utc.isoformat()
                        for market_quote in row.get("_market_quotes") or []:
                            if not isinstance(market_quote, dict):
                                continue
                            source_ts = market_quote.get("source_quote_timestamp")
                            if source_ts:
                                market_quote["source_quote_timestamp"] = str(source_ts)
                            if row.get("odds_update_utc"):
                                market_quote.setdefault("source_file_updated_at", str(row.get("odds_update_utc")))
                            market_quote["captured_at"] = now_utc.isoformat()
                        record_source_url = str(row.get("_source_url") or url)
                        observed_categories = _observed_categories_for_row(row, source)
                        row["_data_categories"] = observed_categories
                        row["_provided_fields"] = source.get("provided_fields") or {}
                        row["_source_provider"] = str(source.get("provider") or name)
                        row["_source_domain"] = urlparse(record_source_url).netloc
                        row.setdefault("competition", key)
                        if not row.get("source_record_id"):
                            identity_rejected += 1
                            commit_source_batch(row_index)
                            continue
                        record_id = str(row["source_record_id"])
                        match_key = canonical_match_key(key, row)
                        if not match_key:
                            identity_rejected += 1
                            commit_source_batch(row_index)
                            continue
                        if not row.get("match_date"):
                            row["match_date"] = match_key.split(":", 2)[1]
                        touched_match_dates.add(match_key.split(":", 2)[1])
                        existing_ref = reference if reference is not None and reference.canonical_match_key == match_key else existing_by_key.get(match_key)
                        existing = load_existing(existing_ref)
                        if existing:
                            existing.payload = _merge_source_observation(
                                existing.payload or {}, row, name, record_source_url, record_id, key)
                            # Any new source evidence invalidates the derived snapshot marker.
                            existing.payload.pop("_derived_refresh_version", None)
                            existing.payload.pop("_derived_refresh_at", None)
                            existing.payload["_block_payloads"] = build_block_payloads(
                                existing.payload, existing.source_name, now_utc,
                                "pending_review", "enriched")
                            score, reasons = validate_record(key, existing.payload, existing.source_url, existing.source_name)
                            existing.quality_score, existing.reasons = score, reasons
                            existing.status = "quarantined" if not reasons else "rejected"
                            existing.payload["_block_payloads"] = build_block_payloads(
                                existing.payload, existing.source_name, now_utc,
                                existing.status, "enriched")
                            odds_stored += _store_odds_quotes(db, key, match_key, row, name, now_utc, odds_snapshot_cache)
                            touched_record_ids.add(existing.id)
                            commit_source_batch(row_index)
                            continue
                        row["_source_observations"] = [{
                            "source": name, "source_url": record_source_url, "source_record_id": record_id,
                            "observed_at": datetime.now(timezone.utc).isoformat(),
                            "data_categories": observed_categories,
                            "provided_fields": source.get("provided_fields") or {},
                            "field_values": {
                                field: row.get(field) for field in (
                                    "home_team", "away_team", "match_date", "kickoff_utc",
                                    "match_status", "competition", "competition_category",
                                    "is_adult_competition", "historical_only", "identity_only_date",
                                    "source_time_raw", "source_timezone_status",
                                ) if row.get(field) not in (None, "", [], {})
                            },
                            "data_values": {
                                field: row.get(field) for field in (
                                    "result_label", "postmatch_team_stats", "postmatch_player_stats",
                                    "_odds_quotes", "lineup_confirmed", "lineup_published_at",
                                    "formation", "starting_xi", "substitutes", "absent_players",
                                    "injury_suspension_list", "expected_starting_xi",
                                ) if row.get(field) not in (None, "", [], {})
                            },
                            "provider": str(source.get("provider") or name),
                            "domain": urlparse(record_source_url).netloc,
                        }]
                        row["_block_payloads"] = build_block_payloads(
                            row, name, now_utc, "pending_review", "new")
                        score, reasons = validate_record(key, row, record_source_url, name)
                        row["_block_payloads"] = build_block_payloads(
                            row, name, now_utc, "quarantined" if not reasons else "rejected", "new")
                        new_record = CrawlerRecord(
                            league_key=key, source_name=name, source_url=record_source_url,
                            source_record_id=record_id, canonical_match_key=match_key,
                            canonical_identity_checked=True,
                            status="quarantined" if not reasons else "rejected",
                            quality_score=score, reasons=reasons, payload=row,
                        )
                        db.add(new_record)
                        db.flush()
                        existing_by_key[match_key] = new_record.id
                        touched_record_ids.add(new_record.id)
                        odds_stored += _store_odds_quotes(db, key, match_key, row, name, now_utc, odds_snapshot_cache)
                        inserted += 1
                        commit_source_batch(row_index)
                    if dry_run:
                        db.rollback()
                    else:
                        db.commit()
                source_status = ("partial" if rows else "error") if provider == "understat" and understat_errors else "parsed" if rows else "empty"
                if understat_errors:
                    result["reason"] = f"{len(understat_errors)} Understat match detail requests failed"
                result.update({"status": source_status, "stored": inserted,
                               "odds_snapshots_stored": odds_stored,
                               "identity_rejected": identity_rejected, "dry_run": dry_run})
                _record_source_state(key, name, status=source_status, rows_seen=len(rows),
                                     success=source_status in {"parsed", "empty", "partial"}, attempted_at=now_utc, error=result.get("reason"))
                total_stored += inserted
            except httpx.HTTPStatusError as exc:
                result["reason"] = f"HTTP_{exc.response.status_code}"
                result["error_detail"] = (exc.response.text or "")[:200]
                _record_source_state(key, name, status="http_error", error=result["reason"], attempted_at=now_utc)
            except (httpx.HTTPError, UnicodeError, ValueError, TypeError) as exc:
                result["reason"] = type(exc).__name__
                _record_source_state(key, name, status="parse_or_fetch_error", error=result["reason"], attempted_at=now_utc)
            except Exception as exc:
                # A broken parser, unexpected response shape, or isolated database
                # failure for one public site must never abort the remaining sources.
                # Record the failure and continue the source loop.
                result["reason"] = f"isolated_source_failure:{type(exc).__name__}"
                result["error_detail"] = str(exc)[:300]
                try:
                    _record_source_state(
                        key, name, status="isolated_source_failure",
                        error=result["reason"], attempted_at=now_utc,
                    )
                except Exception:
                    pass
            source_results.append(result)
    # Capture upcoming bilateral injury/availability reports before the heavier
    # historical derivation backlog. This keeps near-term fixtures fresh even
    # when a league has hundreds of older records to enrich.
    try:
        availability_summary = await collect_espn_availability(key)
    except Exception as exc:
        availability_summary = {"status": "failed", "error": type(exc).__name__}

    derived_records_updated = 0
    block_quality_counts: dict[str, dict[str, int]] = {}
    derivation_version = "2026-12-month-window-v3-adult-metadata"
    derivation_filter = (
        CrawlerRecord.league_key == key,
        CrawlerRecord.canonical_match_key.is_not(None),
        CrawlerRecord.status.in_(FEATURE_DERIVATION_RECORD_STATUSES),
        CrawlerRecord.payload["is_adult_competition"].as_boolean().is_(True),
        or_(
            CrawlerRecord.id.in_(touched_record_ids),
            CrawlerRecord.payload["_derived_refresh_version"].as_string().is_distinct_from(derivation_version),
        ),
    )
    record_ids = []
    record_ids_by_month: dict[str, list[int]] = {}
    record_dates_by_month: dict[str, list[date]] = {}
    # Continue derivation for old quarantine records even when this source
    # pass touched no new rows. The version marker makes this an incremental
    # 256-record backlog drain; newly touched rows retain priority via the
    # first branch of derivation_filter.
    with SessionLocal() as db:
        touched_rows = db.execute(
            select(CrawlerRecord.id, CrawlerRecord.canonical_match_key).where(
                *derivation_filter
            ).order_by(CrawlerRecord.id.asc()).limit(256)
        ).all()
    for record_id, canonical_key in touched_rows:
        parts = str(canonical_key or "").split(":")
        try:
            target_day = datetime.fromisoformat(parts[1]).date()
        except (IndexError, ValueError):
            continue
        month_key = target_day.strftime("%Y-%m")
        record_ids_by_month.setdefault(month_key, []).append(int(record_id))
        record_dates_by_month.setdefault(month_key, []).append(target_day)
        record_ids.append(int(record_id))

    logger.info(
        "crawler derivation start league=%s records=%s month_batches=%s per_cycle_limit=256",
        key, len(record_ids), len(record_ids_by_month),
    )
    # Derive one calendar month at a time. The prior implementation used the
    # earliest touched date across the entire season as the stats lower bound
    # and retained detailed player/team stats through the latest date. A mixed
    # 2025+2026 batch therefore kept nearly two years of player JSON in memory
    # on a 512 MiB worker. A month-local 365-day window plus an upper date bound
    # keeps each working set bounded without using same-day/future data.
    for month_key in sorted(record_ids_by_month):
        month_record_ids = record_ids_by_month[month_key]
        month_dates = record_dates_by_month[month_key]
        stats_cutoff_date = (min(month_dates) - timedelta(days=365)).isoformat()
        stats_ceiling_date = max(month_dates).isoformat()
        # Build detailed feature history for only the teams in this small target
        # batch. League-wide scores remain available for standings, while player
        # and technical-stat JSON for unrelated teams is discarded before storage.
        for batch_start in range(0, len(month_record_ids), 4):
            batch_ids = month_record_ids[batch_start:batch_start + 4]
            with SessionLocal() as db:
                records_for_derivation = db.scalars(
                    select(CrawlerRecord).where(CrawlerRecord.id.in_(batch_ids))
                    .order_by(CrawlerRecord.id.asc())
                ).all()
                detailed_team_keys = {
                    _identity_team(team_name, key)
                    for record in records_for_derivation
                    for team_name in (
                        (record.payload or {}).get("home_team"),
                        (record.payload or {}).get("away_team"),
                    )
                    if team_name
                }
                league_payloads = []
                compact_rows = db.execute(
                    select(CrawlerRecord.payload).where(
                        CrawlerRecord.league_key == key,
                        CrawlerRecord.canonical_match_key.is_not(None),
                        CrawlerRecord.status.in_(FEATURE_DERIVATION_RECORD_STATUSES),
                    ).order_by(CrawlerRecord.id.asc())
                    .execution_options(stream_results=True, yield_per=64)
                )
                for (raw_payload,) in compact_rows:
                    league_payloads.append(
                        _compact_derivation_payload(
                            raw_payload or {}, stats_cutoff_date, stats_ceiling_date,
                            detailed_team_keys, key,
                        )
                    )
                compact_rows.close()
                del compact_rows
                for record in records_for_derivation:
                    payload = dict(record.payload or {})
                    canonical_parts = str(record.canonical_match_key or "").split(":")
                    if len(canonical_parts) >= 2:
                        try:
                            normalized_match_day = datetime.fromisoformat(canonical_parts[1]).date().isoformat()
                            if payload.get("match_date") != normalized_match_day:
                                payload.setdefault("source_match_date_raw", payload.get("match_date"))
                                payload["match_date"] = normalized_match_day
                        except ValueError:
                            pass
                    payload.update(derive_pre_match_features(payload, league_payloads))
                    payload["_derived_refresh_version"] = derivation_version
                    payload["_derived_refresh_at"] = datetime.now(timezone.utc).isoformat()
                    payload["canonical_match_key"] = record.canonical_match_key
                    pulled = record.pulled_at or datetime.now(timezone.utc)
                    payload["pulled_at"] = pulled.isoformat()
                    blocks = build_block_payloads(
                        payload, record.source_name, pulled,
                        record.status, "derived_refresh",
                    )
                    payload["_block_payloads"] = blocks
                    payload["_block_quality"] = audit_data_blocks(
                        payload, blocks, payload.get("_source_observations") or [],
                    )
                    record.payload = payload
                    derived_records_updated += 1
                    for block_key, result in payload["_block_quality"].items():
                        bucket = block_quality_counts.setdefault(
                            block_key, {"accepted": 0, "incomplete_or_unverified": 0}
                        )
                        bucket[result["acceptance_status"]] = bucket.get(
                            result["acceptance_status"], 0
                        ) + 1
                db.commit()
            del league_payloads
            del records_for_derivation
            gc.collect()
    logger.info(
        "crawler derivation complete league=%s updated=%s",
        key, derived_records_updated,
    )

    if promotion_summary is None:
        promotion_summary = promote_verified_upcoming_fixtures(key)
    try:
        logger.info("crawler training promotion start league=%s records=%s", key, len(record_ids))
        from app.services.crawler_training_bridge import promote_completed_crawler_history
        history_training_summary = {
            "history_promoted": 0,
            "history_skipped_quality": 0,
            "history_skipped_identity": 0,
            "history_partial_enrichment": 0,
        }
        # Promotion sessions are also bounded; do not keep hundreds of decoded
        # quarantine JSON records attached to one SQLAlchemy identity map.
        for promotion_start in range(0, len(record_ids), 64):
            batch_summary = promote_completed_crawler_history(
                key, record_ids=record_ids[promotion_start:promotion_start + 64]
            )
            for summary_key, summary_value in batch_summary.items():
                if isinstance(summary_value, int) and not isinstance(summary_value, bool):
                    history_training_summary[summary_key] = (
                        history_training_summary.get(summary_key, 0) + summary_value
                    )
                elif summary_key not in history_training_summary:
                    history_training_summary[summary_key] = summary_value
        # Drain a bounded slice of the existing quarantine backlog even when
        # no source returned a new row this pass. This guarantees that already
        # collected evidence is merged into history instead of waiting forever
        # for another source update to touch the fixture.
        try:
            backlog_summary = promote_completed_crawler_history(key, max_records=50)
            for summary_key, summary_value in backlog_summary.items():
                if isinstance(summary_value, int) and not isinstance(summary_value, bool):
                    history_training_summary[summary_key] = (
                        history_training_summary.get(summary_key, 0) + summary_value
                    )
            history_training_summary["history_backfill_status"] = "completed"
            logger.info(
                "crawler history backlog league=%s promoted=%s partial=%s skipped_quality=%s",
                key,
                backlog_summary.get("history_promoted", 0),
                backlog_summary.get("history_partial_enrichment", 0),
                backlog_summary.get("history_skipped_quality", 0),
            )
        except Exception as backlog_exc:
            history_training_summary["history_backfill_status"] = "failed"
            history_training_summary["history_backfill_error"] = type(backlog_exc).__name__
            logger.exception("crawler history backlog pass failed for league=%s", key)

        history_training_summary["history_promotion_status"] = "completed"
        logger.info(
            "crawler training promotion complete league=%s promoted=%s skipped_quality=%s skipped_identity=%s partial_enrichment=%s",
            key,
            history_training_summary.get("history_promoted", 0),
            history_training_summary.get("history_skipped_quality", 0),
            history_training_summary.get("history_skipped_identity", 0),
            history_training_summary.get("history_partial_enrichment", 0),
        )
    except Exception as exc:
        logger.exception("crawler-to-training promotion failed for league=%s", key)
        history_training_summary = {
            "history_promotion_status": "failed",
            "history_promotion_error": type(exc).__name__,
        }
    try:
        baseline_refresh = build_recent_baseline_snapshots(key)
    except Exception as exc:
        baseline_refresh = {"status": "failed", "error": type(exc).__name__}
    return {"status": "completed", "league_key": key, "sources_attempted": len(sources),
            "sources_failed": sum(1 for x in source_results if x["status"] not in {"parsed", "partial", "empty", "skipped_fresh"}),
            "sources_continued_after_failure": True,
            "source_results": source_results,
            "derived_records_updated": derived_records_updated,
            "block_quality_counts": block_quality_counts,
            "sources_parsed": sum(1 for x in source_results if x["status"] in {"parsed", "partial"}),
            "sources_skipped_fresh": sum(1 for x in source_results if x["status"] == "skipped_fresh"),
            "rows_seen": total_seen, "stored": total_stored,
            "training_imported": int(history_training_summary.get("history_promoted", 0) or 0),
            **promotion_summary, **history_training_summary,
            "availability_collection": availability_summary,
            "baseline_refresh": baseline_refresh,
            "source_results": source_results,
            "note": "Canonical fixture evidence is merged into history as it becomes available; only completed adult fixtures passing all six strict evidence families are marked training_eligible, while incomplete/conflicting fixtures remain quarantined."}
