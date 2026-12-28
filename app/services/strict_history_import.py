"""Authenticated, league-scoped historical result import for EPL and EFL Championship.

The endpoint processes one 1,000-event schedule page per invocation. Dry-run is the
default. Only exact provider competition identity + adult-men metadata + complete
final score/team/kickoff facts are persisted to the training dataset.
"""
from __future__ import annotations

import re
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Query
from sqlalchemy import select

from app.config import settings
from app.database import SessionLocal
from app.models import SportradarSeasonCatalog
from app.models_history import HistoricalMatchRecord
from app.providers.base import ProviderNotConfigured
from app.providers.sportradar import SportradarAPIError, SportradarClient
from app.services.historical_repository import deduplicate_historical_match_records, persist_historical_import
from app.services.historical_dataset import validate_historical_batch
from app.services.result_reconciliation import extract_official_results
from app.services.public_efl_import import is_allowed_efl_source_urls

router = APIRouter()
TARGET_LEAGUES = {
    "EPL": {"dataset": "epl"},
    "EFL_CHAMPIONSHIP": {"dataset": "efl_championship"},
}
PAGE_SIZE = 1000
CATALOG_TTL = timedelta(days=7)
YOUTH_MARKERS = (
    "u17", "u18", "u19", "u20", "u21", "u23", "youth", "women", "female",
    "reserve", "reserves", "academy", "secondteam", "premierleague2", "development", "bteam",
)


def resolve_target_competition(
    competitions: list[dict[str, Any]], league_key: str
) -> dict[str, str]:
    """Resolve one and only one official English adult-men competition; never guess IDs."""
    summary = SportradarClient.summarize_target_competitions(competitions)
    league = summary.get("leagues", {}).get(league_key, {})
    candidates = [
        item for item in league.get("candidates", [])
        if item.get("adult_men_confirmed") is True
        and isinstance(item.get("id"), str)
        and item["id"].startswith("sr:competition:")
        and item["id"].removeprefix("sr:competition:").isdigit()
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"{league_key} requires exactly one official catalog match with gender=men; "
            f"found {len(candidates)}."
        )
    return {"id": candidates[0]["id"], "name": str(candidates[0].get("name") or league_key)}


def _eligible_seasons(rows: Any, competition_id: str) -> list[dict[str, Any]]:
    if not isinstance(rows, list):
        return []
    eligible = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        season_id = row.get("id")
        if (
            not isinstance(season_id, str)
            or not season_id.startswith("sr:season:")
            or not season_id.removeprefix("sr:season:").isdigit()
        ):
            continue
        label = " ".join(str(row.get(k) or "") for k in ("name", "year")).casefold()
        normalized_label = re.sub(r"[^a-z0-9]", "", label)
        if any(marker in normalized_label for marker in YOUTH_MARKERS):
            continue
        eligible.append({
            "id": season_id,
            "name": row.get("name"),
            "year": row.get("year"),
            "start_date": row.get("start_date"),
            "end_date": row.get("end_date"),
            "competition_id": competition_id,
        })
    return sorted(eligible, key=lambda item: (str(item.get("start_date") or ""), item["id"]))


def _same_event(
    existing: HistoricalMatchRecord, candidate: dict[str, Any], competition_id: str
) -> bool:
    raw = existing.raw_record if isinstance(existing.raw_record, dict) else {}
    candidate_kickoff = datetime.fromisoformat(candidate["kickoff_utc"])
    existing_kickoff = existing.kickoff_utc
    if existing_kickoff is not None and existing_kickoff.tzinfo is None:
        existing_kickoff = existing_kickoff.replace(tzinfo=timezone.utc)
    return (
        existing.home_team_id == candidate.get("home_team_id")
        and existing.away_team_id == candidate.get("away_team_id")
        and existing_kickoff == candidate_kickoff
        and raw.get("source_competition_id") == competition_id
        and existing.home_score == candidate.get("home_score")
        and existing.away_score == candidate.get("away_score")
        and str(existing.match_status or "").lower() in {"closed", "ended", "finished"}
        and existing.validation_status == "accepted"
        and existing.evidence_status == "official_confirmed"
    )


def _authorize(token: str | None) -> None:
    expected = settings.sportradar_test_token
    if not expected:
        raise HTTPException(status_code=503, detail={"status": "not_configured"})
    if not token or not secrets.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail={"status": "unauthorized"})
    if not settings.sportradar_api_key:
        raise HTTPException(status_code=503, detail={"status": "provider_key_not_configured"})


@router.post("/v1/history/import/{league_key}")
async def import_history_page(
    league_key: str,
    dry_run: bool = Query(default=True),
    x_collection_token: str | None = Header(default=None),
):
    """Preview or import one page for exactly one supported league and season."""
    _authorize(x_collection_token)
    key = str(league_key or "").upper()
    target = TARGET_LEAGUES.get(key)
    if target is None:
        raise HTTPException(status_code=400, detail={
            "status": "unsupported_league", "allowed_leagues": list(TARGET_LEAGUES)
        })

    client = SportradarClient()
    try:
        with SessionLocal() as db:
            catalog = db.get(SportradarSeasonCatalog, key)
            fetched_at = catalog.fetched_at if catalog is not None else None
            if fetched_at is not None and fetched_at.tzinfo is None:
                fetched_at = fetched_at.replace(tzinfo=timezone.utc)
            cached_eligible_seasons = (
                _eligible_seasons(catalog.seasons, catalog.competition_id)
                if catalog is not None and catalog.competition_id
                else []
            )
            # An empty or fully filtered season cache is not evidence that every
            # season was imported. Force a fresh provider catalog read instead.
            refresh = (
                catalog is None
                or catalog.competition_id is None
                or not cached_eligible_seasons
                or fetched_at is None
                or fetched_at < datetime.now(timezone.utc) - CATALOG_TTL
            )
            if refresh:
                competitions = await client.fetch_competitions()
                competition = resolve_target_competition(competitions, key)
                seasons_response = await client.fetch_competition_seasons(competition["id"])
                if seasons_response.get("competition_id") != competition["id"]:
                    raise ValueError("Season catalog does not belong to the resolved competition.")
                seasons = _eligible_seasons(seasons_response.get("seasons"), competition["id"])
                if not seasons:
                    raise HTTPException(status_code=502, detail={"status": "no_verified_adult_seasons"})
                offsets = (
                    dict(catalog.schedule_offsets or {})
                    if catalog is not None and catalog.competition_id == competition["id"]
                    else {}
                )
            else:
                competition = {"id": catalog.competition_id, "name": key}
                seasons = _eligible_seasons(catalog.seasons, catalog.competition_id)
                offsets = dict(catalog.schedule_offsets or {})

            pending = [season for season in seasons if offsets.get(season["id"]) != -1]
            if not pending:
                return {
                    "status": "all_seasons_complete",
                    "league_key": key,
                    "competition_id": competition["id"],
                    "season_count": len(seasons),
                    "dry_run": dry_run,
                    "note": "All catalog seasons have reached the end of their schedule pages.",
                }
            season = pending[0]
            start = int(offsets.get(season["id"], 0) or 0)

        schedule = await client.fetch_season_schedule(season["id"], limit=PAGE_SIZE, start=start)
        if schedule.get("season_id") != season["id"]:
            raise HTTPException(status_code=502, detail={"status": "provider_season_mismatch"})

        extracted = extract_official_results(
            key,
            season["id"],
            schedule,
            expected_competition_id=competition["id"],
            observed_at=datetime.now(timezone.utc),
        )
        candidates = []
        already_present = 0
        identity_conflicts = 0
        with SessionLocal() as db:
            for candidate in extracted["accepted_candidates"]:
                candidate["dataset_key"] = target["dataset"]
                candidate["raw_record"]["source_competition_id"] = competition["id"]
                candidate["raw_record"]["source_season_id"] = season["id"]
                candidate["raw_record"]["is_adult_competition"] = True
                prior_rows = list(db.scalars(select(HistoricalMatchRecord).where(
                    HistoricalMatchRecord.league_key == key,
                    HistoricalMatchRecord.provider_match_id == candidate["provider_match_id"],
                )))
                if not prior_rows:
                    candidates.append(candidate)
                elif all(_same_event(row, candidate, competition["id"]) for row in prior_rows):
                    already_present += 1
                else:
                    identity_conflicts += 1

            inserted = 0
            if not dry_run and candidates:
                outcomes = [
                    {"status": "accepted", "record": item, "reasons": []}
                    for item in candidates
                ]
                persisted = persist_historical_import(db, outcomes)
                inserted = persisted.get("inserted", 0)
                already_present += persisted.get("already_present", 0)

            returned = int(schedule.get("returned_match_count") or 0)
            next_offset = start + returned
            page_complete = returned < PAGE_SIZE
            if not dry_run:
                catalog = db.get(SportradarSeasonCatalog, key)
                if catalog is None:
                    catalog = SportradarSeasonCatalog(
                        league_key=key,
                        competition_id=competition["id"],
                        seasons=seasons,
                        schedule_offsets={},
                    )
                    db.add(catalog)
                catalog.competition_id = competition["id"]
                catalog.seasons = seasons
                updated_offsets = dict(catalog.schedule_offsets or {})
                updated_offsets[season["id"]] = -1 if page_complete else next_offset
                catalog.schedule_offsets = updated_offsets
                catalog.fetched_at = datetime.now(timezone.utc)
                db.commit()

        return {
            "status": "dry_run_complete" if dry_run else "page_imported",
            "league_key": key,
            "dataset_key": target["dataset"],
            "competition_id": competition["id"],
            "season_id": season["id"],
            "season_name": season.get("name"),
            "page_start": start,
            "page_size": PAGE_SIZE,
            "provider_rows_returned": int(schedule.get("returned_match_count") or 0),
            "complete_final_candidates": extracted["accepted_candidate_count"],
            "new_candidates": len(candidates),
            "already_present": already_present,
            "identity_conflicts_not_imported": identity_conflicts,
            "excluded_reasons": extracted["excluded"],
            "inserted": inserted,
            "page_complete": page_complete,
            "next_offset": None if page_complete else next_offset,
            "dry_run": dry_run,
            "note": (
                "Preview only; no database changes were made."
                if dry_run else
                "Only complete official final-score records were written. Incomplete and conflicting rows were excluded."
            ),
        }
    except HTTPException:
        raise
    except ProviderNotConfigured:
        raise HTTPException(status_code=503, detail={"status": "provider_not_configured"}) from None
    except SportradarAPIError as exc:
        status = 429 if exc.category == "rate_limit" else 502
        raise HTTPException(status_code=status, detail={
            "status": "provider_error", "category": exc.category,
            "upstream_status": exc.status_code, "message": str(exc),
        }) from None
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"status": "identity_verification_failed", "message": str(exc)}) from None



@router.post("/v1/history/dedupe")
def deduplicate_history_records(
    x_collection_token: str | None = Header(default=None),
):
    """Merge duplicate canonical match rows before training or importing."""
    expected = settings.fap_collection_token
    if not expected or not x_collection_token or not secrets.compare_digest(x_collection_token, expected):
        raise HTTPException(status_code=401, detail={"status": "unauthorized"})
    with SessionLocal() as db:
        result = deduplicate_historical_match_records(db)
        db.commit()
    return {"status": "deduplicated", **result}


@router.post("/v1/history/public-import/efl-championship")
def import_public_efl_championship_history(
    payload: dict[str, Any],
    x_collection_token: str | None = Header(default=None),
):
    """Persist only independently matched EFL results supplied by the CI importer."""
    expected = settings.fap_collection_token
    if not expected or not x_collection_token or not secrets.compare_digest(x_collection_token, expected):
        raise HTTPException(status_code=401, detail={"status": "unauthorized"})
    records = payload.get("records")
    if not isinstance(records, list) or not records or len(records) > 500:
        raise HTTPException(status_code=400, detail={"status": "invalid_batch_size", "max_records": 500})
    expected_source_prefix = "seanelvidge/England-football-results+"
    allowed_divisions = {"Football League Championship", "EFL Championship"}
    allowed_cross_check_sources = {
        "england_results_csv", "openfootball_season_txt", "matchdaynightly_results"
    }
    for row in records:
        raw = row.get("raw_record") if isinstance(row, dict) and isinstance(row.get("raw_record"), dict) else {}
        cross = raw.get("cross_check") if isinstance(raw.get("cross_check"), dict) else {}
        urls = raw.get("source_urls") if isinstance(raw.get("source_urls"), dict) else {}
        if (
            row.get("league_key") != "EFL_CHAMPIONSHIP"
            or not str(row.get("source") or "").startswith(expected_source_prefix)
            or not any(provider in str(row.get("source") or "") for provider in ("openfootball", "matchdaynightly"))
            or row.get("evidence_status") != "independently_cross_checked"
            or raw.get("tier") != 2
            or raw.get("division") not in allowed_divisions
            or cross.get("matched") is not True
            or "england_results_csv" not in set(cross.get("sources") or [])
            or not set(cross.get("sources") or []).intersection({"openfootball_season_txt", "matchdaynightly_results"})
            or not set(cross.get("sources") or []).issubset(allowed_cross_check_sources)
            or int(cross.get("secondary_source_count", 0) or 0) < 1
            or not is_allowed_efl_source_urls(urls)
        ):
            raise HTTPException(status_code=422, detail={"status": "cross_source_evidence_check_failed"})
    outcomes = validate_historical_batch(records)
    accepted = sum(1 for item in outcomes if item.get("status") == "accepted")
    quarantined = len(outcomes) - accepted
    with SessionLocal() as db:
        persistence = persist_historical_import(db, outcomes)
    return {
        "status": "imported",
        "league_key": "EFL_CHAMPIONSHIP",
        "dataset_key": "efl_championship",
        "received": len(records),
        "accepted": accepted,
        "quarantined": quarantined,
        "persistence": persistence,
        "evidence_policy": "independently_cross_checked_two_public_archives",
    }


@router.get("/v1/history/public-import/efl-championship/health")
def public_efl_history_import_health():
    """Deployment readiness probe for the public EFL archive importer."""
    return {
        "status": "ready",
        "league_key": "EFL_CHAMPIONSHIP",
        "source_gate_version": "efl-public-source-gate-3",
        "accepted_secondary_sources": ["openfootball", "matchdaynightly"],
        "identity_merge_version": "canonical-match-upsert-1",
    }
