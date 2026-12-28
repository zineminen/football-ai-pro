"""Server-side automatic Sportradar data-access validation.

One upstream request is issued at a time. State is process-local and resets
after a Render restart; this is a diagnostic runner, not durable ingestion.
"""
from __future__ import annotations

import asyncio
import logging
import re
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable

from fastapi import APIRouter, HTTPException, Header
from fastapi.responses import HTMLResponse
from sqlalchemy import select

from app.config import settings
from app.database import SessionLocal
from app.models_history import HistoricalMatchRecord
from app.models import Match, DataSnapshot, ModelRun, ProviderRequestUsage, SportradarSeasonCatalog
from app.models_trained import LeagueModelArtifact
from app.providers.sportradar_normalizer import (
    normalize_sportradar_summary,
    merge_verified_extended_summary,
)
from app.services.historical_repository import persist_historical_import
from app.services.league_model import MIN_TRAINING_MATCHES, MODEL_VERSION, TRAINING_EPOCHS, train_league_model
from app.services.prediction import run_prediction
from app.providers.sportradar import SportradarAPIError, SportradarClient
from app.providers.sportradar_checks import TARGETS, teams_check, season_info_check

router = APIRouter()
logger = logging.getLogger("football_ai_pro.auto_collection")
AUTO_LEAGUES = list(TARGETS)
REQUEST_GAP_SECONDS = 1.1  # Trial default is 1 QPS; keep a small safety margin.
CYCLE_GAP_SECONDS = 24 * 60 * 60  # Budget the default 1,000-call rolling 30-day trial quota.
ODDS_LOOKAHEAD_HOURS = 168  # Capture opening odds up to seven days before kickoff.
MAX_ODDS_REQUESTS_PER_RUN = 2
ODDS_ROLLING_SOFT_CAP = 400  # Preserve a large quota reserve for core feeds and recovery.
SEASON_CATALOG_TTL = timedelta(days=7)  # One directory refresh per league per week at most.
MISSING_KEY_RETRY_SECONDS = 5 * 60
CHECKS_PER_LEAGUE = 1  # one schedule request; historical summaries are counted separately
MAX_HISTORY_PER_LEAGUE = 1000  # Import every completed fixture with a score in the schedule response.
MAX_SUMMARY_FALLBACK_PER_LEAGUE = 0  # Skip incomplete schedule scores and retry on the next daily pass.
MAX_HALFTIME_BACKFILL_PER_LEAGUE = 2  # Two recent summary requests per league per daily pass, bounded by the trial quota.
MAX_DETAILED_HISTORY_AGE_DAYS = 365  # Older events are archived to basic scores by the provider.
MAX_UPCOMING_PREDICTIONS_PER_LEAGUE = 3  # Bound daily model runs without extra provider requests.
_last_upstream_request_at = 0.0
_provider_cooldown_active = False  # Stop the current batch after the first provider-wide 429.
_season_catalogs: dict[str, list[str]] = {}
_season_cursors: dict[str, int] = {league: 0 for league in AUTO_LEAGUES}
_pinned_seasons: dict[str, str] = {}  # Keep draining a partially processed page before rotating seasons.

_state: dict[str, Any] = {
    "status": "starting",
    "enabled": True,
    "completed": 0,
    "total": len(AUTO_LEAGUES) * 2,
    "current": None,
    "results": [],
    "historical_results": [],
    "started_at": None,
    "updated_at": None,
    "next_run_at": None,
    "last_error": None,
}
_runner_task: asyncio.Task | None = None
# Advance through schedule pages per league/season; DB deduplication makes restarts safe.
_schedule_offsets: dict[tuple[str, str], int] = {}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _season_rotation_index(season_count: int, observed_at: datetime | None = None) -> int:
    """Choose a stable daily season slot so scheduled one-shot runs advance across history.

    The previous cursor lived only in process memory. GitHub Actions invokes the
    one-shot endpoint in a fresh process, so it repeatedly selected the newest
    season and never backfilled older seasons. UTC day rotation survives restarts
    without another provider request or a database migration.
    """
    if season_count <= 1:
        return 0
    observed_day = (observed_at or datetime.now(timezone.utc)).astimezone(timezone.utc).date()
    # Anchor the cycle to the rollout date so the first pass always starts at
    # the oldest catalog season, then advances one season per UTC day.
    rotation_anchor = datetime(2026, 12, 27, tzinfo=timezone.utc).date()
    elapsed_days = (observed_day - rotation_anchor).days
    return (season_count - 1 - (elapsed_days % season_count)) % season_count


def _eligible_adult_seasons(seasons: Any, competition_id: str) -> list[dict[str, Any]]:
    """Keep only valid season URNs from the configured adult competition; reject youth/women labels."""
    if not isinstance(seasons, list):
        return []
    excluded = ("u17", "u18", "u19", "u20", "u21", "u23", "youth", "women", "female")
    eligible = []
    for item in seasons:
        if not isinstance(item, dict):
            continue
        season_id = item.get("id")
        if not isinstance(season_id, str) or not season_id.startswith("sr:season:") or not season_id.removeprefix("sr:season:").isdigit():
            continue
        label = " ".join(str(item.get(key) or "") for key in ("name", "year")).lower()
        if any(token in label for token in excluded):
            continue
        eligible.append({
            "id": season_id,
            "name": item.get("name"),
            "year": item.get("year"),
            "start_date": item.get("start_date"),
            "end_date": item.get("end_date"),
            "is_current": item.get("is_current") is True,
            "competition_id": competition_id,
        })
    # Newest first: the restart-safe rotation starts from the oldest season slot.
    eligible.sort(key=lambda x: str(x.get("start_date") or x.get("year") or ""), reverse=True)
    return eligible


def _persistent_schedule_offset(league: str, season_id: str) -> int:
    with SessionLocal() as db:
        entry = db.get(SportradarSeasonCatalog, league)
        offsets = entry.schedule_offsets if entry and isinstance(entry.schedule_offsets, dict) else {}
        try:
            return max(0, int(offsets.get(season_id, 0)))
        except (TypeError, ValueError):
            return 0


def _save_schedule_offset(league: str, season_id: str, offset: int) -> None:
    with SessionLocal() as db:
        entry = db.get(SportradarSeasonCatalog, league)
        if entry is None:
            return
        offsets = dict(entry.schedule_offsets) if isinstance(entry.schedule_offsets, dict) else {}
        offsets[season_id] = max(0, int(offset))
        entry.schedule_offsets = offsets
        db.commit()


async def _season_catalog_for_league(league: str, client: SportradarClient) -> tuple[list[dict[str, Any]], str]:
    """Load a durable weekly season catalog; refresh only when missing or expired."""
    target = TARGETS[league]
    cached = None
    with SessionLocal() as db:
        cached = db.get(SportradarSeasonCatalog, league)
        if cached and cached.competition_id == target["competition_id"]:
            age = datetime.now(timezone.utc) - (cached.fetched_at if cached.fetched_at.tzinfo else cached.fetched_at.replace(tzinfo=timezone.utc))
            cached_rows = _eligible_adult_seasons(cached.seasons, target["competition_id"])
            if age < SEASON_CATALOG_TTL and cached_rows:
                _season_catalogs[league] = [row["id"] for row in cached_rows]
                return cached_rows, "persistent_cache"
    payload = await _invoke(
        league,
        "season_catalog",
        lambda: client.fetch_competition_seasons(target["competition_id"]),
    )
    if isinstance(payload, dict):
        rows = _eligible_adult_seasons(payload.get("seasons"), target["competition_id"])
        if rows:
            with SessionLocal() as db:
                entry = db.get(SportradarSeasonCatalog, league)
                if entry is None:
                    entry = SportradarSeasonCatalog(league_key=league, competition_id=target["competition_id"], seasons=rows)
                    db.add(entry)
                else:
                    entry.competition_id = target["competition_id"]
                    entry.seasons = rows
                entry.fetched_at = datetime.now(timezone.utc)
                db.commit()
            _season_catalogs[league] = [row["id"] for row in rows]
            return rows, "refreshed"
    # If the provider temporarily fails, retain a valid stale catalog before falling back to the known current season.
    if cached and cached.competition_id == target["competition_id"]:
        stale_rows = _eligible_adult_seasons(cached.seasons, target["competition_id"])
        if stale_rows:
            _season_catalogs[league] = [row["id"] for row in stale_rows]
            return stale_rows, "stale_cache_after_refresh_failure"
    fallback = [{"id": target["season_id"], "name": "configured season fallback", "is_current": True, "competition_id": target["competition_id"]}]
    _season_catalogs[league] = [target["season_id"]]
    return fallback, "configured_current_season_fallback"


def _record(league: str, check_name: str, status: str, data: Any = None) -> None:
    _state["results"].append({
        "league_key": league,
        "league_name": TARGETS[league]["name"],
        "check": check_name,
        "status": status,
        "observed_at": _now(),
        "data": data,
    })
    _state["completed"] = len(_state["results"])
    _state["updated_at"] = _now()
    print(f"auto_collection league={league} check={check_name} status={status}", flush=True)


async def _invoke(league: str, check_name: str, fn: Callable[[], Awaitable[Any]]) -> Any:
    global _last_upstream_request_at, _provider_cooldown_active
    _state["current"] = {"league_key": league, "check": check_name}
    if _provider_cooldown_active:
        _record(league, check_name, "skipped", {"reason": "provider_wide_cooldown_already_detected"})
        return None
    _state["updated_at"] = _now()
    wait = REQUEST_GAP_SECONDS - (time.monotonic() - _last_upstream_request_at)
    if wait > 0:
        await asyncio.sleep(wait)
    _last_upstream_request_at = time.monotonic()
    try:
        result = await fn()
        status = result.get("status", "accessible") if isinstance(result, dict) else "accessible"
        _record(league, check_name, status, result)
        return result
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
        status = detail.get("status", "failed")
        _record(league, check_name, status, {"http_status": exc.status_code, **detail})
        logger.warning(
            "auto_collection_http_failure league=%s check=%s http_status=%s category=%s",
            league, check_name, exc.status_code, detail.get("category", "unknown"),
        )
        if exc.status_code == 429 or detail.get("category") in {"rate_limit", "rate_limit_cooldown"}:
            _provider_cooldown_active = True
        if detail.get("category") == "authentication_or_entitlement":
            _state["last_error"] = detail
        return None
    except SportradarAPIError as exc:
        data = {"category": exc.category, "upstream_status": exc.status_code, "message": str(exc)}
        _record(league, check_name, "failed", data)
        logger.warning(
            "auto_collection_provider_failure league=%s check=%s category=%s upstream_status=%s",
            league, check_name, exc.category, exc.status_code if exc.status_code is not None else "none",
        )
        if exc.status_code == 429 or exc.category in {"rate_limit", "rate_limit_cooldown"}:
            _provider_cooldown_active = True
        if exc.category == "authentication_or_entitlement":
            _state["last_error"] = data
        return None
    except Exception as exc:
        _record(league, check_name, "failed", {
            "error": type(exc).__name__,
            "message": str(exc),
        })
        logger.warning(
            "auto_collection_internal_failure league=%s check=%s error_type=%s",
            league, check_name, type(exc).__name__,
        )
        return None


async def _skip(league: str, check_name: str, reason: str) -> None:
    _record(league, check_name, "skipped", {"reason": reason})


def _already_imported_event_ids(league: str) -> set[str]:
    """Read persisted event IDs so each daily cycle advances through history."""
    try:
        with SessionLocal() as db:
            rows = db.scalars(
                select(HistoricalMatchRecord.provider_match_id).where(
                    HistoricalMatchRecord.league_key == league,
                    HistoricalMatchRecord.provider_match_id.is_not(None),
                )
            )
            return {value for value in rows if isinstance(value, str)}
    except Exception as exc:
        _state["last_error"] = {"historical_database_read": type(exc).__name__}
        return set()


def _train_league_model_sync(league: str) -> dict[str, Any]:
    """Run synchronous database/model work outside the ASGI event loop."""
    with SessionLocal() as db:
        return train_league_model(db, league)


def _train_existing_league_history(league: str, trigger: str) -> dict[str, Any]:
    """Reuse an artifact only when no new verified target data requires retraining."""
    try:
        with SessionLocal() as db:
            existing = db.scalar(select(LeagueModelArtifact).where(
                LeagueModelArtifact.league_key == league,
                LeagueModelArtifact.status == "ready",
            ))
            records = list(db.scalars(
                select(HistoricalMatchRecord).where(
                    HistoricalMatchRecord.league_key == league,
                    HistoricalMatchRecord.validation_status == "accepted",
                    HistoricalMatchRecord.evidence_status.in_(["official_confirmed", "user_screenshot_confirmed"]),
                    HistoricalMatchRecord.match_status.in_(["closed", "ended", "finished"]),
                )
            ))
        verified_event_ids = {
            record.provider_match_id or f"row:{record.id}"
            for record in records
            if record.home_team_id and record.away_team_id
            and record.home_score is not None and record.away_score is not None
        }
        half_time_event_ids = {
            record.provider_match_id or f"row:{record.id}"
            for record in records
            if record.home_team_id and record.away_team_id
            and record.home_score is not None and record.away_score is not None
            and _has_verified_half_time(record.raw_record)
            and record.raw_record.get("half_time_home_score") <= int(record.home_score)
            and record.raw_record.get("half_time_away_score") <= int(record.away_score)
        }
        current_verified_count = len(verified_event_ids)
        current_half_time_count = len(half_time_event_ids)

        if existing is not None and existing.model_version == MODEL_VERSION:
            artifact = existing.artifact or {}
            metrics = existing.metrics or {}
            heads_ready = (
                len(artifact.get("home_goal_weights", [])) == 5
                and len(artifact.get("away_goal_weights", [])) == 5
                and len(artifact.get("total_goal_weights", [])) == 7
            )
            new_verified_matches = current_verified_count > int(existing.sample_count or 0)
            new_trainable_htft = (
                current_half_time_count >= MIN_TRAINING_MATCHES
                and current_half_time_count > int(artifact.get("half_time_full_time_sample_count", 0) or 0)
            )
            current_epoch_config = metrics.get("training_epochs") == TRAINING_EPOCHS
            if heads_ready and current_epoch_config and not new_verified_matches and not new_trainable_htft:
                print(
                    f"historical_batch_training league={league} inserted=0 "
                    f"trigger={trigger} training=skipped_current_model "
                    f"verified_matches={current_verified_count} "
                    f"half_time_samples={current_half_time_count} "
                    f"model_version={existing.model_version}",
                    flush=True,
                )
                return {
                    "status": "already_ready",
                    "model_version": existing.model_version,
                    "sample_count": existing.sample_count,
                    "observed_half_time_samples": current_half_time_count,
                }
        training = _train_league_model_sync(league)
        print(
            f"historical_batch_training league={league} inserted=0 "
            f"trigger={trigger} training={training.get('status')} "
            f"verified_matches={training.get('verified_match_count', training.get('sample_count', 0))} "
            f"half_time_samples={current_half_time_count}",
            flush=True,
        )
        return training
    except Exception as exc:
        print(
            f"historical_batch_training league={league} inserted=0 "
            f"trigger={trigger} status=failed error={type(exc).__name__}",
            flush=True,
        )
        return {"status": "failed", "error": type(exc).__name__}


def _schedule_evidence_payload(schedule: dict[str, Any], sample: dict[str, Any]) -> dict[str, Any]:
    """Build score evidence without discarding the exact competition identity."""
    return {
        "generated_at": schedule.get("generated_at"),
        "sport_event": {
            "id": sample.get("sport_event_id"),
            "start_time": sample.get("start_time"),
            "sport_event_context": {
                "competition": {
                    "id": sample.get("competition_id"),
                    "name": sample.get("competition"),
                    "gender": sample.get("competition_gender"),
                }
            },
            "competitors": sample.get("competitors", []),
        },
        "sport_event_status": {
            "status": sample.get("status"),
            "home_score": sample.get("home_score"),
            "away_score": sample.get("away_score"),
            "period_scores": sample.get("period_scores", []),
        },
    }


def _backfill_existing_history_competition_identity(
    league: str, schedule: dict[str, Any]
) -> dict[str, Any]:
    """Append exact competition identity to existing rows using their season schedule.

    Season schedules provide event IDs, competition IDs, team IDs and final scores.
    This avoids spending one summary request per historical event merely to recover
    a competition ID that was discarded by an earlier importer.
    """
    target = TARGETS.get(league)
    expected_competition_id = target.get("competition_id") if target else None
    samples = schedule.get("matches") if isinstance(schedule.get("matches"), list) else []
    eligible_samples = [
        sample for sample in samples
        if isinstance(sample, dict)
        and isinstance(sample.get("sport_event_id"), str)
        and sample.get("sport_event_id", "").startswith("sr:sport_event:")
        and sample.get("competition_id") == expected_competition_id
        and str(sample.get("status") or "").lower() in {"closed", "ended", "finished"}
        and isinstance(sample.get("home_score"), int) and not isinstance(sample.get("home_score"), bool)
        and isinstance(sample.get("away_score"), int) and not isinstance(sample.get("away_score"), bool)
    ]
    if not eligible_samples:
        return {"status": "no_eligible_schedule_events", "checked": 0, "inserted": 0}

    event_ids = {sample["sport_event_id"] for sample in eligible_samples}
    with SessionLocal() as db:
        rows = list(db.scalars(
            select(HistoricalMatchRecord)
            .where(
                HistoricalMatchRecord.league_key == league,
                HistoricalMatchRecord.provider_match_id.in_(event_ids),
            )
            .order_by(HistoricalMatchRecord.id.desc())
        ))
        latest_by_event: dict[str, HistoricalMatchRecord] = {}
        for history_row in rows:
            if history_row.provider_match_id:
                latest_by_event.setdefault(history_row.provider_match_id, history_row)

        revisions = []
        conflicts = 0
        already_verified = 0
        for sample in eligible_samples:
            existing = latest_by_event.get(sample["sport_event_id"])
            if existing is None:
                continue
            old_record = existing.raw_record if isinstance(existing.raw_record, dict) else {}
            old_competition_id = old_record.get("source_competition_id")
            if old_competition_id == expected_competition_id:
                already_verified += 1
                continue
            if old_competition_id not in (None, ""):
                conflicts += 1
                continue
            if (
                existing.validation_status != "accepted"
                or existing.evidence_status not in {"official_confirmed", "user_screenshot_confirmed"}
                or str(existing.match_status or "").lower() not in {"closed", "ended", "finished"}
            ):
                continue
            competitors = sample.get("competitors") if isinstance(sample.get("competitors"), list) else []
            home = next((item for item in competitors if isinstance(item, dict) and item.get("qualifier") == "home"), {})
            away = next((item for item in competitors if isinstance(item, dict) and item.get("qualifier") == "away"), {})
            if (
                existing.home_team_id != home.get("id")
                or existing.away_team_id != away.get("id")
                or existing.home_score != sample.get("home_score")
                or existing.away_score != sample.get("away_score")
            ):
                conflicts += 1
                continue

            normalized = normalize_sportradar_summary(
                league, _schedule_evidence_payload(schedule, sample)
            )
            new_record = normalized.get("record") if isinstance(normalized.get("record"), dict) else {}
            if normalized.get("status") != "accepted" or new_record.get("source_competition_id") != expected_competition_id:
                conflicts += 1
                continue

            # Keep richer facts from the old audit row when this basic schedule
            # response does not contain them; never replace real stats with absence.
            for field, value in old_record.items():
                if field not in new_record or new_record[field] in (None, {}, []):
                    new_record[field] = value
            for section in ("team_statistics", "player_statistics", "match_context", "coverage_properties"):
                if not new_record.get(section) and old_record.get(section):
                    new_record[section] = old_record[section]
            for status_field in ("team_statistics_status", "player_statistics_status"):
                if (
                    new_record.get(status_field) == "unavailable"
                    and old_record.get(status_field) in {"available", "partial"}
                ):
                    new_record[status_field] = old_record[status_field]
            # These are the facts newly established by the exact season schedule.
            new_record["source_competition_id"] = expected_competition_id
            new_record["is_adult_competition"] = True
            revisions.append(normalized)

        persistence = persist_historical_import(db, revisions) if revisions else {"inserted": 0, "already_present": 0}

    return {
        "status": "completed",
        "checked": len(eligible_samples),
        "matched_existing_events": len(latest_by_event),
        "already_verified": already_verified,
        "identity_conflicts": conflicts,
        "inserted": persistence.get("inserted", 0),
        "already_present": persistence.get("already_present", 0),
        "method": "exact_sport_event_id_plus_team_ids_and_final_score",
    }


def _persist_history(league: str, event_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Persist one evidence-validated row; defer model fitting until the league batch ends."""
    normalized = normalize_sportradar_summary(league, payload)
    normalized_id = (normalized.get("record") or {}).get("provider_match_id")
    if normalized_id != event_id:
        normalized["status"] = "quarantined"
        normalized.setdefault("reasons", []).append("summary_event_id_mismatch")
    with SessionLocal() as db:
        persistence = persist_historical_import(db, [normalized])
    print(
        f"historical_ingestion league={league} event={event_id} "
        f"validation={normalized.get('status')} "
        f"inserted={persistence.get('inserted', 0)} "
        f"duplicates={persistence.get('already_present', 0)} "
        f"training=deferred_to_batch",
        flush=True,
    )
    return {
        "event_id": event_id,
        "normalization_status": normalized.get("status"),
        "quarantine_reasons": normalized.get("reasons", []),
        "persistence": persistence,
    }



def _upcoming_fixture_candidates(schedule: dict[str, Any], now: datetime | None = None) -> list[dict[str, Any]]:
    """Select only confirmed adult-league future fixtures with exact provider team IDs."""
    observed = now or datetime.now(timezone.utc)
    candidates = []
    for row in schedule.get("matches", []):
        if not isinstance(row, dict):
            continue
        event_id = row.get("sport_event_id")
        if not isinstance(event_id, str) or not event_id.startswith("sr:sport_event:"):
            continue
        if row.get("start_time_confirmed") is not True:
            continue
        if str(row.get("status") or "").lower() not in {"not_started", "scheduled"}:
            continue
        competitors = row.get("competitors") if isinstance(row.get("competitors"), list) else []
        home = next((x for x in competitors if isinstance(x, dict) and x.get("qualifier") == "home"), None)
        away = next((x for x in competitors if isinstance(x, dict) and x.get("qualifier") == "away"), None)
        if not home or not away or not home.get("id") or not away.get("id"):
            continue
        try:
            kickoff = datetime.fromisoformat(str(row.get("start_time")).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            continue
        if kickoff.tzinfo is None or kickoff.utcoffset() is None or kickoff <= observed:
            continue
        candidates.append({
            "sport_event_id": event_id,
            "kickoff_utc": kickoff.astimezone(timezone.utc),
            "home_team_id": home["id"],
            "home_team": home.get("name"),
            "away_team_id": away["id"],
            "away_team": away.get("name"),
            "match_status": str(row["status"]).lower(),
            "start_time_confirmed": True,
            "coverage": row.get("coverage"),
            "provider_generated_at": schedule.get("generated_at"),
        })
    candidates.sort(key=lambda x: x["kickoff_utc"])
    return candidates[:MAX_UPCOMING_PREDICTIONS_PER_LEAGUE]


def _has_recent_baseline_snapshot(snapshots: list[DataSnapshot], event_id: str) -> bool:
    """Return true when this exact fixture already has a fresh baseline snapshot."""
    for snapshot in snapshots:
        payload = snapshot.payload if isinstance(snapshot.payload, dict) else {}
        fixture = payload.get("fixture") if isinstance(payload.get("fixture"), dict) else {}
        if (
            payload.get("snapshot_scope") == "pre_match_baseline"
            and (payload.get("sport_event_id") == event_id or fixture.get("sport_event_id") == event_id)
        ):
            return True
    return False


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _prediction_needs_refresh(latest_run: ModelRun | None, artifact: LeagueModelArtifact | None) -> bool:
    """Refresh a prediction when its saved run predates the currently trained artifact."""
    if artifact is None or getattr(artifact, "status", None) != "ready":
        return latest_run is None or latest_run.status != "completed"
    if latest_run is None or latest_run.status != "completed":
        return True
    if latest_run.model_version != artifact.model_version:
        return True
    run_at = _as_utc(latest_run.started_at)
    trained_at = _as_utc(artifact.trained_at)
    return trained_at is not None and (run_at is None or run_at < trained_at)


def _persist_upcoming_predictions(league: str, schedule: dict[str, Any]) -> dict[str, Any]:
    """Create verified limited-baseline snapshots and real model runs from the same schedule call."""
    candidates = _upcoming_fixture_candidates(schedule)
    summary = {
        "fixtures_considered": len(candidates),
        "matches_created": 0,
        "matches_updated": 0,
        "baseline_snapshots_created": 0,
        "model_runs_completed": 0,
        "model_runs_blocked": 0,
        "model_runs_refreshed": 0,
        "fixtures_without_sufficient_form": 0,
        "fixtures_skipped_recent_snapshot": 0,
        "fixtures_reused_recent_snapshot": 0,
        "runs": [],
        "prediction_scope": "limited_1x2_historical_baseline_only",
    }
    if not candidates:
        return summary

    latest_kickoff = max(item["kickoff_utc"] for item in candidates)
    with SessionLocal() as db:
        history_rows = (
            db.query(HistoricalMatchRecord)
            .filter(
                HistoricalMatchRecord.league_key == league,
                HistoricalMatchRecord.validation_status == "accepted",
                HistoricalMatchRecord.evidence_status.in_(["official_confirmed", "user_screenshot_confirmed"]),
                HistoricalMatchRecord.match_status.in_(["closed", "ended", "finished"]),
                HistoricalMatchRecord.home_score.is_not(None),
                HistoricalMatchRecord.away_score.is_not(None),
                HistoricalMatchRecord.kickoff_utc.is_not(None),
                HistoricalMatchRecord.kickoff_utc < latest_kickoff,
            )
            .order_by(HistoricalMatchRecord.kickoff_utc.desc(), HistoricalMatchRecord.id.desc())
            .limit(1500)
            .all()
        )

        for fixture in candidates:
            match = db.scalars(
                select(Match).where(Match.provider_match_id == fixture["sport_event_id"])
            ).first()
            if match is None:
                match = Match(
                    provider_match_id=fixture["sport_event_id"],
                    league_key=league,
                    home_team=fixture["home_team"],
                    away_team=fixture["away_team"],
                    kickoff_utc=fixture["kickoff_utc"],
                    status=fixture["match_status"],
                    is_adult_competition=True,
                )
                db.add(match)
                summary["matches_created"] += 1
            else:
                match.league_key = league
                match.home_team = fixture["home_team"]
                match.away_team = fixture["away_team"]
                match.kickoff_utc = fixture["kickoff_utc"]
                match.status = fixture["match_status"]
                match.is_adult_competition = True
                summary["matches_updated"] += 1
            db.flush()

            # GitHub Actions may retry the authenticated request. Reuse a fresh
            # verified baseline rather than creating duplicate snapshots/runs.
            freshness_cutoff = datetime.now(timezone.utc) - timedelta(hours=6)
            recent_snapshots = db.scalars(
                select(DataSnapshot).where(
                    DataSnapshot.match_id == match.id,
                    DataSnapshot.source_status == "verified",
                    DataSnapshot.captured_at >= freshness_cutoff,
                ).order_by(DataSnapshot.captured_at.desc())
            ).all()
            if _has_recent_baseline_snapshot(recent_snapshots, fixture["sport_event_id"]):
                latest_run = db.scalars(
                    select(ModelRun)
                    .where(ModelRun.match_id == match.id)
                    .order_by(ModelRun.started_at.desc(), ModelRun.id.desc())
                    .limit(1)
                ).first()
                current_artifact = db.scalars(
                    select(LeagueModelArtifact)
                    .where(LeagueModelArtifact.league_key == league)
                    .limit(1)
                ).first()
                if not _prediction_needs_refresh(latest_run, current_artifact):
                    summary["fixtures_skipped_recent_snapshot"] += 1
                    continue

                # Keep the verified snapshot, but rerun inference against the
                # newest trained artifact. No provider request or new snapshot
                # is needed for a model-only refresh.
                summary["fixtures_reused_recent_snapshot"] += 1
                try:
                    prediction = run_prediction(db, match)
                    summary["runs"].append({
                        "match_id": match.id,
                        "sport_event_id": fixture["sport_event_id"],
                        "status": prediction.get("status", "blocked"),
                        "run_id": prediction.get("run_id"),
                        "model_version": prediction.get("model_version"),
                        "refreshed": True,
                    })
                    if prediction.get("status") == "completed":
                        summary["model_runs_completed"] += 1
                        summary["model_runs_refreshed"] += 1
                    else:
                        summary["model_runs_blocked"] += 1
                except Exception as exc:
                    db.rollback()
                    summary["model_runs_blocked"] += 1
                    summary["runs"].append({
                        "sport_event_id": fixture["sport_event_id"],
                        "status": "error",
                        "error_type": type(exc).__name__,
                        "refreshed": True,
                    })
                continue

            form_sections: dict[str, Any] = {}
            team_statistics: dict[str, Any] = {}
            for team_id in (fixture["home_team_id"], fixture["away_team_id"]):
                team_rows = []
                for row in history_rows:
                    if row.home_team_id == team_id:
                        team_rows.append({
                            "points": 3 if row.home_score > row.away_score else 1 if row.home_score == row.away_score else 0,
                            "goals_for": row.home_score,
                            "goals_against": row.away_score,
                        })
                    elif row.away_team_id == team_id:
                        team_rows.append({
                            "points": 3 if row.away_score > row.home_score else 1 if row.home_score == row.away_score else 0,
                            "goals_for": row.away_score,
                            "goals_against": row.home_score,
                        })
                    if len(team_rows) == 5:
                        break
                if len(team_rows) < 3:
                    form_sections = {}
                    break
                form_sections[team_id] = {
                    "matches": len(team_rows),
                    "points": sum(x["points"] for x in team_rows),
                    "goals_for": sum(x["goals_for"] for x in team_rows),
                    "goals_against": sum(x["goals_against"] for x in team_rows),
                    "source": "verified_same_league_historical_match_records",
                }
                team_statistics[team_id] = {
                    "last_matches": len(team_rows),
                    "average_goals_for": round(sum(x["goals_for"] for x in team_rows) / len(team_rows), 3),
                    "average_goals_against": round(sum(x["goals_against"] for x in team_rows) / len(team_rows), 3),
                    "source": "verified_same_league_historical_match_records",
                }

            if len(form_sections) != 2:
                summary["fixtures_without_sufficient_form"] += 1
                continue

            observed_at = datetime.now(timezone.utc)
            db.add(DataSnapshot(
                match_id=match.id,
                source="Sportradar season schedule plus verified same-league history",
                source_status="verified",
                captured_at=observed_at,
                payload={
                    "snapshot_scope": "pre_match_baseline",
                    "observed_at": observed_at.isoformat(),
                    "sport_event_id": fixture["sport_event_id"],
                    "fixture": {
                        **fixture,
                        "kickoff_utc": fixture["kickoff_utc"].isoformat(),
                    },
                    "recent_form": form_sections,
                    "team_statistics": team_statistics,
                    "squad_status": {
                        "status": "not_covered",
                        "detail": "This scheduled workflow does not verify injuries or suspensions.",
                    },
                    "lineup_status": {
                        "status": "not_yet_confirmed_or_unavailable",
                        "detail": "No starting XI is asserted; lineup feed was not used by this limited baseline.",
                    },
                    "verified_sections": ["fixture", "recent_form", "team_statistics"],
                    "prediction_scope": "limited_1x2_historical_baseline",
                    "limitations": ["injuries_not_verified", "lineups_not_confirmed", "odds_not_included"],
                    "provider_generated_at": fixture.get("provider_generated_at"),
                },
                notes="Verified fixture and same-league form only; no verified injuries, confirmed lineups, odds or detailed player data.",
            ))
            db.flush()
            summary["baseline_snapshots_created"] += 1

            try:
                prediction = run_prediction(db, match)
                summary["runs"].append({
                    "match_id": match.id,
                    "sport_event_id": fixture["sport_event_id"],
                    "status": prediction.get("status", "blocked"),
                    "run_id": prediction.get("run_id"),
                    "model_version": prediction.get("model_version"),
                })
                if prediction.get("status") == "completed":
                    summary["model_runs_completed"] += 1
                else:
                    summary["model_runs_blocked"] += 1
            except Exception as exc:
                db.rollback()
                summary["model_runs_blocked"] += 1
                summary["runs"].append({
                    "sport_event_id": fixture["sport_event_id"],
                    "status": "error",
                    "error_type": type(exc).__name__,
                })
        db.commit()
    return summary


def _has_verified_half_time(raw_record: Any) -> bool:
    raw = raw_record if isinstance(raw_record, dict) else {}
    home = raw.get("half_time_home_score")
    away = raw.get("half_time_away_score")
    return (
        isinstance(home, int) and not isinstance(home, bool) and home >= 0
        and isinstance(away, int) and not isinstance(away, bool) and away >= 0
    )


def _within_detailed_history_window(
    row: HistoricalMatchRecord, now: datetime | None = None
) -> bool:
    """Only request match-level detail while the provider still retains it."""
    kickoff = getattr(row, "kickoff_utc", None)
    if kickoff is None:
        return False
    if kickoff.tzinfo is None:
        kickoff = kickoff.replace(tzinfo=timezone.utc)
    observed = now or datetime.now(timezone.utc)
    return kickoff >= observed - timedelta(days=MAX_DETAILED_HISTORY_AGE_DAYS)


async def _backfill_half_time_history(league: str, client: SportradarClient) -> dict[str, Any]:
    """Backfill one recent missing period-score summary per league pass; append an audit revision."""
    with SessionLocal() as db:
        records = list(db.scalars(
            select(HistoricalMatchRecord)
            .where(
                HistoricalMatchRecord.league_key == league,
                HistoricalMatchRecord.validation_status == "accepted",
                HistoricalMatchRecord.evidence_status.in_(["official_confirmed", "user_screenshot_confirmed"]),
                HistoricalMatchRecord.match_status.in_(["closed", "ended", "finished"]),
                HistoricalMatchRecord.provider_match_id.is_not(None),
            )
            .order_by(HistoricalMatchRecord.kickoff_utc.desc(), HistoricalMatchRecord.id.desc())
        ))
    # History is append-only: every enrichment creates a new audit revision.
    # The query is newest-first, so retain only the latest revision per provider
    # event before deciding whether another upstream request is needed. Without
    # this, an older unchecked revision remains eligible forever and the same
    # match summary is fetched repeatedly, wasting quota without adding samples.
    latest_revision_by_event: dict[str, HistoricalMatchRecord] = {}
    for history_row in records:
        event_id = history_row.provider_match_id
        if not isinstance(event_id, str) or not event_id:
            continue
        latest_revision_by_event.setdefault(event_id, history_row)
    records = list(latest_revision_by_event.values())

    def raw(row: HistoricalMatchRecord) -> dict[str, Any]:
        return row.raw_record if isinstance(row.raw_record, dict) else {}

    # Reuse the same bounded summary request for both halftime and team-stat
    # backfills. Existing halftime-complete records must remain eligible for
    # statistics enrichment; otherwise the new normalizer would never reach
    # most of the already-imported history.
    candidate = next((
        row for row in records
        if row.provider_match_id
        and _within_detailed_history_window(row)
        and (
            (
                not _has_verified_half_time(raw(row))
                and not raw(row).get("half_time_backfill_checked_at")
            )
            or (
                raw(row).get("team_statistics_status") not in {"available", "partial"}
                and not raw(row).get("team_statistics_backfill_checked_at")
            )
            or (
                raw(row).get("player_statistics_status") not in {"available", "partial"}
                and not raw(row).get("player_statistics_backfill_checked_at")
            )
            or (
                not raw(row).get("match_context_backfill_checked_at")
                and not any(
                    (raw(row).get("match_context") or {}).get(section)
                    for section in ("venue", "weather", "referees", "ground")
                )
            )
        )
    ), None)
    if candidate is None:
        return {"status": "no_missing_history_enrichment_candidate"}

    event_id = candidate.provider_match_id
    summary = await _invoke(
        league,
        "historical_half_time_backfill",
        lambda: client._get_json(f"sport_events/{event_id}/summary"),
    )
    if not isinstance(summary, dict):
        return {"status": "summary_fetch_failed", "event_id": event_id}

    normalized = normalize_sportradar_summary(league, summary)
    row = normalized.get("record") or {}
    # Never attach period scores to a different event or a conflicting final result.
    identity_matches = (
        row.get("provider_match_id") == event_id
        and row.get("home_team_id") == candidate.home_team_id
        and row.get("away_team_id") == candidate.away_team_id
        and row.get("home_score") == candidate.home_score
        and row.get("away_score") == candidate.away_score
    )
    if normalized.get("status") != "accepted" or not identity_matches:
        return {"status": "summary_identity_or_result_mismatch", "event_id": event_id}
    coverage = row.get("coverage_properties") if isinstance(row.get("coverage_properties"), dict) else {}
    extended_coverage = bool(
        coverage.get("extended_team_stats") or coverage.get("extended_player_stats")
    )
    if extended_coverage:
        extended_payload = await _invoke(
            league,
            "historical_extended_statistics_backfill",
            lambda: client.fetch_event_extended_summary(event_id),
        )
        if isinstance(extended_payload, dict):
            extended_status = merge_verified_extended_summary(row, extended_payload)
        else:
            extended_status = "unavailable_or_entitlement_blocked"
    else:
        extended_status = "not_covered_for_event"
    normalized["record"]["extended_statistics_status"] = extended_status
    normalized["record"]["extended_statistics_backfill_checked_at"] = _now()

    has_half_time = _has_verified_half_time(row)
    stats_status = row.get("team_statistics_status")
    has_team_statistics = stats_status in {"available", "partial"}
    if not has_half_time:
        # Do not repeatedly request matches whose provider coverage lacks period scores.
        normalized["record"]["half_time_backfill_checked_at"] = _now()
        normalized["record"]["half_time_backfill_status"] = "period_scores_unavailable"
    if not has_team_statistics:
        # A missing statistics block is not a zero-valued statistics record.
        # Keep an audit marker so unsupported competitions are not polled forever.
        normalized["record"]["team_statistics_backfill_checked_at"] = _now()
    player_stats_status = row.get("player_statistics_status")
    if player_stats_status not in {"available", "partial"}:
        normalized["record"]["player_statistics_backfill_checked_at"] = _now()
    context = row.get("match_context") if isinstance(row.get("match_context"), dict) else {}
    if not any(context.get(section) for section in ("venue", "weather", "referees", "ground")):
        normalized["record"]["match_context_backfill_checked_at"] = _now()

    def persist_enrichment_revision():
        with SessionLocal() as db:
            return persist_historical_import(db, [normalized])
    persistence = await asyncio.to_thread(persist_enrichment_revision)
    inserted = persistence.get("inserted", 0)
    if has_half_time and inserted:
        result_status = "half_time_backfilled"
    elif has_team_statistics and inserted:
        result_status = "team_statistics_backfilled"
    elif not has_half_time and not has_team_statistics:
        result_status = "period_scores_unavailable"
    elif not has_team_statistics:
        result_status = "team_statistics_unavailable"
    else:
        result_status = "audit_revision_already_present"
    return {
        "status": result_status,
        "event_id": event_id,
        "half_time_home_score": row.get("half_time_home_score"),
        "half_time_away_score": row.get("half_time_away_score"),
        "team_statistics_status": stats_status,
        "player_statistics_status": player_stats_status,
        "extended_statistics_status": extended_status,
        "player_statistics_fields": {
            side: len(values)
            for side, values in (row.get("player_statistics") or {}).items()
        },
        "match_context_fields": {
            key: bool(value) for key, value in context.items()
        },
        "team_statistics_fields": {
            side: sorted(values.keys())
            for side, values in (row.get("team_statistics") or {}).items()
        },
        "persistence": persistence,
    }

async def _backfill_half_time_history_batch(
    league: str,
    client: SportradarClient,
    limit: int = MAX_HALFTIME_BACKFILL_PER_LEAGUE,
) -> list[dict[str, Any]]:
    """Backfill a bounded number of recent halftime summaries, stopping on the first failure."""
    results: list[dict[str, Any]] = []
    reusable_statuses = {
        "half_time_backfilled",
        "period_scores_unavailable",
        "team_statistics_backfilled",
        "team_statistics_unavailable",
        "audit_revision_already_present",
    }
    for _ in range(max(0, limit)):
        result = await _backfill_half_time_history(league, client)
        results.append(result)
        if result.get("status") not in reusable_statuses:
            break
    return results


async def _run_league(league: str, season_step: int = 0) -> bool:
    """Rotate through cached adult seasons and independently backfill audited match data."""
    client = SportradarClient()
    try:
        backfill_results = await _backfill_half_time_history_batch(league, client)
        if _provider_cooldown_active:
            _record(league, "league_batch", "blocked", {"reason": "provider_wide_rate_limit_cooldown"})
            return False
        for half_time_backfill in backfill_results:
            print(
                f"historical_half_time_backfill league={league} status={half_time_backfill.get('status')} "
                f"event_id={half_time_backfill.get('event_id')}",
                flush=True,
            )
        first_backfill = backfill_results[0] if backfill_results else {"status": "not_requested"}
        _state["historical_results"].append({
            "league_key": league,
            "status": first_backfill.get("status"),
            "half_time_backfill": first_backfill,
            "backfill_results": backfill_results,
        })
    except Exception as exc:
        logger.exception("historical_half_time_backfill_failed league=%s", league)
        half_time_backfill = {"status": "backfill_failed", "error": type(exc).__name__}
        _state["historical_results"].append({
            "league_key": league, "status": "backfill_failed",
            "half_time_backfill": half_time_backfill,
            "backfill_results": [half_time_backfill],
        })

    # Resolve the competition's official season directory once per seven-day cache window.
    seasons, catalog_source = await _season_catalog_for_league(league, client)
    base_index = _season_rotation_index(len(seasons))
    season_id = seasons[(base_index + max(0, season_step)) % len(seasons)]["id"]
    pinned = _pinned_seasons.get(league)
    if pinned and any(item["id"] == pinned for item in seasons):
        season_id = pinned
    print(
        f"historical_season_selection league={league} season={season_id} "
        f"catalog_source={catalog_source} season_count={len(seasons)} season_step={season_step}",
        flush=True,
    )
    offset_key = (league, season_id)
    page_start = _schedule_offsets.get(offset_key, _persistent_schedule_offset(league, season_id))
    schedule = await _invoke(
        league,
        "schedule_sample",
        lambda: client.fetch_season_schedule(season_id, limit=1000, start=page_start),
    )
    if schedule is None:
        await _skip(league, "historical_summary_sample", "Schedule feed did not return a usable sample.")
        return True
    try:
        identity_backfill = await asyncio.to_thread(
            _backfill_existing_history_competition_identity, league, schedule
        )
        _record(
            league,
            "historical_competition_identity_backfill",
            identity_backfill.get("status", "completed"),
            identity_backfill,
        )
    except Exception as exc:
        logger.exception("historical_competition_identity_backfill_failed league=%s", league)
        _record(league, "historical_competition_identity_backfill", "failed", {"error_type": type(exc).__name__})
    try:
        upcoming_result = await asyncio.to_thread(_persist_upcoming_predictions, league, schedule)
        _record(league, "upcoming_prediction", "accessible", upcoming_result)
    except Exception as exc:
        logger.exception("upcoming_fixture_prediction_failed league=%s", league)
        _record(league, "upcoming_prediction", "failed", {"error_type": type(exc).__name__})
    returned_count = int(schedule.get("returned_match_count") or 0)
    completed_count = sum(
        1 for item in schedule.get("matches", [])
        if isinstance(item, dict)
        and str(item.get("status") or "").lower() in {"closed", "ended", "finished"}
    )
    print(
        f"historical_schedule_page league={league} season={season_id} "
        f"start={page_start} returned={returned_count} "
        f"completed={completed_count}",
        flush=True,
    )
    if returned_count == 0:
        # End of this season feed: restart from the first page on the next cycle.
        _schedule_offsets[offset_key] = 0
        await asyncio.to_thread(_save_schedule_offset, league, season_id, 0)
        _pinned_seasons.pop(league, None)
        await asyncio.to_thread(_train_existing_league_history, league, "empty_schedule_page")
        await _skip(league, "historical_summary_sample", "Schedule page empty; pagination reset to first page.")
        return True

    completed = [
        item for item in schedule.get("matches", [])
        if isinstance(item, dict)
        and str(item.get("status") or "").lower() in {"closed", "ended", "finished"}
        and isinstance(item.get("sport_event_id"), str)
        and item["sport_event_id"].startswith("sr:sport_event:")
    ]
    if not completed:
        _schedule_offsets[offset_key] = page_start + returned_count
        await asyncio.to_thread(_save_schedule_offset, league, season_id, page_start + returned_count)
        _pinned_seasons.pop(league, None)
        await asyncio.to_thread(_train_existing_league_history, league, "page_without_completed_matches")
        await _skip(league, "historical_summary_sample", "No completed match on this schedule page; advancing pagination offset.")
        return True

    already_imported = await asyncio.to_thread(_already_imported_event_ids, league)
    unimported = [
        item for item in reversed(completed)
        if item["sport_event_id"] not in already_imported
    ]
    pending = unimported[:MAX_HISTORY_PER_LEAGUE]

    if not pending:
        _schedule_offsets[offset_key] = page_start + returned_count
        await asyncio.to_thread(_save_schedule_offset, league, season_id, page_start + returned_count)
        _pinned_seasons.pop(league, None)
        await asyncio.to_thread(_train_existing_league_history, league, "page_already_audited")
        await _skip(league, "historical_summary_sample", "All completed matches on this schedule page are audited; advancing pagination offset.")
        return True

    _state["current"] = {"league_key": league, "check": "historical_summary_sample", "schedule_start": page_start, "schedule_returned": returned_count}
    page_complete = True
    summary_fallback_count = 0
    batch_inserted = 0
    for index, sample in enumerate(pending):
        event_id = sample["sport_event_id"]
        if isinstance(sample.get("home_score"), int) and isinstance(sample.get("away_score"), int):
            evidence_payload = _schedule_evidence_payload(schedule, sample)
            evidence_source = "official_season_schedule_with_final_score"
        else:
            # Do not spend an extra Summary call when the schedule omits the final score.
            # The next daily schedule pass can pick up the official score once available.
            _state["historical_results"].append({
                "league_key": league, "event_id": event_id,
                "status": "skipped_missing_final_score",
            })
            continue

        try:
            ingestion = await asyncio.to_thread(_persist_history, league, event_id, evidence_payload)
            batch_inserted += int((ingestion.get("persistence") or {}).get("inserted", 0))
            history_status = ingestion["normalization_status"]
        except Exception as exc:
            page_complete = False
            ingestion = {"event_id": event_id, "error": type(exc).__name__}
            history_status = "persistence_failed"
        _state["historical_results"].append({
            "league_key": league, "event_id": event_id,
            "status": history_status, "result": ingestion,
        })
        _state["results"][-1]["data"] = {
            "sport_event_id": event_id,
            "schedule_status": sample.get("status"),
            "schedule_start": page_start,
            "schedule_returned": returned_count,
            "generated_at": evidence_payload.get("generated_at"),
            "evidence_source": evidence_source,
            "historical_ingestion": ingestion,
            "validation_scope": "official completed fixture and score evidence normalized and audited in PostgreSQL; model fitting is deferred until the league batch ends",
        }
    # Always evaluate the league's existing verified dataset. A page may
    # contain only already-imported rows, but the model may never have been
    # trained after those rows were first persisted.
    try:
        training = await asyncio.to_thread(_train_league_model_sync, league)
        print(
            f"historical_batch_training league={league} inserted={batch_inserted} "
            f"training={training.get('status')} "
            f"verified_matches={training.get('verified_match_count', training.get('sample_count', 0))}",
            flush=True,
        )
    except Exception as exc:
        print(
            f"historical_batch_training league={league} inserted={batch_inserted} "
            f"status=failed error={type(exc).__name__}",
            flush=True,
        )
    if page_complete and len(unimported) <= len(pending):
        _schedule_offsets[offset_key] = page_start + returned_count
        _pinned_seasons.pop(league, None)
    elif page_complete:
        _pinned_seasons[league] = season_id
        print(
            f"historical_schedule_page league={league} season={season_id} "
            f"start={page_start} remaining_unimported={len(unimported) - len(pending)} "
            f"action=continue_same_page",
            flush=True,
        )
    return True

async def _automatic_runner() -> None:
    while True:
        if not settings.sportradar_api_key:
            _state.update({
                "status": "waiting_for_api_key",
                "current": None,
                "last_error": "SPORTRADAR_API_KEY is not configured on the service.",
                "updated_at": _now(),
                "next_run_at": None,
            })
            await asyncio.sleep(MISSING_KEY_RETRY_SECONDS)
            continue

        _state.update({
            "status": "running",
            "completed": 0,
            "total": len(AUTO_LEAGUES) * (CHECKS_PER_LEAGUE + MAX_SUMMARY_FALLBACK_PER_LEAGUE - 1),
            "current": None,
            "results": [],
            "historical_results": [],
            "started_at": _now(),
            "updated_at": _now(),
            "last_error": None,
            "next_run_at": None,
        })

        blocked = False
        # A-League's current season alone has fewer than the 100 verified
        # matches required for training. Process the next two catalog seasons
        # in this same rate-limited pass so the dataset can reach the gate
        # without waiting for multiple daily cycles.
        season_passes = {"A_LEAGUE_MEN": 3}
        for league in AUTO_LEAGUES:
            for season_step in range(season_passes.get(league, 1)):
                can_continue = await _run_league(league, season_step=season_step)
                if not can_continue:
                    blocked = True
                    break
            if blocked:
                break

        _state.update({
            "status": "blocked_by_entitlement" if blocked else "completed",
            "current": None,
            "updated_at": _now(),
            "next_run_at": datetime.fromtimestamp(
                datetime.now(timezone.utc).timestamp() + CYCLE_GAP_SECONDS,
                timezone.utc,
            ).isoformat(),
        })
        await asyncio.sleep(CYCLE_GAP_SECONDS)


@router.on_event("startup")
async def start_automatic_validation() -> None:
    global _runner_task
    if not settings.sportradar_auto_collection_enabled:
        _state.update({
            "status": "paused_by_configuration",
            "enabled": False,
            "current": None,
            "updated_at": _now(),
            "last_error": "Automatic in-process collection is disabled by default to protect web request responsiveness. Enable SPORTRADAR_AUTO_COLLECTION_ENABLED only when a dedicated worker or sufficient service capacity is available.",
        })
        logger.warning("automatic_collection disabled_by_configuration")
        return
    if _runner_task is None or _runner_task.done():
        _runner_task = asyncio.create_task(_automatic_runner())


@router.get("/v1/providers/sportradar/auto-check/status")
async def automatic_validation_status():
    return dict(_state)


@router.get("/v1/providers/sportradar/batch-check/page", response_class=HTMLResponse)
def automatic_validation_page():
    return """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Football AI Pro 自动验证</title>
<style>body{font:16px system-ui;max-width:850px;margin:24px auto;padding:0 16px;background:#101827;color:#edf2fa}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#1c293b;padding:14px;border-radius:9px}
small{color:#bdc8d8}</style></head><body><h1>Football AI Pro 3.10</h1>
<h2>服务端自动验证状态</h2>
<p>服务器自动检查七个联赛，并把官方已结束比赛摘要逐场规范化、写入PostgreSQL审计表；每个联赛轮换读取官方赛季目录中的历史赛季，每个赛季独立分页；每轮每个联赛最多新增5场，达到门槛后才尝试独立训练。</p>
<p><small>上游请求按试用版1 QPS限制，间隔约1.1秒；每日每联赛最多采集2场历史摘要，七联赛每日最多约28次请求，以控制默认每30天1,000次的试用额度。已写入数据库的比赛ID会跳过，避免重复。免费实例休眠或重启会中断本轮，数据库中的历史记录仍保留。</small></p>
<pre id="out">正在读取服务端状态…</pre>
<script>
const out=document.getElementById('out');
async function refresh(){
 try{const r=await fetch('/v1/providers/sportradar/auto-check/status',{cache:'no-store'});out.textContent=JSON.stringify(await r.json(),null,2)}
 catch(e){out.textContent='暂时无法读取服务端状态：'+e.message}
}
refresh();setInterval(refresh,15000);
</script></body></html>"""


@router.post("/v1/providers/sportradar/auto-check/upcoming/run")
async def run_upcoming_refresh(x_collection_token: str | None = Header(default=None)):
    """Refresh confirmed upcoming fixtures only; keep historical backfill on its daily budget."""
    # This route is called by the GitHub upcoming-fixture workflow. Prefer its
    # dedicated token; retain the legacy token as a backward-compatible fallback.
    expected_token = settings.fap_collection_token or settings.fap_collection_token or settings.sportradar_test_token
    if not expected_token:
        raise HTTPException(status_code=503, detail={"status": "not_configured"})
    if not x_collection_token or not secrets.compare_digest(x_collection_token, expected_token):
        raise HTTPException(status_code=401, detail={"status": "unauthorized"})
    if not settings.sportradar_api_key:
        raise HTTPException(status_code=503, detail={"status": "not_configured"})
    if _collection_lock.locked():
        raise HTTPException(status_code=409, detail={"status": "collection_already_running"})

    async with _collection_lock:
        global _provider_cooldown_active
        _provider_cooldown_active = False
        _state.update({}
            "status": "upcoming_refresh_running",
            "enabled": True,
            "completed": 0,
            "total": len(AUTO_LEAGUES),
            "current": None,
            "results": [],
            "historical_results": [],
            "started_at": _now(),
            "updated_at": _now(),
            "next_run_at": None,
            "last_error": None,
        })
        failures = []
        considered = snapshots = completed = blocked = 0
        client = SportradarClient()
        for league in AUTO_LEAGUES:
            schedule = await _invoke(
                league,
                "upcoming_schedule_refresh",
                lambda league=league: client.fetch_season_schedule(
                    TARGETS[league]["season_id"], limit=1000, start=0
                ),
            )
            if not isinstance(schedule, dict):
                failures.append({"league": league, "reason": "schedule_unavailable"})
                continue
            try:
                result = await asyncio.to_thread(_persist_upcoming_predictions, league, schedule)
                _record(league, "upcoming_prediction_refresh", "accessible", result)
                considered += int(result.get("fixtures_considered", 0))
                snapshots += int(result.get("baseline_snapshots_created", 0))
                completed += int(result.get("model_runs_completed", 0))
                blocked += int(result.get("model_runs_blocked", 0))
            except Exception as exc:
                logger.exception("upcoming_refresh_failed league=%s", league)
                failures.append({"league": league, "reason": type(exc).__name__})
        status = "completed" if not failures else "partial_failure"
        _state.update({
            "status": status,
            "current": None,
            "updated_at": _now(),
            "last_error": failures or None,
        })
        return {
            "status": status,
            "leagues_processed": len(AUTO_LEAGUES) - len(failures),
            "leagues_total": len(AUTO_LEAGUES),
            "upcoming_fixtures_considered": considered,
            "baseline_snapshots_created": snapshots,
            "model_runs_completed": completed,
            "model_runs_blocked": blocked,
            "failures": failures,
            "started_at": _state.get("started_at"),
            "completed_at": _state.get("updated_at"),
            "note": "Upcoming schedule refresh only; does not fetch historical event summaries, injuries, confirmed lineups or odds.",
        }


def _persist_match_enrichment(match_id: int, source: str, payload: dict[str, Any]) -> int:
    """Persist one provider feed as an auditable snapshot without mixing source sections."""
    with SessionLocal() as db:
        match = db.get(Match, match_id)
        if match is None:
            raise ValueError("Match not found while persisting enrichment.")
        snapshot = DataSnapshot(
            match_id=match_id,
            source=source,
            source_status="accessible",
            payload=payload,
            notes="Provider endpoint returned data; individual facts and official confirmation status must be validated separately. Not consumed by the baseline model.",
        )
        db.add(snapshot)
        db.commit()
        db.refresh(snapshot)
        return snapshot.id


@router.post("/v1/matches/{match_id}/data-enrichment/run")
async def run_match_data_enrichment(match_id: int, x_collection_token: str | None = Header(default=None)):
    """Fetch season availability, match lineups and prematch odds independently for one verified fixture."""
    expected_token = settings.fap_collection_token or settings.sportradar_test_token
    if not expected_token:
        raise HTTPException(status_code=503, detail={"status": "not_configured", "message": "SPORTRADAR_TEST_TOKEN is not configured."})
    if not x_collection_token or not secrets.compare_digest(x_collection_token, expected_token):
        raise HTTPException(status_code=401, detail={"status": "unauthorized"})
    if not settings.sportradar_api_key:
        raise HTTPException(status_code=503, detail={"status": "not_configured", "message": "SPORTRADAR_API_KEY is not configured."})
    if _collection_lock.locked():
        raise HTTPException(status_code=409, detail={"status": "collection_already_running"})
    with SessionLocal() as db:
        match = db.get(Match, match_id)
        if match is None:
            raise HTTPException(status_code=404, detail={"status": "match_not_found"})
        league = match.league_key
        sport_event_id = match.provider_match_id
    target = TARGETS.get(league)
    if target is None or not sport_event_id or not sport_event_id.startswith("sr:sport_event:"):
        raise HTTPException(status_code=422, detail={"status": "unverified_fixture", "message": "Fixture must have a Sportradar sport event ID and a supported league."})

    client = SportradarClient()
    results: dict[str, Any] = {}
    snapshots: dict[str, int] = {}
    async with _collection_lock:
        for section, call in (
            ("season_missing_players", lambda: client.fetch_season_missing_players(target["season_id"])),
            ("event_lineups", lambda: client.fetch_event_lineups(sport_event_id)),
            ("prematch_odds", lambda: client.fetch_prematch_odds(sport_event_id)),
        ):
            data = await _invoke(league, f"match_enrichment_{section}", call)
            if isinstance(data, dict) and data.get("status") == "accessible":
                try:
                    snapshot_id = await asyncio.to_thread(_persist_match_enrichment, match_id, f"sportradar:{section}", data)
                    snapshots[section] = snapshot_id
                    results[section] = {"status": "accessible", "snapshot_id": snapshot_id, "record_count": data.get("record_count"), "market_count": data.get("market_count"), "lineups_confirmed": data.get("lineups_confirmed")}
                except Exception as exc:
                    logger.exception("match_enrichment_persist_failed match_id=%s section=%s", match_id, section)
                    results[section] = {"status": "persist_failed", "reason": type(exc).__name__}
            else:
                last = _state.get("results", [])[-1] if _state.get("results") else {}
                results[section] = {"status": last.get("status", "unavailable"), "detail": last.get("data")}
    return {
        "status": "completed" if len(snapshots) == 3 else "partial",
        "match_id": match_id,
        "sport_event_id": sport_event_id,
        "league_key": league,
        "sections": results,
        "snapshots_created": len(snapshots),
        "prediction_scope": "data enrichment is stored for audit; current baseline model does not consume these fields yet",
    }



def _enrichment_rotation_start(now: datetime | None = None) -> int:
    """Rotate the selected league every six-hour UTC slot, not just once per day."""
    observed = now or datetime.now(timezone.utc)
    slot = observed.date().toordinal() * 4 + observed.hour // 6
    return slot % len(AUTO_LEAGUES)


def _upcoming_enrichment_matches(hours: int = 48) -> list[dict[str, Any]]:
    """Choose one verified adult fixture globally, rotating league every six hours."""
    now = datetime.now(timezone.utc)
    until = now + timedelta(hours=hours)
    with SessionLocal() as db:
        rows = db.scalars(
            select(Match)
            .where(
                Match.is_adult_competition.is_(True),
                Match.kickoff_utc.is_not(None),
                Match.kickoff_utc >= now,
                Match.kickoff_utc <= until,
            )
            .order_by(Match.kickoff_utc.asc())
        ).all()
        chosen: dict[str, dict[str, Any]] = {}
        for row in rows:
            if row.league_key not in AUTO_LEAGUES or row.league_key in chosen:
                continue
            if not row.provider_match_id or not row.provider_match_id.startswith("sr:sport_event:"):
                continue
            chosen[row.league_key] = {
                "match_id": row.id,
                "league_key": row.league_key,
                "sport_event_id": row.provider_match_id,
                "home_team": row.home_team,
                "away_team": row.away_team,
                "kickoff_utc": row.kickoff_utc.isoformat(),
            }
        if not chosen:
            return []
        rotation_start = _enrichment_rotation_start(now)
        rotation = AUTO_LEAGUES[rotation_start:] + AUTO_LEAGUES[:rotation_start]
        for league in rotation:
            if league in chosen:
                return [chosen[league]]
        return []


def _enrichment_refresh_interval(section: str, kickoff_utc: datetime, now: datetime | None = None) -> timedelta:
    """Use staged refresh intervals without repeatedly spending trial API calls."""
    observed = now or datetime.now(timezone.utc)
    kickoff = kickoff_utc
    if kickoff.tzinfo is None:
        kickoff = kickoff.replace(tzinfo=timezone.utc)
    hours_to_kickoff = max(0.0, (kickoff.astimezone(timezone.utc) - observed.astimezone(timezone.utc)).total_seconds() / 3600.0)
    if section == "season_missing_players":
        return timedelta(hours=6)
    if section == "event_lineups":
        if hours_to_kickoff <= 1:
            return timedelta(minutes=30)
        if hours_to_kickoff <= 6:
            return timedelta(hours=1)
        return timedelta(hours=6)
    if section == "prematch_odds":
        if hours_to_kickoff <= 1:
            return timedelta(minutes=30)
        if hours_to_kickoff <= 6:
            return timedelta(hours=1)
        if hours_to_kickoff <= 24:
            return timedelta(hours=6)
        return timedelta(hours=24)
    raise ValueError(f"Unsupported enrichment section: {section}")


def _latest_enrichment_snapshot_at(match_id: int, section: str) -> datetime | None:
    source = f"sportradar:{section}"
    with SessionLocal() as db:
        row = db.scalar(
            select(DataSnapshot)
            .where(DataSnapshot.match_id == match_id, DataSnapshot.source == source)
            .order_by(DataSnapshot.captured_at.desc())
            .limit(1)
        )
        return row.captured_at if row is not None else None


def _enrichment_refresh_due(match_id: int, section: str, kickoff_utc: datetime, now: datetime | None = None) -> tuple[bool, datetime | None, timedelta]:
    observed = now or datetime.now(timezone.utc)
    interval = _enrichment_refresh_interval(section, kickoff_utc, observed)
    last_capture = _latest_enrichment_snapshot_at(match_id, section)
    if last_capture is None:
        return True, None, interval
    if last_capture.tzinfo is None:
        last_capture = last_capture.replace(tzinfo=timezone.utc)
    age = observed.astimezone(timezone.utc) - last_capture.astimezone(timezone.utc)
    return age >= interval, last_capture, interval


def _scope_missing_players_to_fixture(data: dict[str, Any], fixture: dict[str, Any]) -> dict[str, Any]:
    """Keep only missing-player entries whose team names exactly match this fixture."""
    raw_entries = data.get("missing_players")
    expected = {
        " ".join(str(fixture.get(side) or "").casefold().split())
        for side in ("home_team", "away_team")
    }
    expected.discard("")
    if not isinstance(raw_entries, list):
        return {
            **data,
            "scope_status": "provider_team_list_missing",
            "fixture_teams": sorted(expected),
            "matched_fixture_teams": [],
            "missing_players": [],
            "provider_raw_missing_players": raw_entries,
            "record_count": 0,
            "player_count": 0,
        }

    filtered = [
        item for item in raw_entries
        if isinstance(item, dict)
        and " ".join(str(item.get("name") or "").casefold().split()) in expected
    ]
    matched = sorted({
        " ".join(str(item.get("name") or "").casefold().split())
        for item in filtered
    })
    return {
        **data,
        "missing_players": filtered,
        "provider_raw_missing_players": raw_entries,
        "scope_status": "fixture_team_records_found" if filtered else "no_fixture_team_records_returned",
        "fixture_teams": sorted(expected),
        "matched_fixture_teams": matched,
        "record_count": len(filtered),
        "player_count": sum(
            len(item.get("players") or []) for item in filtered
            if isinstance(item.get("players"), list)
        ),
    }


@router.post("/v1/providers/sportradar/enrichment/run")
async def run_upcoming_match_enrichment(x_collection_token: str | None = Header(default=None)):
    """Quota-bounded injury/lineup enrichment: one rotating fixture per six-hour slot."""
    expected_token = settings.fap_collection_token or settings.sportradar_test_token
    if not expected_token:
        raise HTTPException(status_code=503, detail={"status": "not_configured", "message": "SPORTRADAR_TEST_TOKEN is not configured."})
    if not x_collection_token or not secrets.compare_digest(x_collection_token, expected_token):
        raise HTTPException(status_code=401, detail={"status": "unauthorized"})
    if not settings.sportradar_api_key:
        raise HTTPException(status_code=503, detail={"status": "not_configured", "message": "SPORTRADAR_API_KEY is not configured."})
    if _collection_lock.locked():
        raise HTTPException(status_code=409, detail={"status": "collection_already_running"})

    fixtures = await asyncio.to_thread(_upcoming_enrichment_matches)
    if not fixtures:
        return {
            "status": "no_upcoming_fixtures",
            "fixtures_selected": 0,
            "fixtures_enriched": 0,
            "snapshots_created": 0,
            "results": [],
            "note": "No verified adult fixture in the next 48 hours; no provider requests were made.",
        }

    client = SportradarClient()
    results: list[dict[str, Any]] = []
    snapshots_created = fixtures_enriched = 0
    async with _collection_lock:
        _state.update({
            "status": "match_enrichment_running",
            "started_at": _now(),
            "updated_at": _now(),
            "current": None,
            "last_error": None,
        })
        for fixture in fixtures:
            league = fixture["league_key"]
            match_id = fixture["match_id"]
            sport_event_id = fixture["sport_event_id"]
            target = TARGETS[league]
            sections: dict[str, Any] = {}
            # Odds are collected by the separate 30-minute, quota-capped odds
            # workflow. Keep this job to two independent team-availability feeds.
            for section, call in (
                ("season_missing_players", lambda target=target: client.fetch_season_missing_players(target["season_id"])),
                ("event_lineups", lambda event_id=sport_event_id: client.fetch_event_lineups(event_id)),
            ):
                due, last_capture, interval = await asyncio.to_thread(
                    _enrichment_refresh_due, match_id, section, datetime.fromisoformat(fixture["kickoff_utc"].replace("Z", "+00:00"))
                )
                if not due:
                    sections[section] = {
                        "status": "skipped_fresh",
                        "last_snapshot_at": last_capture.isoformat() if last_capture else None,
                        "next_refresh_after_seconds": max(0, int(interval.total_seconds())),
                    }
                    continue
                data = await _invoke(league, f"scheduled_enrichment_{section}", call)
                if isinstance(data, dict) and data.get("status") == "accessible":
                    if section == "season_missing_players":
                        data = _scope_missing_players_to_fixture(data, fixture)
                    usable = (
                        data.get("scope_status") == "fixture_team_records_found"
                        if section == "season_missing_players"
                        else bool(data.get("lineups")) and data.get("lineups_confirmed") is True
                    )
                    try:
                        snapshot_id = await asyncio.to_thread(
                            _persist_match_enrichment, match_id, f"sportradar:{section}", data
                        )
                        snapshots_created += 1
                        sections[section] = {
                            "status": "accessible",
                            "usable": usable,
                            "scope_status": data.get("scope_status"),
                            "matched_fixture_teams": data.get("matched_fixture_teams"),
                            "player_count": data.get("player_count"),
                            "snapshot_id": snapshot_id,
                            "record_count": data.get("record_count"),
                            "market_count": data.get("market_count"),
                            "lineups_confirmed": data.get("lineups_confirmed"),
                            "generated_at": data.get("generated_at"),
                        }
                    except Exception as exc:
                        logger.exception("scheduled_enrichment_persist_failed match_id=%s section=%s", match_id, section)
                        sections[section] = {"status": "persist_failed", "reason": type(exc).__name__}
                else:
                    last = _state.get("results", [])[-1] if _state.get("results") else {}
                    sections[section] = {"status": last.get("status", "unavailable"), "detail": last.get("data")}
            if any(v.get("usable") is True for v in sections.values()):
                fixtures_enriched += 1
            results.append({**fixture, "sections": sections})
        _state.update({"status": "completed", "current": None, "updated_at": _now()})
    return {
        "status": "completed",
        "fixtures_selected": len(fixtures),
        "fixtures_enriched": fixtures_enriched,
        "snapshots_created": snapshots_created,
        "results": results,
        "provider_request_budget": "At most 2 provider requests per run; one rotating league fixture is selected per six-hour UTC slot. Odds are handled by the separate capped odds workflow.",
        "prediction_scope": "Enrichment snapshots are audit-only until a separate validation gate and model feature integration are implemented.",
    }



def _classify_odds_response(data: Any) -> dict[str, Any]:
    """Classify transport success separately from usable 1X2 market coverage."""
    if not isinstance(data, dict) or data.get("status") != "accessible":
        return {"market_status": "request_unavailable", "market_count": 0, "one_x_two_status": "unavailable", "bookmaker_count": 0}
    market_status = data.get("market_status")
    market_count = data.get("market_count")
    try:
        market_count = max(0, int(market_count))
    except (TypeError, ValueError):
        market_count = 0
    consensus = data.get("odds_consensus_1x2")
    consensus = consensus if isinstance(consensus, dict) else {}
    bookmaker_count = consensus.get("bookmaker_count")
    try:
        bookmaker_count = max(0, int(bookmaker_count))
    except (TypeError, ValueError):
        bookmaker_count = 0
    if market_status == "no_markets_field":
        normalized_status = "no_markets_field"
    elif market_status == "available" and market_count == 0:
        normalized_status = "empty_markets"
    elif market_count > 0 and consensus.get("status") == "calculated" and bookmaker_count > 0:
        normalized_status = "usable_1x2"
    elif market_count > 0:
        normalized_status = "markets_without_complete_1x2"
    else:
        normalized_status = "coverage_unknown"
    return {
        "market_status": normalized_status,
        "market_count": market_count,
        "one_x_two_status": consensus.get("status", "unavailable"),
        "bookmaker_count": bookmaker_count,
        "response_keys": data.get("response_keys") if isinstance(data.get("response_keys"), list) else [],
    }


def _classify_odds_competition_coverage(
    competitions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Map Odds Comparison coverage flags to configured adult leagues by exact competition URN."""
    configured_by_id = {
        target["competition_id"]: league_key
        for league_key, target in TARGETS.items()
    }
    observed: dict[str, dict[str, Any]] = {}
    for item in competitions if isinstance(competitions, list) else []:
        if not isinstance(item, dict):
            continue
        competition_id = item.get("id")
        if isinstance(competition_id, str) and competition_id in configured_by_id:
            observed[competition_id] = item

    leagues = {}
    for competition_id, league_key in configured_by_id.items():
        item = observed.get(competition_id)
        if item is None:
            leagues[league_key] = {
                "competition_id": competition_id,
                "coverage_status": "not_listed",
                "markets": None,
            }
            continue
        gender = str(item.get("gender") or "").strip().lower()
        if gender not in {"men", "male"}:
            leagues[league_key] = {
                "competition_id": competition_id,
                "coverage_status": "gender_unconfirmed_or_not_mens",
                "markets": item.get("markets") if isinstance(item.get("markets"), bool) else None,
                "observed_gender": item.get("gender"),
            }
            continue
        markets = item.get("markets")
        if not isinstance(markets, bool):
            status = "markets_flag_missing"
            markets_value = None
        else:
            status = "covered" if markets else "not_covered"
            markets_value = markets
        leagues[league_key] = {
            "competition_id": competition_id,
            "coverage_status": status,
            "markets": markets_value,
            "observed_gender": item.get("gender"),
            "competition_name": item.get("name"),
        }

    return {
        "league_count": len(leagues),
        "covered_leagues": sorted(k for k, v in leagues.items() if v["coverage_status"] == "covered"),
        "not_covered_leagues": sorted(k for k, v in leagues.items() if v["coverage_status"] == "not_covered"),
        "unconfirmed_leagues": sorted(k for k, v in leagues.items() if v["coverage_status"] not in {"covered", "not_covered"}),
        "leagues": leagues,
        "match_policy": "exact configured competition_id; require explicit men/male gender; missing flags remain unknown",
    }


def _filter_odds_schedule_to_adult_competitions(
    odds_events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Keep only explicitly verified adult events from the seven configured leagues."""
    configured_ids = {
        target["competition_id"]
        for target in TARGETS.values()
    }
    eligible = []
    excluded = []
    unconfirmed = []
    adult_labels = {"senior", "adult", "men", "male", "first team"}
    youth_markers = ("youth", "junior", "academy")

    def _is_youth_age_group(value: str) -> bool:
        return any(marker in value for marker in youth_markers) or bool(
            re.search(r"\b(?:u\s*-?\s*\d{1,2}|under\s*-?\s*\d{1,2})\b", value)
        )

    for event in odds_events if isinstance(odds_events, list) else []:
        if not isinstance(event, dict):
            continue
        competition_id = event.get("competition_id")
        event_id = event.get("sport_event_id")
        if not isinstance(competition_id, str) or competition_id not in configured_ids:
            excluded.append({
                "sport_event_id": event_id,
                "reason": "competition_not_in_configured_adult_leagues",
            })
            continue

        competitors = event.get("competitors")
        if not isinstance(competitors, list) or len(competitors) != 2 or not all(
            isinstance(item, dict) for item in competitors
        ):
            unconfirmed.append({
                "sport_event_id": event_id,
                "reason": "competitor_identity_or_age_group_missing",
            })
            continue

        age_groups = [
            str(item.get("age_group") or "").strip().lower()
            for item in competitors
        ]
        if any(_is_youth_age_group(value) for value in age_groups):
            excluded.append({
                "sport_event_id": event_id,
                "reason": "youth_age_group",
                "age_groups": age_groups,
            })
            continue

        if any(value not in adult_labels for value in age_groups):
            unconfirmed.append({
                "sport_event_id": event_id,
                "reason": "adult_age_group_not_confirmed_for_both_competitors",
                "age_groups": age_groups,
            })
            continue

        genders = [str(item.get("gender") or "").strip().lower() for item in competitors]
        if any(value not in {"men", "male"} for value in genders):
            unconfirmed.append({
                "sport_event_id": event_id,
                "reason": "mens_gender_not_confirmed_for_both_competitors",
                "genders": genders,
            })
            continue

        eligible.append(event)

    return {
        "eligible_count": len(eligible),
        "excluded_count": len(excluded),
        "unconfirmed_count": len(unconfirmed),
        "eligible_events": eligible,
        "excluded_events": excluded,
        "unconfirmed_events": unconfirmed,
        "eligibility_policy": "exact seven-league competition ID; both competitors must explicitly confirm adult age group and men's gender; youth excluded; missing or unknown identity held out",
    }


def _match_odds_schedule_events(
    fixtures: list[dict[str, Any]],
    odds_events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Join the local adult-fixture slate to the Odds Comparison slate by exact SR event ID only.

    Local fixtures are already constrained to verified adult competitions. Do not
    fall back to team names or kickoff proximity: ambiguous joins can attach another
    competition, age group, or event's market prices to the wrong match.
    """
    schedule_by_id: dict[str, dict[str, Any]] = {}
    for event in odds_events if isinstance(odds_events, list) else []:
        if not isinstance(event, dict):
            continue
        event_id = event.get("sport_event_id")
        if (
            isinstance(event_id, str)
            and event_id.startswith("sr:sport_event:")
            and event_id.removeprefix("sr:sport_event:").isdigit()
        ):
            schedule_by_id[event_id] = event

    matched = []
    unmatched_fixture_ids = []
    for fixture in fixtures if isinstance(fixtures, list) else []:
        if not isinstance(fixture, dict):
            continue
        event_id = fixture.get("sport_event_id")
        if isinstance(event_id, str) and event_id in schedule_by_id:
            matched.append({
                **fixture,
                "odds_schedule_event": schedule_by_id[event_id],
                "odds_schedule_match_method": "exact_sport_event_id",
            })
        else:
            unmatched_fixture_ids.append(event_id)

    return {
        "matched_count": len(matched),
        "unmatched_fixture_count": len(unmatched_fixture_ids),
        "schedule_event_count": len(schedule_by_id),
        "matched_fixtures": matched,
        "unmatched_fixture_event_ids": unmatched_fixture_ids,
        "join_policy": "exact_sport_event_id_only; no team-name or kickoff-time fallback",
    }


def _odds_collection_stage(kickoff_utc: datetime, now: datetime | None = None) -> tuple[str, timedelta, float]:
    """Return a kickoff-relative odds collection stage and its refresh cadence."""
    observed = now or datetime.now(timezone.utc)
    kickoff = kickoff_utc if kickoff_utc.tzinfo else kickoff_utc.replace(tzinfo=timezone.utc)
    hours = max(0.0, (kickoff.astimezone(timezone.utc) - observed.astimezone(timezone.utc)).total_seconds() / 3600.0)
    if hours > 24:
        return "opening_to_24h", timedelta(hours=24), hours
    if hours > 6:
        return "24h_to_6h", timedelta(hours=6), hours
    if hours > 1:
        return "6h_to_1h", timedelta(hours=1), hours
    return "last_hour", timedelta(minutes=30), hours


def _upcoming_odds_matches(hours: int = ODDS_LOOKAHEAD_HOURS) -> list[dict[str, Any]]:
    """Read all verified adult fixtures in the lookahead window; no provider request is made here."""
    now = datetime.now(timezone.utc)
    until = now + timedelta(hours=hours)
    with SessionLocal() as db:
        rows = db.scalars(
            select(Match)
            .where(
                Match.is_adult_competition.is_(True),
                Match.league_key.in_(AUTO_LEAGUES),
                Match.status.in_(["scheduled", "not_started"]),
                Match.kickoff_utc.is_not(None),
                Match.kickoff_utc >= now,
                Match.kickoff_utc <= until,
                Match.provider_match_id.is_not(None),
            )
            .order_by(Match.kickoff_utc.asc(), Match.id.asc())
        ).all()
    return [{
        "match_id": row.id,
        "league_key": row.league_key,
        "sport_event_id": row.provider_match_id,
        "home_team": row.home_team,
        "away_team": row.away_team,
        "kickoff_utc": _as_utc(row.kickoff_utc).isoformat(),
    } for row in rows if str(row.provider_match_id).startswith("sr:sport_event:")]


def _odds_rolling_usage() -> int:
    """Count Odds Comparison calls in the same rolling window as the provider quota ledger."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=30)
    with SessionLocal() as db:
        return int(db.query(ProviderRequestUsage).filter(
            ProviderRequestUsage.provider == "sportradar",
            ProviderRequestUsage.endpoint.like("oddscomparison-prematch/%"),
            ProviderRequestUsage.requested_at >= cutoff,
        ).count())


def _odds_snapshot_due(match_id: int, kickoff_utc: datetime, now: datetime | None = None) -> tuple[bool, datetime | None, timedelta, str, float]:
    """Refresh immediately on stage transitions, otherwise follow 24h/6h/1h/30m cadence."""
    observed = now or datetime.now(timezone.utc)
    stage, interval, hours = _odds_collection_stage(kickoff_utc, observed)
    with SessionLocal() as db:
        latest = db.scalar(
            select(DataSnapshot)
            .where(DataSnapshot.match_id == match_id, DataSnapshot.source == "sportradar:prematch_odds")
            .order_by(DataSnapshot.captured_at.desc(), DataSnapshot.id.desc())
            .limit(1)
        )
    if latest is None:
        return True, None, interval, stage, hours
    captured = _as_utc(latest.captured_at)
    payload = latest.payload if isinstance(latest.payload, dict) else {}
    audit = payload.get("odds_collection_audit") if isinstance(payload.get("odds_collection_audit"), dict) else {}
    previous_stage = audit.get("stage")
    age = observed.astimezone(timezone.utc) - captured
    due = previous_stage != stage or age >= interval
    return due, captured, interval, stage, hours


@router.post("/v1/providers/sportradar/odds-collection/run")
async def run_scheduled_odds_collection(x_collection_token: str | None = Header(default=None)):
    """Collect only prematch odds for due fixtures; preserve quota for other verified data feeds."""
    expected_token = settings.fap_collection_token or settings.sportradar_test_token
    if not expected_token:
        raise HTTPException(status_code=503, detail={"status": "not_configured"})
    if not x_collection_token or not secrets.compare_digest(x_collection_token, expected_token):
        raise HTTPException(status_code=401, detail={"status": "unauthorized"})
    if not settings.sportradar_api_key:
        raise HTTPException(status_code=503, detail={"status": "not_configured"})
    if _collection_lock.locked():
        raise HTTPException(status_code=409, detail={"status": "collection_already_running"})

    fixtures = await asyncio.to_thread(_upcoming_odds_matches)
    if not fixtures:
        return {"status": "no_upcoming_fixtures", "fixtures_considered": 0, "odds_requests": 0, "snapshots_created": 0}
    now = datetime.now(timezone.utc)
    due_fixtures = []
    skipped_fresh = 0
    for fixture in fixtures:
        kickoff = datetime.fromisoformat(fixture["kickoff_utc"].replace("Z", "+00:00"))
        due, last_capture, interval, stage, hours = await asyncio.to_thread(
            _odds_snapshot_due, fixture["match_id"], kickoff, now
        )
        if due:
            due_fixtures.append({**fixture, "stage": stage, "hours_to_kickoff": round(hours, 3), "interval": interval})
        else:
            skipped_fresh += 1

    if not due_fixtures:
        return {
            "status": "nothing_due",
            "fixtures_considered": len(fixtures),
            "fixtures_due": 0,
            "fixtures_skipped_fresh": skipped_fresh,
            "odds_requests": 0,
            "snapshots_created": 0,
        }

    results: list[dict[str, Any]] = []
    snapshots_created = odds_requests = 0
    quota_used = await asyncio.to_thread(_odds_rolling_usage)
    if quota_used >= ODDS_ROLLING_SOFT_CAP:
        return {
            "status": "odds_soft_quota_cap",
            "fixtures_considered": len(fixtures),
            "fixtures_due": len(due_fixtures),
            "odds_requests": 0,
            "snapshots_created": 0,
            "odds_calls_rolling_30d": quota_used,
            "odds_soft_cap": ODDS_ROLLING_SOFT_CAP,
            "note": "Odds collection paused to preserve Sportradar quota for core feeds and recovery.",
        }

    async with _collection_lock:
        _state.update({"status": "odds_collection_running", "started_at": _now(), "updated_at": _now(), "current": None})
        client = SportradarClient()
        for fixture in due_fixtures:
            if odds_requests >= MAX_ODDS_REQUESTS_PER_RUN:
                break
            quota_used = await asyncio.to_thread(_odds_rolling_usage)
            if quota_used >= ODDS_ROLLING_SOFT_CAP:
                break
            data = await _invoke(
                fixture["league_key"],
                "scheduled_odds_only",
                lambda event_id=fixture["sport_event_id"]: client.fetch_prematch_odds(event_id),
            )
            odds_requests += 1
            coverage = _classify_odds_response(data)
            logger.info(
                "odds_collection_fixture_result match_id=%s league=%s sport_event_id=%s "
                "request_status=%s market_status=%s market_count=%s one_x_two_status=%s bookmaker_count=%s",
                fixture["match_id"], fixture["league_key"], fixture["sport_event_id"],
                data.get("status") if isinstance(data, dict) else "unavailable",
                coverage["market_status"], coverage["market_count"],
                coverage["one_x_two_status"], coverage["bookmaker_count"],
            )
            if isinstance(data, dict) and data.get("status") == "accessible":
                audit = {
                    "stage": fixture["stage"],
                    **coverage,
                    "hours_to_kickoff_at_capture": fixture["hours_to_kickoff"],
                    "scheduled_interval_minutes": int(fixture["interval"].total_seconds() / 60),
                    "captured_at": _now(),
                    "model_input": False,
                    "policy": "market is an independent reference; no model override or fixed blend weight",
                }
                payload = {**data, "odds_collection_audit": audit}
                try:
                    snapshot_id = await asyncio.to_thread(
                        _persist_match_enrichment, fixture["match_id"], "sportradar:prematch_odds", payload
                    )
                    snapshots_created += 1
                    results.append({
                        **fixture,
                        "status": "snapshot_saved",
                        "snapshot_id": snapshot_id,
                        "market_count": data.get("market_count"),
                        "market_status": coverage["market_status"],
                        "one_x_two_status": coverage["one_x_two_status"],
                        "bookmaker_count": coverage["bookmaker_count"],
                        "odds_consensus_1x2": data.get("odds_consensus_1x2"),
                    })
                except Exception as exc:
                    logger.exception("odds_snapshot_persist_failed match_id=%s", fixture["match_id"])
                    results.append({**fixture, "status": "persist_failed", "reason": type(exc).__name__})
            else:
                last = _state.get("results", [])[-1] if _state.get("results") else {}
                results.append({**fixture, "status": last.get("status", "unavailable"), "detail": last.get("data")})
        _state.update({"status": "completed", "current": None, "updated_at": _now()})

    return {
        "status": "completed",
        "fixtures_considered": len(fixtures),
        "fixtures_due": len(due_fixtures),
        "fixtures_skipped_fresh": skipped_fresh,
        "odds_requests": odds_requests,
        "snapshots_created": snapshots_created,
        "odds_calls_rolling_30d": await asyncio.to_thread(_odds_rolling_usage),
        "odds_soft_cap": ODDS_ROLLING_SOFT_CAP,
        "max_requests_per_run": MAX_ODDS_REQUESTS_PER_RUN,
        "results": results,
        "prediction_scope": "odds are archived as a separate audit-only market reference; model probabilities remain independent until walk-forward validation proves a fusion gain",
    }


@router.get("/v1/matches/{match_id}/data-enrichment")
async def get_match_data_enrichment(match_id: int):
    """Expose the latest separately tagged provider snapshots for the prediction page."""
    with SessionLocal() as db:
        match = db.get(Match, match_id)
        if match is None:
            raise HTTPException(status_code=404, detail={"status": "match_not_found"})
        rows = db.scalars(
            select(DataSnapshot)
            .where(DataSnapshot.match_id == match_id, DataSnapshot.source.like("sportradar:%"))
            .order_by(DataSnapshot.captured_at.desc())
        ).all()
        latest: dict[str, Any] = {}
        for row in rows:
            latest.setdefault(row.source, {
                "snapshot_id": row.id,
                "source_status": row.source_status,
                "captured_at": row.captured_at.isoformat(),
                "payload": row.payload,
                "notes": row.notes,
            })
        return {
            "match_id": match.id,
            "sport_event_id": match.provider_match_id,
            "league_key": match.league_key,
            "home_team": match.home_team,
            "away_team": match.away_team,
            "feeds": latest,
        }


_collection_lock = asyncio.Lock()


@router.post("/v1/providers/sportradar/auto-check/run")
async def run_one_shot_collection(x_collection_token: str | None = Header(default=None)):
    """Run one authenticated, bounded collection pass inside the existing web service."""
    expected_token = settings.fap_collection_token or settings.sportradar_test_token
    if not expected_token:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured",
            "message": "SPORTRADAR_TEST_TOKEN is not configured on the service.",
        })
    if not x_collection_token or not secrets.compare_digest(x_collection_token, expected_token):
        raise HTTPException(status_code=401, detail={"status": "unauthorized"})
    if not settings.sportradar_api_key:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured",
            "message": "SPORTRADAR_API_KEY is not configured on the service.",
        })
    if _collection_lock.locked():
        raise HTTPException(status_code=409, detail={"status": "collection_already_running"})

    async with _collection_lock:
        _state.update({
            "status": "running",
            "enabled": True,
            "completed": 0,
            "total": len(AUTO_LEAGUES),
            "current": None,
            "results": [],
            "historical_results": [],
            "started_at": _now(),
            "updated_at": _now(),
            "next_run_at": None,
            "last_error": None,
        })
        failures = []
        leagues_processed = 0
        for league in AUTO_LEAGUES:
            try:
                ok = await _run_league(league)
                if not ok:
                    failures.append({"league": league, "reason": "provider_entitlement_or_authentication"})
                    break
                leagues_processed += 1
            except Exception as exc:
                logging.exception("one_shot_collection_failed league=%s", league)
                failures.append({"league": league, "reason": type(exc).__name__})
                break
        failed_checks = [
            {
                "league": item.get("league_key"),
                "check": item.get("check"),
                "status": item.get("status"),
            }
            for item in _state.get("results", [])
            if item.get("status") not in {"accessible", "ok", "completed", "skipped"}
        ]
        collection_status = "completed" if not failures and not failed_checks else "partial_failure"
        _state.update({
            "status": collection_status,
            "current": None,
            "updated_at": _now(),
            "next_run_at": None,
            "last_error": failures or failed_checks or None,
        })
        upcoming_results = [
            item.get("data") or {}
            for item in _state.get("results", [])
            if item.get("check") == "upcoming_prediction"
        ]
        return {
            "status": _state["status"],
            "leagues_processed": leagues_processed,
            "leagues_total": len(AUTO_LEAGUES),
            "historical_results_count": len(_state.get("historical_results", [])),
            "upcoming_fixtures_considered": sum(int(item.get("fixtures_considered", 0)) for item in upcoming_results),
            "baseline_snapshots_created": sum(int(item.get("baseline_snapshots_created", 0)) for item in upcoming_results),
            "model_runs_completed": sum(int(item.get("model_runs_completed", 0)) for item in upcoming_results),
            "model_runs_blocked": sum(int(item.get("model_runs_blocked", 0)) for item in upcoming_results),
            "failures": failures,
            "failed_checks": failed_checks,
            "started_at": _state.get("started_at"),
            "completed_at": _state.get("updated_at"),
            "note": "Imports history and up to three confirmed upcoming fixtures per league; generates limited 1X2 baseline snapshots and real ModelRuns only when verified recent form and league model gates pass. Lineups, injuries and odds remain unavailable in this workflow.",
        }
