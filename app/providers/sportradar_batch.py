"""Server-side automatic Sportradar data-access validation.

One upstream request is issued at a time. State is process-local and resets
after a Render restart; this is a diagnostic runner, not durable ingestion.
"""
from __future__ import annotations

import asyncio
import logging
import secrets
import time
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from fastapi import APIRouter, HTTPException, Header
from fastapi.responses import HTMLResponse
from sqlalchemy import select

from app.config import settings
from app.database import SessionLocal
from app.models_history import HistoricalMatchRecord
from app.providers.sportradar_normalizer import normalize_sportradar_summary
from app.services.historical_repository import persist_historical_import
from app.services.league_model import train_league_model
from app.providers.sportradar import SportradarAPIError, SportradarClient
from app.providers.sportradar_checks import TARGETS, teams_check, season_info_check

router = APIRouter()
logger = logging.getLogger("football_ai_pro.auto_collection")
AUTO_LEAGUES = list(TARGETS)
REQUEST_GAP_SECONDS = 1.1  # Trial default is 1 QPS; keep a small safety margin.
CYCLE_GAP_SECONDS = 24 * 60 * 60  # Budget the default 1,000-call rolling 30-day trial quota.
MISSING_KEY_RETRY_SECONDS = 5 * 60
CHECKS_PER_LEAGUE = 1  # one schedule request; historical summaries are counted separately
MAX_HISTORY_PER_LEAGUE = 1000  # Import every completed fixture with a score in the schedule response.
MAX_SUMMARY_FALLBACK_PER_LEAGUE = 2  # Cap extra per-event summary requests per league and daily pass.
_last_upstream_request_at = 0.0
_season_catalogs: dict[str, list[str]] = {}
_season_cursors: dict[str, int] = {league: 0 for league in AUTO_LEAGUES}
_pinned_seasons: dict[str, str] = {}  # Keep draining a partially processed page before rotating seasons.

_state: dict[str, Any] = {
    "status": "starting",
    "enabled": True,
    "completed": 0,
    "total": len(AUTO_LEAGUES) * (2 + MAX_SUMMARY_FALLBACK_PER_LEAGUE),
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
    global _last_upstream_request_at
    _state["current"] = {"league_key": league, "check": check_name}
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
        if detail.get("category") == "authentication_or_entitlement":
            _state["last_error"] = detail
        return None
    except SportradarAPIError as exc:
        data = {"category": exc.category, "upstream_status": exc.status_code, "message": str(exc)}
        _record(league, check_name, "failed", data)
        if exc.category == "authentication_or_entitlement":
            _state["last_error"] = data
        return None
    except Exception as exc:
        _record(league, check_name, "failed", {
            "error": type(exc).__name__,
            "message": str(exc),
        })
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


def _train_existing_league_history(league: str, trigger: str) -> dict[str, Any]:
    """Train from already-audited history even when this pass imports no new rows."""
    try:
        with SessionLocal() as db:
            training = train_league_model(db, league)
        print(
            f"historical_batch_training league={league} inserted=0 "
            f"trigger={trigger} training={training.get('status')} "
            f"verified_matches={training.get('verified_match_count', training.get('sample_count', 0))}",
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


async def _run_league(league: str) -> bool:
    """Backfill verified completed matches; skip repeated entitlement probes."""
    client = SportradarClient()
    if league not in _season_catalogs:
        catalog = await _invoke(
            league,
            "season_catalog",
            lambda: client.fetch_competition_seasons(TARGETS[league]["competition_id"]),
        )
        discovered = []
        if isinstance(catalog, dict):
            seasons = catalog.get("seasons") or []
            seasons = sorted(
                (item for item in seasons if isinstance(item, dict) and isinstance(item.get("id"), str)
                 and item["id"].startswith("sr:season:")),
                key=lambda item: str(item.get("start_date") or ""), reverse=True,
            )
            discovered = [item["id"] for item in seasons]
        current_id = TARGETS[league]["season_id"]
        if current_id not in discovered:
            discovered.insert(0, current_id)
        _season_catalogs[league] = discovered or [current_id]
        print(
            f"historical_season_catalog league={league} "
            f"seasons={len(_season_catalogs[league])} "
            f"ids={','.join(_season_catalogs[league])}",
            flush=True,
        )
    season_ids = _season_catalogs[league]
    pinned_season = _pinned_seasons.get(league)
    if pinned_season in season_ids:
        season_id = pinned_season
    else:
        season_index = _season_cursors[league] % len(season_ids)
        season_id = season_ids[season_index]
        _season_cursors[league] = (_season_cursors[league] + 1) % len(season_ids)
    _pinned_seasons[league] = season_id
    offset_key = (league, season_id)
    page_start = _schedule_offsets.get(offset_key, 0)
    schedule = await _invoke(
        league,
        "schedule_sample",
        lambda: client.fetch_season_schedule(season_id, limit=1000, start=page_start),
    )
    if schedule is None:
        await _skip(league, "historical_summary_sample", "Schedule feed did not return a usable sample.")
        return True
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
        _pinned_seasons.pop(league, None)
        _train_existing_league_history(league, "empty_schedule_page")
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
        _pinned_seasons.pop(league, None)
        _train_existing_league_history(league, "page_without_completed_matches")
        await _skip(league, "historical_summary_sample", "No completed match on this schedule page; advancing pagination offset.")
        return True

    already_imported = _already_imported_event_ids(league)
    unimported = [
        item for item in reversed(completed)
        if item["sport_event_id"] not in already_imported
    ]
    pending = unimported[:MAX_HISTORY_PER_LEAGUE]

    if not pending:
        _schedule_offsets[offset_key] = page_start + returned_count
        _pinned_seasons.pop(league, None)
        _train_existing_league_history(league, "page_already_audited")
        await _skip(league, "historical_summary_sample", "All completed matches on this schedule page are audited; advancing pagination offset.")
        return True

    _state["current"] = {"league_key": league, "check": "historical_summary_sample", "schedule_start": page_start, "schedule_returned": returned_count}
    page_complete = True
    summary_fallback_count = 0
    batch_inserted = 0
    for index, sample in enumerate(pending):
        event_id = sample["sport_event_id"]
        if isinstance(sample.get("home_score"), int) and isinstance(sample.get("away_score"), int):
            evidence_payload = {
                "generated_at": schedule.get("generated_at"),
                "sport_event": {
                    "id": event_id,
                    "start_time": sample.get("start_time"),
                    "competitors": sample.get("competitors", []),
                },
                "sport_event_status": {
                    "status": sample.get("status"),
                    "home_score": sample.get("home_score"),
                    "away_score": sample.get("away_score"),
                },
            }
            evidence_source = "official_season_schedule_with_final_score"
        else:
            if summary_fallback_count >= MAX_SUMMARY_FALLBACK_PER_LEAGUE:
                page_complete = False
                break
            summary_fallback_count += 1
            summary = await _invoke(
                league,
                "historical_summary_sample",
                lambda event_id=event_id: client._get_json(f"sport_events/{event_id}/summary"),
            )
            if summary is None:
                page_complete = False
                _state["historical_results"].append({
                    "league_key": league, "event_id": event_id, "status": "fetch_failed",
                })
                if _state["last_error"] and _state["last_error"].get("category") == "authentication_or_entitlement":
                    return False
                continue
            evidence_payload = summary
            evidence_source = "official_event_summary"

        try:
            ingestion = _persist_history(league, event_id, evidence_payload)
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
        with SessionLocal() as db:
            training = train_league_model(db, league)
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
            for _ in range(season_passes.get(league, 1)):
                can_continue = await _run_league(league)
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


_collection_lock = asyncio.Lock()


@router.post("/v1/providers/sportradar/auto-check/run")
async def run_one_shot_collection(x_collection_token: str | None = Header(default=None)):
    """Run one authenticated, bounded collection pass inside the existing web service."""
    expected_token = settings.sportradar_test_token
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
        return {
            "status": _state["status"],
            "leagues_processed": leagues_processed,
            "leagues_total": len(AUTO_LEAGUES),
            "historical_results_count": len(_state.get("historical_results", [])),
            "failures": failures,
            "failed_checks": failed_checks,
            "started_at": _state.get("started_at"),
            "completed_at": _state.get("updated_at"),
            "note": "Collection and history training only; this does not create match snapshots or a prediction ModelRun.",
        }
