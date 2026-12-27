"""Server-side automatic Sportradar data-access validation.

One upstream request is issued at a time. State is process-local and resets
after a Render restart; this is a diagnostic runner, not durable ingestion.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from fastapi import APIRouter, HTTPException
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
REQUEST_GAP_SECONDS = 61
CYCLE_GAP_SECONDS = 24 * 60 * 60
MISSING_KEY_RETRY_SECONDS = 5 * 60
CHECKS_PER_LEAGUE = 5
MAX_HISTORY_PER_LEAGUE = 5

_state: dict[str, Any] = {
    "status": "starting",
    "enabled": True,
    "completed": 0,
    "total": len(AUTO_LEAGUES) * (CHECKS_PER_LEAGUE + MAX_HISTORY_PER_LEAGUE - 1),
    "current": None,
    "results": [],
    "historical_results": [],
    "started_at": None,
    "updated_at": None,
    "next_run_at": None,
    "last_error": None,
}
_runner_task: asyncio.Task | None = None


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
    _state["current"] = {"league_key": league, "check": check_name}
    _state["updated_at"] = _now()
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


def _persist_and_train(league: str, event_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Persist an evidence-validated match audit row and train only if thresholds pass."""
    normalized = normalize_sportradar_summary(league, payload)
    normalized_id = (normalized.get("record") or {}).get("provider_match_id")
    if normalized_id != event_id:
        normalized["status"] = "quarantined"
        normalized.setdefault("reasons", []).append("summary_event_id_mismatch")
    with SessionLocal() as db:
        persistence = persist_historical_import(db, [normalized])
        training = train_league_model(db, league)
    print(
        f"historical_ingestion league={league} event={event_id} "
        f"validation={normalized.get('status')} "
        f"inserted={persistence.get('inserted', 0)} "
        f"duplicates={persistence.get('already_present', 0)} "
        f"training={training.get('status')}",
        flush=True,
    )
    return {
        "event_id": event_id,
        "normalization_status": normalized.get("status"),
        "quarantine_reasons": normalized.get("reasons", []),
        "persistence": persistence,
        "training": training,
    }


async def _run_league(league: str) -> bool:
    """Run five checks for a league; return False on key/entitlement rejection."""
    teams = await _invoke(league, "teams", lambda: teams_check(league))
    if _state["last_error"] and _state["last_error"].get("category") == "authentication_or_entitlement":
        return False
    await asyncio.sleep(REQUEST_GAP_SECONDS)

    await _invoke(league, "season_info", lambda: season_info_check(league))
    if _state["last_error"] and _state["last_error"].get("category") == "authentication_or_entitlement":
        return False
    await asyncio.sleep(REQUEST_GAP_SECONDS)

    client = SportradarClient()
    season_id = TARGETS[league]["season_id"]
    schedule = await _invoke(
        league,
        "schedule_sample",
        lambda: client.fetch_season_schedule(season_id, limit=1000),
    )
    if schedule is None:
        await _skip(league, "match_summary_sample", "Schedule feed did not return a usable sample.")
        await _skip(league, "lineups_sample", "No verified completed match was available.")
        return True

    completed = [
        item for item in schedule.get("matches", [])
        if isinstance(item, dict)
        and str(item.get("status") or "").lower() in {"closed", "ended", "finished"}
        and isinstance(item.get("sport_event_id"), str)
        and item["sport_event_id"].startswith("sr:sport_event:")
    ]
    if not completed:
        await _skip(league, "match_summary_sample", "No completed match in the returned schedule sample.")
        await _skip(league, "lineups_sample", "No completed match in the returned schedule sample.")
        return True

    already_imported = _already_imported_event_ids(league)
    pending = [
        item for item in reversed(completed)
        if item["sport_event_id"] not in already_imported
    ][:MAX_HISTORY_PER_LEAGUE]
    lineups_event_id = pending[0]["sport_event_id"] if pending else completed[-1]["sport_event_id"]

    for index, sample in enumerate(pending):
        event_id = sample["sport_event_id"]
        if index:
            await asyncio.sleep(REQUEST_GAP_SECONDS)
        check_name = "match_summary_sample" if index == 0 else "historical_summary_sample"
        summary = await _invoke(
            league,
            check_name,
            lambda event_id=event_id: client._get_json(f"sport_events/{event_id}/summary"),
        )
        if summary is None:
            _state["historical_results"].append({
                "league_key": league, "event_id": event_id, "status": "fetch_failed",
            })
            if _state["last_error"] and _state["last_error"].get("category") == "authentication_or_entitlement":
                return False
            continue

        stats = summary.get("statistics")
        try:
            ingestion = _persist_and_train(league, event_id, summary)
            history_status = ingestion["normalization_status"]
        except Exception as exc:
            ingestion = {"event_id": event_id, "error": type(exc).__name__}
            history_status = "persistence_failed"
        _state["historical_results"].append({
            "league_key": league, "event_id": event_id,
            "status": history_status, "result": ingestion,
        })
        _state["results"][-1]["data"] = {
            "sport_event_id": event_id,
            "schedule_status": sample.get("status"),
            "generated_at": summary.get("generated_at"),
            "statistics_present": isinstance(stats, dict),
            "statistics_top_level_fields": sorted(stats.keys()) if isinstance(stats, dict) else [],
            "top_level_fields": sorted(summary.keys()),
            "historical_ingestion": ingestion,
            "validation_scope": "official completed-match summary normalized, audited in PostgreSQL, and model retraining attempted only when evidence and sample thresholds pass",
        }

    if len(pending) < MAX_HISTORY_PER_LEAGUE:
        _state["historical_results"].append({
            "league_key": league,
            "status": "collection_window_exhausted",
            "new_events_found": len(pending),
        })

    await asyncio.sleep(REQUEST_GAP_SECONDS)
    lineups = await _invoke(
        league,
        "lineups_sample",
        lambda: client._get_json(f"sport_events/{lineups_event_id}/lineups"),
    )
    if lineups is not None:
        rows = lineups.get("lineups")
        rows = rows if isinstance(rows, list) else []
        player_count = sum(
            len(row.get("players", []))
            for row in rows if isinstance(row, dict) and isinstance(row.get("players"), list)
        )
        _state["results"][-1]["data"] = {
            "sport_event_id": lineups_event_id,
            "lineup_team_count": len(rows),
            "player_count": player_count,
            "generated_at": lineups.get("generated_at"),
            "top_level_fields": sorted(lineups.keys()),
            "validation_scope": "one completed match lineup feed; an empty lineup does not prove lineup coverage",
        }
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
            "total": len(AUTO_LEAGUES) * (CHECKS_PER_LEAGUE + MAX_HISTORY_PER_LEAGUE - 1),
            "current": None,
            "results": [],
            "historical_results": [],
            "started_at": _now(),
            "updated_at": _now(),
            "last_error": None,
            "next_run_at": None,
        })

        blocked = False
        for league_index, league in enumerate(AUTO_LEAGUES):
            can_continue = await _run_league(league)
            if not can_continue:
                blocked = True
                break
            if league_index < len(AUTO_LEAGUES) - 1:
                await asyncio.sleep(REQUEST_GAP_SECONDS)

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
<p>服务器自动检查七个联赛，并把官方已结束比赛摘要逐场规范化、写入PostgreSQL审计表；每个联赛每轮最多新增5场，达到门槛后才尝试独立训练。</p>
<p><small>上游请求至少间隔61秒；每轮完成后每日复查。已写入数据库的比赛ID会跳过，避免重复。免费实例休眠或重启会中断本轮，数据库中的历史记录仍保留。</small></p>
<pre id="out">正在读取服务端状态…</pre>
<script>
const out=document.getElementById('out');
async function refresh(){
 try{const r=await fetch('/v1/providers/sportradar/auto-check/status',{cache:'no-store'});out.textContent=JSON.stringify(await r.json(),null,2)}
 catch(e){out.textContent='暂时无法读取服务端状态：'+e.message}
}
refresh();setInterval(refresh,15000);
</script></body></html>"""
