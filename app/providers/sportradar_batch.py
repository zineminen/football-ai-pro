"""Server-started automatic Sportradar validation.

The runner executes one read-only request at a time with a conservative delay.
Its progress is in process memory: a Render restart restarts the cycle. No
browser tab, localStorage, paid worker, cron service, or database is required.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse

from app.config import settings
from app.providers.sportradar_checks import (
    TARGETS,
    teams_check,
    season_info_check,
)

router = APIRouter()
AUTO_LEAGUES = list(TARGETS)
AUTO_CHECKS = (("teams", teams_check), ("season_info", season_info_check))
REQUEST_GAP_SECONDS = 61
CYCLE_GAP_SECONDS = 24 * 60 * 60
MISSING_KEY_RETRY_SECONDS = 5 * 60

_state: dict[str, Any] = {
    "status": "starting",
    "enabled": True,
    "completed": 0,
    "total": len(AUTO_LEAGUES) * len(AUTO_CHECKS),
    "current": None,
    "results": [],
    "started_at": None,
    "updated_at": None,
    "next_run_at": None,
    "last_error": None,
}
_runner_task: asyncio.Task | None = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _record_result(league: str, check_name: str, status: str, data: Any = None) -> None:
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
            "total": len(AUTO_LEAGUES) * len(AUTO_CHECKS),
            "current": None,
            "results": [],
            "started_at": _now(),
            "updated_at": _now(),
            "last_error": None,
            "next_run_at": None,
        })

        stop_cycle = False
        for league in AUTO_LEAGUES:
            for check_name, check_fn in AUTO_CHECKS:
                _state["current"] = {"league_key": league, "check": check_name}
                _state["updated_at"] = _now()
                try:
                    result = await check_fn(league)
                    _record_result(league, check_name, result.get("status", "unknown"), result)
                except HTTPException as exc:
                    detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
                    category = detail.get("category")
                    if exc.status_code == 429:
                        wait_seconds = max(
                            REQUEST_GAP_SECONDS,
                            int(detail.get("retry_after_seconds") or 0),
                            300 if category == "rate_limit" else 0,
                        )
                        _state.update({
                            "status": "rate_limited_waiting",
                            "last_error": detail,
                            "updated_at": _now(),
                        })
                        await asyncio.sleep(wait_seconds)
                        # Retry the same check; it is not counted as completed.
                        try:
                            result = await check_fn(league)
                            _record_result(league, check_name, result.get("status", "unknown"), result)
                        except Exception as retry_exc:
                            _record_result(league, check_name, "failed", {
                                "error": type(retry_exc).__name__,
                                "message": str(retry_exc),
                            })
                    else:
                        _record_result(league, check_name, "failed", {
                            "http_status": exc.status_code,
                            **detail,
                        })
                        if category == "authentication_or_entitlement":
                            _state["last_error"] = detail
                            stop_cycle = True
                except Exception as exc:
                    _record_result(league, check_name, "failed", {
                        "error": type(exc).__name__,
                        "message": str(exc),
                    })
                if stop_cycle:
                    break
                if _state["completed"] < _state["total"]:
                    await asyncio.sleep(REQUEST_GAP_SECONDS)
            if stop_cycle:
                break

        _state.update({
            "status": "blocked_by_entitlement" if stop_cycle else "completed",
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
    """Start validation automatically when the API process starts."""
    global _runner_task
    if _runner_task is None or _runner_task.done():
        _runner_task = asyncio.create_task(_automatic_runner())


@router.get("/v1/providers/sportradar/auto-check/status")
async def automatic_validation_status():
    """Return the current automatic validation state without triggering a request."""
    return dict(_state)


@router.get("/v1/providers/sportradar/batch-check/page", response_class=HTMLResponse)
def automatic_validation_page():
    """Read-only monitor; validation itself runs on the server."""
    return """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Football AI Pro 自动验证</title>
<style>body{font:16px system-ui;max-width:850px;margin:24px auto;padding:0 16px;background:#101827;color:#edf2fa}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#1c293b;padding:14px;border-radius:9px}
small{color:#bdc8d8}</style></head><body><h1>Football AI Pro 3.10</h1>
<h2>服务端自动验证状态</h2>
<p>验证由服务器自动执行，无需点击启动、无需保持本页面打开。覆盖七个成年男子联赛的球队目录和赛季覆盖声明。</p>
<p><small>每次只发起一个只读请求，至少间隔65秒；完成一轮后每日复查。当前进度由运行中的服务进程保存；Render 重启或免费实例休眠后会重新启动验证，页面显示的是当前进程状态。</small></p>
<pre id="out">正在读取服务端状态…</pre>
<script>
const out=document.getElementById('out');
async function refresh(){
 try{
  const r=await fetch('/v1/providers/sportradar/auto-check/status',{cache:'no-store'});
  const data=await r.json();
  out.textContent=JSON.stringify(data,null,2);
 }catch(e){out.textContent='暂时无法读取服务端状态：'+e.message}
}
refresh();setInterval(refresh,15000);
</script></body></html>"""
