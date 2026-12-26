"""Sequential batch validation for the six remaining adult men's leagues.

The job runs in-process to avoid provisioning paid Render resources. Progress is
volatile and is lost if the web service restarts during the run.
"""
import asyncio
import uuid
from copy import deepcopy

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import HTMLResponse

from app.config import settings
from app.providers.sportradar_checks import TARGETS, teams_check, season_info_check

router = APIRouter()
BATCH_LEAGUES = ["LALIGA", "SERIE_A", "BUNDESLIGA", "LIGUE_1", "J_LEAGUE", "A_LEAGUE_MEN"]
_job = {
    "job_id": None,
    "status": "idle",
    "total_requests": len(BATCH_LEAGUES) * 2,
    "completed_requests": 0,
    "current": None,
    "results": [],
    "message": "No batch validation has been started.",
}


async def _run_check_with_cooldown(check_fn, league_key):
    """Respect the shared one-upstream-request-per-minute limiter."""
    for attempt in range(4):
        try:
            return await check_fn(league_key)
        except HTTPException as exc:
            detail = exc.detail if isinstance(exc.detail, dict) else {}
            if exc.status_code == 429 and detail.get("status") == "cooldown":
                wait_seconds = max(1, int(detail.get("retry_after_seconds", 60))) + 1
                await asyncio.sleep(wait_seconds)
                continue
            raise
    raise RuntimeError("Feed-check cooldown did not clear after repeated waits.")


async def run_batch_validation():
    _job.update({
        "status": "running",
        "completed_requests": 0,
        "current": None,
        "results": [],
        "message": "Running six-league team-directory and season-coverage checks.",
    })
    checks = [("teams", teams_check), ("season_info", season_info_check)]
    try:
        for league_key in BATCH_LEAGUES:
            for check_name, check_fn in checks:
                _job["current"] = {"league_key": league_key, "check": check_name}
                try:
                    result = await _run_check_with_cooldown(check_fn, league_key)
                    row = {
                        "league_key": league_key,
                        "league_name": TARGETS[league_key]["name"],
                        "check": check_name,
                        "status": result.get("status", "unknown"),
                        "data": result,
                    }
                except HTTPException as exc:
                    detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
                    row = {
                        "league_key": league_key,
                        "league_name": TARGETS[league_key]["name"],
                        "check": check_name,
                        "status": detail.get("status", "failed"),
                        "http_status": exc.status_code,
                        "error": detail,
                    }
                    # A provider quota/rate-limit response is a hard stop; do not
                    # keep sending requests after the upstream explicitly throttles us.
                    if detail.get("category") == "rate_limit":
                        _job["results"].append(row)
                        _job["completed_requests"] += 1
                        _job["status"] = "paused_rate_limit"
                        _job["message"] = "Sportradar reported an upstream rate limit; remaining checks were not sent."
                        return
                except Exception as exc:
                    row = {
                        "league_key": league_key,
                        "league_name": TARGETS[league_key]["name"],
                        "check": check_name,
                        "status": "failed",
                        "error": {"message": str(exc)[:500]},
                    }
                _job["results"].append(row)
                _job["completed_requests"] += 1
        _job["status"] = "completed"
        _job["message"] = "All scheduled batch checks have finished. Review each result; accessible does not mean every data field is populated."
    except Exception as exc:
        _job["status"] = "failed"
        _job["message"] = str(exc)[:500]
    finally:
        _job["current"] = None


@router.get("/v1/providers/sportradar/batch-check/start")
async def start_batch_validation(background_tasks: BackgroundTasks):
    """Start the six-league read-only batch without creating paid infrastructure."""
    if not settings.sportradar_api_key:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured",
            "message": "SPORTRADAR_API_KEY is not configured in Render.",
        })
    if _job["status"] == "running":
        return {"status": "already_running", "job_id": _job["job_id"], "status_url": "/v1/providers/sportradar/batch-check/status"}
    _job.update({
        "job_id": str(uuid.uuid4()),
        "status": "queued",
        "completed_requests": 0,
        "current": None,
        "results": [],
        "message": "Batch validation queued.",
    })
    background_tasks.add_task(run_batch_validation)
    return {
        "status": "started",
        "job_id": _job["job_id"],
        "total_requests": _job["total_requests"],
        "leagues": BATCH_LEAGUES,
        "checks_per_league": ["teams", "season_info"],
        "status_url": "/v1/providers/sportradar/batch-check/status",
        "note": "One upstream request per minute is enforced. This in-process job may be lost if Render restarts the service.",
    }


@router.get("/v1/providers/sportradar/batch-check/status")
def batch_validation_status():
    return deepcopy(_job)


@router.get("/v1/providers/sportradar/batch-check/page", response_class=HTMLResponse)
def batch_validation_page():
    return """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Football AI Pro 批量验证</title>
<style>body{font:16px system-ui;max-width:850px;margin:24px auto;padding:0 16px;background:#101827;color:#edf2fa}
button{padding:13px 18px;background:#2563eb;color:white;border:0;border-radius:9px;font-size:16px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#1c293b;padding:14px;border-radius:9px}
small{color:#bdc8d8}</style></head><body><h1>Football AI Pro 3.10</h1>
<h2>六联赛自动批量验证</h2><p>自动检查西甲、意甲、德甲、法甲、日职和澳超的球队目录及赛季覆盖声明。</p>
<p><small>共12次只读上游请求，严格遵守每分钟最多一次的限制，预计至少约11分钟。不会创建收费资源。若 Render 服务重启，内存中的任务进度可能丢失。</small></p>
<button id="start">开始自动验证</button><pre id="out">尚未开始。</pre>
<script>
const out=document.getElementById('out'),button=document.getElementById('start');let polling=false;
async function poll(){if(!polling)return;try{const r=await fetch('/v1/providers/sportradar/batch-check/status');const j=await r.json();out.textContent=JSON.stringify(j,null,2);
if(j.status==='running'||j.status==='queued'){setTimeout(poll,10000)}else{polling=false;button.disabled=false}}
catch(e){out.textContent='状态读取失败：'+e.message;polling=false;button.disabled=false}}
button.onclick=async()=>{button.disabled=true;out.textContent='正在启动…';try{const r=await fetch('/v1/providers/sportradar/batch-check/start');const j=await r.json();out.textContent=JSON.stringify(j,null,2);if(!r.ok)throw new Error(JSON.stringify(j));polling=true;poll()}catch(e){out.textContent='启动失败：'+e.message;button.disabled=false}};
</script></body></html>"""
