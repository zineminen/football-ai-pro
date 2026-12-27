"""Browser-resumable, sequential Sportradar validation for six adult men's leagues.

The browser checkpoints every completed read-only request in localStorage. This
avoids relying on volatile Render process memory and requires no paid database.
"""
from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse

from app.config import settings
from app.providers.sportradar_checks import (
    TARGETS,
    teams_check,
    season_info_check,
)

router = APIRouter()
BATCH_LEAGUES = ["LALIGA", "SERIE_A", "BUNDESLIGA", "LIGUE_1", "J_LEAGUE", "A_LEAGUE_MEN"]
BATCH_CHECKS = {"teams": teams_check, "season_info": season_info_check}


@router.get("/v1/providers/sportradar/batch-check/run-one/{league_key}/{check_name}")
async def run_one_batch_check(league_key: str, check_name: str):
    """Run exactly one upstream read-only check; the browser controls pacing."""
    if not settings.sportradar_api_key:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured",
            "message": "SPORTRADAR_API_KEY is not configured in Render.",
        })
    key = league_key.upper()
    if key not in BATCH_LEAGUES:
        raise HTTPException(status_code=400, detail={
            "status": "unsupported_league",
            "allowed_leagues": BATCH_LEAGUES,
        })
    check_fn = BATCH_CHECKS.get(check_name)
    if check_fn is None:
        raise HTTPException(status_code=400, detail={
            "status": "unsupported_check",
            "allowed_checks": list(BATCH_CHECKS),
        })
    result = await check_fn(key)
    return {
        "league_key": key,
        "league_name": TARGETS[key]["name"],
        "check": check_name,
        "status": result.get("status", "unknown"),
        "data": result,
    }


@router.get("/v1/providers/sportradar/batch-check/page", response_class=HTMLResponse)
def batch_validation_page():
    """Serve a resumable browser-driven batch runner; progress survives server restarts."""
    return """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Football AI Pro 批量验证</title>
<style>body{font:16px system-ui;max-width:850px;margin:24px auto;padding:0 16px;background:#101827;color:#edf2fa}
button{padding:13px 18px;background:#2563eb;color:white;border:0;border-radius:9px;font-size:16px;margin:4px}
button:disabled{opacity:.55}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#1c293b;padding:14px;border-radius:9px}
small{color:#bdc8d8}</style></head><body><h1>Football AI Pro 3.10</h1>
<h2>六联赛可恢复自动验证</h2>
<p>自动检查西甲、意甲、德甲、法甲、日职和澳超的球队目录及赛季覆盖声明。</p>
<p><small>共12次只读上游请求；每次间隔至少61秒，预计约11分钟。每完成一项就保存到当前浏览器；Render重启、页面刷新后可继续。请保持此页面打开，浏览器不要清除本站点数据。无需新增收费资源。</small></p>
<button id="start">开始 / 继续自动验证</button><button id="reset">清除本机进度并重新开始</button>
<pre id="out">正在读取本机进度…</pre>
<script>
const KEY='football-ai-pro-sportradar-batch-v2';
const leagues=['LALIGA','SERIE_A','BUNDESLIGA','LIGUE_1','J_LEAGUE','A_LEAGUE_MEN'];
const checks=['teams','season_info'];
const steps=leagues.flatMap(league=>checks.map(check=>({league,check})));
const out=document.getElementById('out'),start=document.getElementById('start'),reset=document.getElementById('reset');
let state={next:0,results:[],running:false,paused:false};
function save(){try{localStorage.setItem(KEY,JSON.stringify(state));}catch(e){out.textContent='无法保存浏览器进度：'+e.message;}}
function load(){try{const s=JSON.parse(localStorage.getItem(KEY)||'null');if(s&&Array.isArray(s.results)&&Number.isInteger(s.next)){state={...state,...s};}}catch(e){}}
function show(message){out.textContent=message+'\n\n已完成：'+state.results.length+'/12\n下一项：'+(steps[state.next]?steps[state.next].league+' / '+steps[state.next].check:'全部完成')+'\n\n'+JSON.stringify(state.results,null,2);}
function wait(ms){return new Promise(resolve=>setTimeout(resolve,ms));}
async function run(){
 if(state.running)return;
 state.running=true;state.paused=false;save();start.disabled=true;
 while(state.next<steps.length){
  const step=steps[state.next];show('正在验证 '+step.league+' / '+step.check+' …');
  try{
   const response=await fetch('/v1/providers/sportradar/batch-check/run-one/'+step.league+'/'+step.check);
   const body=await response.json();
   if(response.status===429&&body.detail&&body.detail.status==='cooldown'){
    const seconds=Math.max(2,Number(body.detail.retry_after_seconds)||61);
    show('触发本地请求间隔限制，等待 '+seconds+' 秒后自动重试。');
    await wait((seconds+1)*1000);continue;
   }
   if(!response.ok){
    const detail=body.detail||body;
    if(response.status===429&&detail.category==='rate_limit'){
     state.paused=true;state.running=false;save();show('上游报告配额/限流，已暂停，未继续发送请求。');start.disabled=false;return;
    }
    state.paused=true;state.running=false;state.lastError={step,detail,status:response.status};save();
    show('本项失败并已暂停。可稍后点击“继续”重试；此前已完成结果已保存。');start.disabled=false;return;
   }
   state.results.push(body);state.next++;save();show('完成 '+step.league+' / '+step.check+'。');
   if(state.next<steps.length){await wait(61000);}
  }catch(e){
   state.paused=true;state.running=false;state.lastError={step,message:e.message};save();
   show('网络/读取错误，任务已暂停。可稍后点击“继续”重试；已完成结果已保存。');start.disabled=false;return;
  }
 }
 state.running=false;state.paused=false;save();show('12项检查全部执行完毕。请逐项查看status和返回字段，不代表首发、伤停或逐场统计权限全部可用。');start.disabled=false;
}
start.onclick=()=>{if(!state.running)run();};
reset.onclick=()=>{if(confirm('确定清除本浏览器已保存的12项检查进度吗？')){localStorage.removeItem(KEY);state={next:0,results:[],running:false,paused:false};show('进度已清除，可以重新开始。');}};
load();show(state.next>=12?'此前的12项检查已完成。':state.next?'已恢复上次进度，可继续。':'尚未开始。');
if(state.running&&state.next<12){state.running=false;save();run();}
</script></body></html>"""
