import secrets
import time

from fastapi import FastAPI, Depends, Header, HTTPException
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session
from app.config import settings
from app.database import Base, engine, get_db
from app.models import Match
from app.schemas import MatchCreate, MatchOut, PredictionRequest
from app.leagues import LEAGUES
from app.providers.sportradar import SportradarClient, SportradarAPIError
from app.providers.base import ProviderNotConfigured
from app.providers.api_football import ApiFootballClient
from app.services.prediction import run_prediction

Base.metadata.create_all(bind=engine)
app = FastAPI(title="Football AI Pro", version="3.10.0")
_last_sportradar_test_at = 0.0
SPORTRADAR_TEST_COOLDOWN_SECONDS = 60

PREDICTION_PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Football AI Pro 3.10</title>
<style>
body{margin:0;padding:24px;max-width:900px;margin-inline:auto;background:#0b1220;color:#e8eef9;font-family:system-ui}
.card{background:#131e31;border:1px solid #2a3a55;border-radius:14px;padding:18px;margin:14px 0}
label{display:block;margin:12px 0 6px}input,select,button{box-sizing:border-box;width:100%;padding:12px;border-radius:9px;border:1px solid #435675;background:#0c1729;color:#eef4ff;font:inherit}
button{background:#2563eb;border:0;font-weight:700;margin-top:16px}.status{padding:10px;background:#0c1729;border-radius:8px;white-space:pre-wrap;overflow-wrap:anywhere}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:600px){.grid{grid-template-columns:1fr}}
small{color:#aebbd0}
</style></head><body>
<h1>Football AI Pro 3.10</h1><p>七大成年职业联赛 · 比赛输入与运行状态</p>
<section class="card"><h2>系统状态</h2><div id="status" class="status">正在检查…</div><label for="srToken">连接测试访问令牌（仅用于本次测试，不会保存）</label><input id="srToken" type="password" autocomplete="off" placeholder="在 Render 设置 SPORTRADAR_TEST_TOKEN 后填写"><small>令牌只通过 HTTPS 请求头发送；不要填写 Sportradar API Key。</small><button id="srTest" type="button">测试 Sportradar 连接</button><div id="srResult" class="status" style="margin-top:10px">连接测试需要在 Render 配置 SPORTRADAR_API_KEY 和 SPORTRADAR_TEST_TOKEN。</div></section>
<section class="card"><h2>比赛输入</h2><form id="matchForm">
<label>联赛</label><select id="league"></select>
<div class="grid"><div><label>主队</label><input id="home" required maxlength="160" placeholder="主队名称"></div><div><label>客队</label><input id="away" required maxlength="160" placeholder="客队名称"></div></div>
<label>开球时间（UTC，可选）</label><input id="kickoff" type="datetime-local">
<button id="submit" type="submit">登记比赛并检查预测资格</button></form>
<div id="result" class="status" style="margin-top:14px">尚未提交比赛。</div></section>
<p><small>安全规则：缺少已核验赛前数据或有效联赛模型时，系统会拒绝预测，不会展示模拟概率。</small></p>
<script>
const box=document.getElementById('status'),sel=document.getElementById('league'),out=document.getElementById('result'),btn=document.getElementById('submit'),srBtn=document.getElementById('srTest'),srOut=document.getElementById('srResult'),srToken=document.getElementById('srToken');
async function init(){try{const s=await (await fetch('/v1/system/status')).json();box.textContent=JSON.stringify(s,null,2);const l=await (await fetch('/v1/leagues')).json();sel.innerHTML=Object.entries(l).map(([k,v])=>'<option value="'+k+'">'+v.name+'</option>').join('')}catch(e){box.textContent='状态检查失败：'+e.message}}
document.getElementById('matchForm').addEventListener('submit',async e=>{e.preventDefault();btn.disabled=true;try{
const p={league_key:sel.value,home_team:document.getElementById('home').value.trim(),away_team:document.getElementById('away').value.trim(),is_adult_competition:true};
const k=document.getElementById('kickoff').value;if(k)p.kickoff_utc=new Date(k).toISOString();
const cr=await fetch('/v1/matches',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(p)});const m=await cr.json();if(!cr.ok)throw new Error(JSON.stringify(m));
const pr=await fetch('/v1/predictions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({match_id:m.id})});const r=await pr.json();
out.textContent='比赛记录：'+JSON.stringify(m,null,2)+'\n预测资格检查（HTTP '+pr.status+'）：\n'+JSON.stringify(r,null,2);
}catch(err){out.textContent='操作失败：'+err.message}finally{btn.disabled=false}});
srBtn.addEventListener('click',async()=>{srBtn.disabled=true;srOut.textContent='正在进行一次只读连接检查…';try{const token=srToken.value.trim();if(!token)throw new Error('请先输入 Render 中配置的连接测试访问令牌。');const r=await fetch('/v1/providers/sportradar/test-connection',{method:'POST',headers:{'X-Provider-Test-Token':token}});const data=await r.json();srOut.textContent='HTTP '+r.status+'\\n'+JSON.stringify(data,null,2)}catch(e){srOut.textContent='连接检查请求失败：'+e.message}finally{srBtn.disabled=false}});
init();
</script></body></html>"""

@app.get("/", response_class=HTMLResponse)
def prediction_page():
    return PREDICTION_PAGE

@app.get("/health")
def health():
    return {"status": "ok", "service": "football-ai-pro", "version": "3.10.0"}

@app.get("/v1/system/status")
def system_status():
    sr = SportradarClient().status()
    af = ApiFootballClient().status()
    return {
        "version": "3.10.0",
        "environment": settings.app_env,
        "database_configured": bool(settings.database_url),
        "providers": {
            "sportradar": {"configured": sr.configured, "note": sr.note},
            "api_football": {"configured": af.configured, "note": af.note},
        },
        "sportradar_connection_test": {
            "endpoint": "/v1/providers/sportradar/test-connection",
            "state": "not_tested",
            "note": "A one-request live catalog check is available; it does not validate every league feed.",
        },
        "prediction_engine": {"ready": False, "note": "Validated league models are not registered."},
        "prediction_allowed": False,
    }

@app.post("/v1/providers/sportradar/test-connection")
async def test_sportradar_connection(x_provider_test_token: str | None = Header(default=None, alias="X-Provider-Test-Token")):
    """Run one authenticated read-only catalog request; throttled to protect quota."""
    global _last_sportradar_test_at
    expected_token = settings.sportradar_test_token
    if not expected_token:
        raise HTTPException(status_code=503, detail={"status": "test_auth_not_configured", "message": "SPORTRADAR_TEST_TOKEN is not configured in Render."})
    if not x_provider_test_token or not secrets.compare_digest(x_provider_test_token, expected_token):
        raise HTTPException(status_code=401, detail={"status": "unauthorized", "message": "A valid connection-test token is required."})
    if not settings.sportradar_api_key:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured",
            "message": "SPORTRADAR_API_KEY is not configured in Render.",
        })

    now = time.monotonic()
    remaining = SPORTRADAR_TEST_COOLDOWN_SECONDS - (now - _last_sportradar_test_at)
    if remaining > 0:
        raise HTTPException(status_code=429, detail={
            "status": "cooldown",
            "retry_after_seconds": int(remaining) + 1,
            "message": "Connection test is rate-limited to one request per minute.",
        })

    _last_sportradar_test_at = now
    try:
        result = await SportradarClient().test_connection()
        return {"status": "connected", **result}
    except ProviderNotConfigured:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured", "message": "SPORTRADAR_API_KEY is not configured."
        }) from None
    except SportradarAPIError as exc:
        code = 504 if exc.category == "timeout" else 429 if exc.category == "rate_limit" else 502
        raise HTTPException(status_code=code, detail={
            "status": "failed",
            "category": exc.category,
            "upstream_status": exc.status_code,
            "message": str(exc),
        }) from None


@app.get("/v1/leagues")
def leagues():
    return LEAGUES

@app.post("/v1/matches", response_model=MatchOut)
def create_match(payload: MatchCreate, db: Session = Depends(get_db)):
    key = payload.league_key.upper()
    if key not in LEAGUES:
        raise HTTPException(status_code=400, detail="Unsupported league. Use one of /v1/leagues.")
    match = Match(
        league_key=key, home_team=payload.home_team, away_team=payload.away_team,
        kickoff_utc=payload.kickoff_utc, provider_match_id=payload.provider_match_id,
        is_adult_competition=payload.is_adult_competition
    )
    db.add(match)
    db.commit()
    db.refresh(match)
    return match

@app.post("/v1/predictions")
def predict(payload: PredictionRequest, db: Session = Depends(get_db)):
    match = db.get(Match, payload.match_id)
    if not match:
        raise HTTPException(status_code=404, detail="Match not found.")
    result = run_prediction(db, match)
    if result["status"] != "completed":
        raise HTTPException(status_code=503, detail=result)
    return result
