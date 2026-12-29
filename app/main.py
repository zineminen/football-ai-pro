# Trigger multi-market retraining workflow after queue recovery.
import asyncio
import time
import os
import secrets
import logging
from datetime import datetime, timezone

from fastapi import FastAPI, Depends, HTTPException, Header
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session
from sqlalchemy import inspect, text, func
from app.config import settings
from app.database import Base, engine, get_db, SessionLocal
from app.models import Match, DataSnapshot, ModelRun, SportradarSeasonCatalog, OddsMarketSnapshot
from app.models_history import HistoricalMatchRecord  # register history table before create_all
from app.models_trained import LeagueModelArtifact  # register trained model artifacts
from app.services.league_model import train_league_model, get_league_model_status
from app.services.fixture_sync import find_verified_upcoming_fixture
from app.schemas import MatchCreate, MatchOut, PredictionRequest
from app.leagues import LEAGUES
from app.providers.sportradar import SportradarClient, SportradarAPIError
from app.providers.base import ProviderNotConfigured
from app.providers.api_football import ApiFootballClient
from app.services.api_football_checks import router as api_football_checks_router
from app.services.prediction import run_prediction
from app.providers.sportradar_checks import router as sportradar_checks_router
from app.providers.sportradar_batch import router as sportradar_batch_router
from app.services.odds_fusion_experiment import router as odds_fusion_experiment_router
from app.services.result_reconciliation import extract_official_results
from app.services.public_efl_import import router as public_efl_import_router
from app.services.web_crawler import router as web_crawler_router, collect_registered_sources, canonical_match_key

logger = logging.getLogger(__name__)

Base.metadata.create_all(bind=engine)
# create_all creates new tables but does not add columns to an existing table.
# Keep this additive migration safe for both PostgreSQL and SQLite deployments.
with engine.begin() as connection:
    season_catalog_columns = {column["name"] for column in inspect(connection).get_columns("sportradar_season_catalogs")} if "sportradar_season_catalogs" in inspect(connection).get_table_names() else set()
    if "schedule_offsets" not in season_catalog_columns:
        connection.execute(text("ALTER TABLE sportradar_season_catalogs ADD COLUMN schedule_offsets JSON"))
    crawler_tables = set(inspect(connection).get_table_names())
    if "crawler_quarantine_records" in crawler_tables:
        crawler_columns = {column["name"] for column in inspect(connection).get_columns("crawler_quarantine_records")}
        if "canonical_match_key" not in crawler_columns:
            connection.execute(text("ALTER TABLE crawler_quarantine_records ADD COLUMN canonical_match_key VARCHAR(320)"))
        if "canonical_identity_checked" not in crawler_columns:
            connection.execute(text("ALTER TABLE crawler_quarantine_records ADD COLUMN canonical_identity_checked BOOLEAN DEFAULT FALSE"))
        connection.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_crawler_quarantine_records_canonical_match_key "
            "ON crawler_quarantine_records (league_key, canonical_match_key)"
        ))
app = FastAPI(title="Football AI Pro", version="3.10.0")
# Legacy provider routers and their startup schedulers are intentionally not mounted.
# Public multi-source web crawler is the sole collection entry point.
app.include_router(odds_fusion_experiment_router)
app.include_router(public_efl_import_router)
app.include_router(web_crawler_router)


# Run the registered public-source crawler inside the existing API service.
# EPL and EFL Championship are collected by the scheduled GitHub workflow.
# The in-service loop handles the other six targets to prevent duplicate concurrent runs.
COLLECTION_LEAGUES = (
    "LALIGA", "SERIE_A", "BUNDESLIGA", "LIGUE_1",
    "J_LEAGUE", "A_LEAGUE_MEN",
)
COLLECTION_INTERVAL_SECONDS = 300


async def _registered_collection_loop():
    # Let the serialized EPL/Championship GitHub collection finish before
    # the six remaining league collectors begin, avoiding overlapping load.
    await asyncio.sleep(600)
    logger.info("public crawler background loop started")
    while True:
        if not settings.fap_collection_token:
            logger.error("public crawler not started: FAP_COLLECTION_TOKEN is not configured")
            return
        for league_key in COLLECTION_LEAGUES:
            try:
                def run_collection(current_league=league_key):
                    return asyncio.run(collect_registered_sources(
                        current_league, dry_run=False,
                        x_collection_token=settings.fap_collection_token,
                    ))
                result = await asyncio.to_thread(run_collection)
                logger.info(
                    "public crawler league=%s status=%s sources=%s rows=%s odds=%s",
                    league_key, result.get("status"), result.get("sources_attempted"),
                    result.get("rows_seen"),
                    sum(int(item.get("odds_snapshots_stored", 0) or 0)
                        for item in result.get("source_results", [])),
                )
                logger.info(
                    "public crawler promotion league=%s promoted=%s skipped_unverified=%s",
                    league_key, result.get("fixtures_promoted", 0),
                    result.get("fixtures_skipped_unverified", 0),
                )
            except Exception:
                logger.exception("public crawler failed for league=%s", league_key)
        await asyncio.sleep(COLLECTION_INTERVAL_SECONDS)


@app.on_event("startup")
async def start_registered_collection():
    app.state.registered_collection_task = asyncio.create_task(_registered_collection_loop())


@app.on_event("shutdown")
async def stop_registered_collection():
    task = getattr(app.state, "registered_collection_task", None)
    if task is not None:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
_last_sportradar_test_at = 0.0
_last_sportradar_coverage_at = 0.0
_last_sportradar_seasons_at = 0.0
_last_sportradar_single_season_at = 0.0
_last_sportradar_schedule_at = 0.0
_last_sportradar_upcoming_at = 0.0
SPORTRADAR_TEST_COOLDOWN_SECONDS = 60
_last_model_train_at = 0.0
MODEL_TRAIN_COOLDOWN_SECONDS = 300
_last_fixture_sync_at = -1_000_000.0
FIXTURE_SYNC_COOLDOWN_SECONDS = 60

PREDICTION_PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Football AI Pro 3.10</title>
<style>
:root{color-scheme:light;--ink:#1d2944;--muted:#77849b;--line:#e5eaf4;--violet:#6756e8;--cyan:#29b9d1;--mint:#1aa77a;--shadow:0 16px 42px rgba(40,55,95,.08)}
*{box-sizing:border-box}html{scroll-behavior:smooth;background:#f4f7fc}
body{margin:0 auto;padding:clamp(14px,3vw,40px);max-width:1160px;background:radial-gradient(ellipse at 8% 0%,rgba(103,86,232,.13),transparent 34%),radial-gradient(ellipse at 96% 12%,rgba(41,185,209,.12),transparent 30%),#f4f7fc;color:var(--ink);font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;line-height:1.55}
.hero{position:relative;overflow:hidden;padding:clamp(24px,4vw,42px);margin:0 0 24px;border-radius:27px;color:#fff;background:linear-gradient(118deg,#5142d5,#7056e9 48%,#279fce);box-shadow:0 20px 45px rgba(81,67,216,.2)}
.hero:after{content:"";position:absolute;width:290px;height:290px;border:1px solid #ffffff30;border-radius:50%;right:-65px;top:-135px;box-shadow:0 0 0 28px #ffffff0d,0 0 0 58px #ffffff09}
.hero-brand{position:relative;z-index:1;display:flex;align-items:center;gap:13px}.hero-mark{display:grid;place-items:center;width:46px;height:46px;border-radius:15px;background:#ffffff24;border:1px solid #ffffff40;font-size:23px}
.hero h1{font-size:clamp(27px,5vw,40px);line-height:1.08;letter-spacing:-.045em;margin:0;font-weight:850}.hero p{position:relative;z-index:1;margin:16px 0 0;color:#ffffffdc;font-size:14px}
.hero-tag{display:inline-flex;align-items:center;gap:7px;margin-top:18px;padding:7px 11px;border:1px solid #ffffff48;border-radius:999px;background:#ffffff20;font-size:11px;font-weight:800;letter-spacing:.06em}.hero-tag:before{content:"";width:7px;height:7px;border-radius:50%;background:#8ff4d0;box-shadow:0 0 0 4px #8ff4d025}
.card{position:relative;margin:18px 0;padding:clamp(18px,3vw,27px);border:1px solid var(--line);border-radius:21px;background:#ffffffed;box-shadow:var(--shadow);transition:box-shadow .2s,border-color .2s}.card:hover{box-shadow:0 22px 52px #27375f1c;border-color:#d9e0f1}
.card h2{margin:0 0 8px;font-size:clamp(18px,2.5vw,22px);font-weight:800;letter-spacing:-.025em;color:#202c49}.card h2:before{content:"";display:inline-block;width:7px;height:19px;margin:0 10px -3px 0;border-radius:8px;background:linear-gradient(180deg,var(--violet),var(--cyan))}
.card p{color:var(--muted)}small,.muted,.fine-print{color:var(--muted);font-size:12px;line-height:1.65}
label{display:block;margin:14px 0 7px;color:#43516c;font-size:13px;font-weight:750}
input,select{width:100%;min-height:47px;padding:11px 13px;border:1px solid #dce3f0;border-radius:12px;background:#fbfcff;color:#26334e;font:inherit;outline:none;transition:border-color .18s,box-shadow .18s}
input:focus,select:focus{border-color:#8a7df2;box-shadow:0 0 0 4px #6857ed1f}
button{width:100%;min-height:47px;margin-top:14px;padding:11px 16px;border:0;border-radius:12px;background:linear-gradient(105deg,#6252e8,#398fe8);color:white;font:inherit;font-weight:800;cursor:pointer;box-shadow:0 8px 18px #5b5be12e;transition:transform .16s,filter .16s}
button:hover{filter:brightness(1.04);box-shadow:0 11px 22px #5b5be13b;transform:translateY(-1px)}button:active{transform:scale(.99)}button:disabled{opacity:.55;cursor:wait;transform:none}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.grid button{margin-top:12px}
#readyRefresh,.market-actions .secondary{background:#eef1ff;color:#5549c8;border:1px solid #dcdfff;box-shadow:none}
.status{padding:14px 16px;border:1px solid #e4eaf5;border-radius:14px;background:#f7f9fe;color:#3d4a65;white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px;line-height:1.65}
#readyResult,#enrichmentResult,#result{margin-top:13px}
.odds-converter{border:1px solid #dce7ff;background:linear-gradient(145deg,#fff,#f7f9ff)}.odds-converter h2:before{background:linear-gradient(180deg,#ec67a1,#8a65f2)}
.section-head{display:flex;align-items:flex-start;justify-content:space-between;gap:14px}.eyebrow{font-size:10px;letter-spacing:.16em;color:#7164e8;font-weight:900}.section-head h2{margin:5px 0}
.live-dot{font-size:11px;font-weight:750;border:1px solid #bcebdc;color:#168c69;border-radius:99px;padding:6px 10px;background:#edfbf6;white-space:nowrap}
.market-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:18px}.market-panel{background:#f7f9ff;border:1px solid #e3e9f5;border-radius:15px;padding:14px;min-width:0}
.market-panel label{font-size:12px;color:#43516c;margin:3px 0 8px}.market-panel small{display:block;font-size:11px;line-height:1.55;margin:7px 0 12px}
.triple-input{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px}.triple-input input{min-width:0;padding:8px;font-size:12px}
.market-actions{display:grid;grid-template-columns:minmax(0,1fr) 180px;gap:10px;margin-top:12px;align-items:center}.market-actions .fine-print{margin:0}
.market-result{margin-top:14px;background:#f7f9ff;border:1px solid #e3e9f5;border-radius:15px;padding:15px;min-height:56px}.empty-state{color:#8793a9;font-size:13px}
.market-summary{display:flex;flex-wrap:wrap;gap:9px;margin-bottom:12px}.market-chip{border:1px solid #e2e8f5;border-radius:12px;padding:10px 13px;background:white;flex:1;min-width:110px}
.market-chip b,.market-chip strong{display:block}.market-chip b{font-size:11px;color:#77839a}.market-chip strong{font-size:19px;margin-top:4px;color:#25324e}
.alert-a{color:#d18b19!important}.alert-s{color:#d94d71!important}.alert-ok{color:#15966e!important}
.market-table{width:100%;border-collapse:collapse;font-size:12px;color:#4c5972}.market-table td{padding:10px 7px;border-top:1px solid #e8edf6}.market-table td:last-child{text-align:right;font-variant-numeric:tabular-nums;font-weight:700;color:#26334e}
.fine-print{font-size:11px;margin:12px 0 0}.report h3{margin:4px 0 12px;color:#15966e}.report h4{margin:22px 0 10px;color:#33415e;font-size:15px}
.report-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px}.metric{background:linear-gradient(145deg,#f8faff,#f2f5ff);border:1px solid #e3e9f5;border-radius:13px;padding:12px;min-width:0}
.metric b,.metric strong{display:block}.metric b{font-size:12px;color:#697792}.metric strong{font-size:clamp(17px,2.5vw,21px);margin-top:5px;color:#26345a;font-variant-numeric:tabular-nums}
.notice{color:#c17b15}.report pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px;color:#56627a;background:#f3f6fc;padding:12px;border-radius:10px}
details{margin-top:12px;color:#52617d;font-size:12px}summary{cursor:pointer;font-weight:750;padding:5px 0}
@media(max-width:760px){.market-grid{grid-template-columns:1fr}.section-head{align-items:center}.market-actions{grid-template-columns:1fr}.report-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:520px){body{padding:14px}.hero{border-radius:21px;padding:24px 20px}.card{border-radius:18px;padding:17px}.grid{grid-template-columns:1fr;gap:2px}.market-actions{grid-template-columns:1fr}.report-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.market-table{font-size:11px}.market-table td{padding:8px 4px}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{scroll-behavior:auto!important;transition:none!important}}
</style></head><body>
<header class="hero"><div class="hero-brand"><div class="hero-mark">⚽</div><h1>Football AI Pro <span style="font-weight:500;opacity:.78">3.10</span></h1></div><p>独立联赛模型 · 实时数据核验 · 赛前预测与盘口对照</p><span class="hero-tag">8 LEAGUES · ISOLATED MODELS</span></header>
<section class="card"><h2>系统状态</h2><div id="status" class="status">新版页面已加载，正在连接后端…</div><small>公开网站由爬虫采集；Sportradar 仅通过已配置授权 API 读取赛季目录与官方赛程，不抓取其网站；API-Football 不在本轮映射范围内。</small></section>
<section class="card"><h2>直接运行已核验比赛</h2>
<p><small>自动列出官方赛程已核验且赛前快照较新的比赛。列表通过仅代表基础数据门槛；运行时仍会检查联赛模型质量，未通过的比赛会被阻止，不会输出虚假概率。</small></p>
<label>已核验比赛（运行时检查模型资格）</label><select id="readyMatch"><option value="">正在读取已核验比赛…</option></select>
<div class="grid"><button id="readyRefresh" type="button">刷新比赛列表</button><button id="readyRun" type="button">运行在线模型</button></div>
<div id="readyResult" class="status" style="margin-top:12px">等待加载。</div><div id="enrichmentResult" class="status" style="margin-top:12px">选择比赛后自动读取伤停、首发和盘口数据状态。</div></section>
<section class="card odds-converter"><div class="section-head"><div><span class="eyebrow">MARKET ALIGNMENT</span><h2>三盘换算与盘口差异</h2><p class="muted">竞彩折算 · 北单折算 · 365实盘；统一主队让球口径</p></div><span class="live-dot">实时源核验</span></div>
<div id="liveMarketResult" class="market-result" aria-live="polite"><div class="empty-state">选择已核验比赛后，自动读取最近30分钟内带真实博彩公司报价时间的亚洲让球数据。</div></div>
<div class="market-actions"><button type="button" id="refreshLiveMarkets">刷新实时赔率</button><span class="fine-print">仅展示真实报价时间可核验的数据</span></div>
<div class="market-grid">
<div class="market-panel"><label>竞彩折算盘口（主队视角）</label><input id="lotteryLine" type="number" step="0.25" placeholder="例：-0.75"><small>示例仅作格式说明；负数＝主队让球；正数＝主队受让</small></div>
<div class="market-panel"><label>北单官方让球数</label><input id="northHandicap" type="number" step="1" placeholder="例：-1"><small>录入北单官方让球数，按主队视角</small><label>北单胜 / 平 / 负赔率</label><div class="triple-input"><input id="northWin" type="number" step="0.01" placeholder="胜"><input id="northDraw" type="number" step="0.01" placeholder="平"><input id="northLose" type="number" step="0.01" placeholder="负"></div></div>
<div class="market-panel"><label>365实盘盘口（主队视角）</label><input id="market365Line" type="number" step="0.25" placeholder="例：-0.5"><small>必须填入实际采集或人工核实的盘口</small><label>365报价时间（可选）</label><input id="market365Time" type="datetime-local"></div>
</div>
<div class="market-actions"><button type="button" id="convertMarkets">换算并比较</button><button type="button" class="secondary" id="resetMarkets">重置</button></div>
<div id="marketResult" class="market-result" aria-live="polite"><div class="empty-state">填写三方盘口后，计算盘级差与预警等级。</div></div>
<p class="fine-print">每相差0.25球计1级。A级：差异≥1级；S级：差异≥2级。北单官方让球数与竞彩/365盘口分别显示，不把缺失报价补成实时数据。盘口差异不等于资金流向证据。</p></section>
<section class="card"><h2>手动登记比赛（备用）</h2><form id="matchForm">
<label>联赛</label><select id="league"></select>
<div class="grid"><div><label>主队</label><input id="home" required maxlength="160" placeholder="主队名称"></div><div><label>客队</label><input id="away" required maxlength="160" placeholder="客队名称"></div></div>
<label>开球时间（UTC，可选）</label><input id="kickoff" type="datetime-local">
<button id="submit" type="submit">登记比赛并检查预测资格</button></form>
<div id="result" class="status" style="margin-top:14px">尚未提交比赛。</div></section>
<p><small>安全规则：缺少已核验赛前数据或有效联赛模型时，系统会拒绝预测，不会展示模拟概率。</small></p>
<script>
const box=document.getElementById('status'),sel=document.getElementById('league'),out=document.getElementById('result'),btn=document.getElementById('submit');
const readySel=document.getElementById('readyMatch'),readyOut=document.getElementById('readyResult'),readyRun=document.getElementById('readyRun'),readyRefresh=document.getElementById('readyRefresh'),enrichmentOut=document.getElementById('enrichmentResult');
const LEAGUE_ZH={EPL:'英超',LALIGA:'西甲',SERIE_A:'意甲',BUNDESLIGA:'德甲',LIGUE_1:'法甲',J_LEAGUE:'日职',A_LEAGUE_MEN:'澳超',PRIMEIRA_LIGA:'葡超',EFL_CHAMPIONSHIP:'英冠'};
const TEAM_ZH={
'Arsenal':'阿森纳','Aston Villa':'阿斯顿维拉','Bournemouth':'伯恩茅斯','Brentford':'布伦特福德','Brighton & Hove Albion':'布莱顿','Brighton and Hove Albion':'布莱顿','Burnley':'伯恩利','Chelsea':'切尔西','Chelsea FC':'切尔西','Crystal Palace':'水晶宫','Everton':'埃弗顿','Fulham':'富勒姆','Leeds United':'利兹联','Liverpool':'利物浦','Manchester City':'曼城','Manchester United':'曼联','Newcastle United':'纽卡斯尔联','Nottingham Forest':'诺丁汉森林','Sunderland':'桑德兰','Tottenham Hotspur':'托特纳姆热刺','West Ham United':'西汉姆联','Wolverhampton Wanderers':'狼队',
'Alaves':'阿拉维斯','Athletic Club':'毕尔巴鄂竞技','Athletic Bilbao':'毕尔巴鄂竞技','Atletico Madrid':'马德里竞技','Atlético Madrid':'马德里竞技','Barcelona':'巴塞罗那','Celta Vigo':'塞尔塔','Elche':'埃尔切','Espanyol':'西班牙人','Getafe':'赫塔费','Girona':'赫罗纳','Levante':'莱万特','Mallorca':'马略卡','Osasuna':'奥萨苏纳','Rayo Vallecano':'巴列卡诺','Real Betis':'皇家贝蒂斯','Real Madrid':'皇家马德里','Real Sociedad':'皇家社会','Sevilla':'塞维利亚','Valencia':'瓦伦西亚','Villarreal':'比利亚雷亚尔',
'Atalanta':'亚特兰大','Bologna':'博洛尼亚','Cagliari':'卡利亚里','Como':'科莫','Cremonese':'克雷莫内塞','Fiorentina':'佛罗伦萨','Genoa':'热那亚','Inter':'国际米兰','Internazionale':'国际米兰','Juventus':'尤文图斯','Lazio':'拉齐奥','Lecce':'莱切','Milan':'AC米兰','AC Milan':'AC米兰','Napoli':'那不勒斯','Parma':'帕尔马','Pisa':'比萨','Roma':'罗马','Torino':'都灵','Udinese':'乌迪内斯','Sassuolo':'萨索洛',
'Augsburg':'奥格斯堡','Bayer Leverkusen':'勒沃库森','Bayern Munich':'拜仁慕尼黑','Bayern München':'拜仁慕尼黑','Borussia Dortmund':'多特蒙德','Borussia Mönchengladbach':'门兴格拉德巴赫','Eintracht Frankfurt':'法兰克福','Freiburg':'弗赖堡','Hamburger SV':'汉堡','Heidenheim':'海登海姆','Hoffenheim':'霍芬海姆','Mainz':'美因茨','RB Leipzig':'莱比锡','St Pauli':'圣保利','Union Berlin':'柏林联合','VfB Stuttgart':'斯图加特','Werder Bremen':'云达不来梅','Wolfsburg':'沃尔夫斯堡','FC Köln':'科隆',
'Lens':'朗斯','Lille':'里尔','Lorient':'洛里昂','Lyon':'里昂','Marseille':'马赛','Monaco':'摩纳哥','Nantes':'南特','Nice':'尼斯','Paris FC':'巴黎FC','Paris Saint-Germain':'巴黎圣日耳曼','PSG':'巴黎圣日耳曼','Rennes':'雷恩','Strasbourg':'斯特拉斯堡','Toulouse':'图卢兹','Auxerre':'欧塞尔','Angers':'昂热','Le Havre':'勒阿弗尔','Metz':'梅斯',
'Kashima Antlers':'鹿岛鹿角','Urawa Red Diamonds':'浦和红钻','浦和レッズ':'浦和红钻','Kawasaki Frontale':'川崎前锋','Yokohama F. Marinos':'横滨水手','Gamba Osaka':'大阪钢巴','Cerezo Osaka':'大阪樱花','FC Tokyo':'东京FC','Tokyo Verdy':'东京绿茵','Vissel Kobe':'神户胜利船','Sanfrecce Hiroshima':'广岛三箭','Nagoya Grampus':'名古屋鲸八','Kashiwa Reysol':'柏太阳神','Shonan Bellmare':'湘南比马','Avispa Fukuoka':'福冈黄蜂','Albirex Niigata':'新潟天鹅','Kyoto Sanga':'京都不死鸟','Machida Zelvia':'町田泽维亚','Jubilo Iwata':'磐田喜悦','Consadole Sapporo':'北海道札幌冈萨多',
'Adelaide United':'阿德莱德联','Adelaide United FC':'阿德莱德联','Auckland FC':'奥克兰FC','Brisbane Roar':'布里斯班狮吼','Central Coast Mariners':'中央海岸水手','Central Coast Mariners FC':'中央海岸水手','Macarthur FC':'麦克阿瑟FC','Melbourne City':'墨尔本城','Melbourne Victory':'墨尔本胜利','Newcastle Jets':'纽卡斯尔喷气机','Perth Glory':'珀斯光荣','Sydney FC':'悉尼FC','Wellington Phoenix':'惠灵顿凤凰','Western Sydney Wanderers':'西悉尼流浪者','Western United':'西部联'
};
function teamZh(name){const raw=String(name||'');return TEAM_ZH[raw]||raw;}
function leagueZh(key){return LEAGUE_ZH[key]||key;}
async function loadReadyMatches(){readyOut.textContent='正在从数据库读取已核验赛程…';readyRefresh.disabled=true;try{const data=await fetchJson('/v1/matches/ready');readySel.innerHTML='';if(!data.matches||!data.matches.length){readySel.innerHTML='<option value="">暂无符合条件的比赛</option>';readyOut.innerHTML='<b>赛程检查结果：暂时没有可运行比赛。</b><p>系统尚未找到同时满足成年赛事、官方赛程核验、近期赛前数据快照和模型门槛的比赛。请稍后刷新。</p>';return;}for(const m of data.matches){const o=document.createElement('option');o.value=m.match_id;o.textContent=leagueZh(m.league_key)+'｜'+teamZh(m.home_team)+' vs '+teamZh(m.away_team)+'｜'+new Date(m.kickoff_utc).toLocaleString();readySel.appendChild(o);}readyOut.innerHTML='<b>赛程检查成功：找到 '+esc(data.count)+' 场基础数据快照合格的比赛。</b><p>请在上方列表选择比赛。列表显示联赛、主客队和开球时间；选中后仍须由在线模型执行最终质量门槛检查。</p>';showSelectedMatch();}catch(e){readyOut.innerHTML='<b>读取比赛列表失败。</b><p>'+esc(e.message)+'</p><p>可稍后点击“刷新比赛列表”重试。</p>';}finally{readyRefresh.disabled=false;}}
function showSelectedMatch(){const o=readySel.options[readySel.selectedIndex];if(o&&o.value){const existing=readyOut.innerHTML;readyOut.innerHTML=existing+'<p><b>当前选择：</b>'+esc(o.textContent)+'</p>';loadEnrichment(o.value);}}
function esc(v){return String(v??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function pct(v){return Number.isFinite(Number(v))?Number(v).toFixed(2)+'%':'未提供';}

async function loadEnrichment(matchId){
 loadMarketComparison(matchId);
 enrichmentOut.textContent='正在读取已采集的伤停、首发和盘口快照…';
 try{
  const data=await fetchJson('/v1/matches/'+encodeURIComponent(matchId)+'/data-enrichment');
  const feeds=data.feeds||{};
  const injury=feeds['sportradar:season_missing_players'];
  const lineup=feeds['sportradar:event_lineups'];
  const odds=feeds['sportradar:prematch_odds'];
  const injuryPayload=injury?.payload||{};
  const lineupPayload=lineup?.payload||{};
  const injuryText=injury?('已获取 '+esc(injuryPayload.record_count??'—')+' 条赛季缺阵记录'):'尚无成功快照';
  const lineupConfirmed=lineupPayload.lineups_confirmed===true?'上游标记为已确认':lineupPayload.lineups_confirmed===false?'上游尚未确认':'确认状态未提供';
  const lineupText=lineup?('已取得比赛名单响应；'+lineupConfirmed):'尚无成功快照';
  const oddsPayload=odds?.payload||{};
  const markets=Array.isArray(oddsPayload.markets)?oddsPayload.markets:[];
  const marketNames=[...new Set(markets.map(m=>m.name).filter(Boolean))];
  const bookNames=[...new Set(markets.flatMap(m=>(m.books||[]).map(b=>b.name)).filter(Boolean))];
  const sampleBook=markets.flatMap(m=>(m.books||[]).map(b=>({market:m.name,book:b.name,outcomes:b.outcomes||[]}))).find(x=>x.outcomes.length);
  const sampleOdds=sampleBook?sampleBook.outcomes.map(o=>esc(o.type)+': '+esc(o.odds_decimal??'—')).join('；'):'';
  const oddsText=odds?(oddsPayload.market_status==='no_markets_field'?'接口HTTP成功，但本场响应未提供可识别的市场列表；不能视为已取得赔率':('已取得真实赔率快照；'+markets.length+' 个市场，'+bookNames.length+' 家博彩公司')):'暂无成功赔率快照（不代表权限被拒绝；需结合本次接口返回详情判断）';
  const consensus=oddsPayload.odds_consensus_1x2||{};
  const consensusText=consensus.status==='calculated'?('<p>1X2去水市场均值（'+consensus.bookmaker_count+'家博彩公司，非模型预测）：主胜 '+consensus.home+'%｜平局 '+consensus.draw+'%｜客胜 '+consensus.away+'%</p>'):'';
  const oddsDetails=odds?('<p>市场：'+esc(marketNames.join('、')||(oddsPayload.market_status==='no_markets_field'?'未返回市场字段':'返回未命名市场'))+'</p>'+consensusText+'<p>示例报价：'+esc(sampleBook?.book||'—')+'（'+esc(sampleBook?.market||'—')+'）：'+sampleOdds+'</p><p>响应结构：'+esc((oddsPayload.response_keys||[]).join('、')||'未记录')+'</p>'):'';
  const stamp=x=>x?.captured_at?new Date(x.captured_at).toLocaleString():'—';
  enrichmentOut.innerHTML='<b>比赛数据采集状态</b><p>伤停：'+injuryText+'；采集时间：'+stamp(injury)+'</p><p>首发：'+lineupText+'；采集时间：'+stamp(lineup)+'</p><p>盘口赔率：'+oddsText+'；采集时间：'+stamp(odds)+'</p>'+oddsDetails+'<small>赔率快照为上游原始市场数据；接口可访问不等于首发已确认。当前历史基线模型尚未将这些赔率作为预测特征。</small><details><summary>查看本场数据快照</summary><pre>'+esc(JSON.stringify(feeds,null,2))+'</pre></details>';
 }catch(e){enrichmentOut.textContent='数据快照读取失败：'+e.message;}
}

function renderPrediction(data,matchLabel){
 const p=data.result||data.prediction||data;
 const x=p.probabilities||p.probability||p;
 const h=p.handicap_prediction||p.handicap||p.handicap_result||{};
 const val=p.validation||p.validation_metrics||{};
 const name=matchLabel||[p.home_team,p.away_team].filter(Boolean).join(' vs ')||'所选比赛';
 const home=x.home_win??x.home??p.home_win, draw=x.draw??p.draw, away=x.away_win??x.away??p.away_win;
 const hs=h.handicap_side||h.side||'home', line=h.home_handicap??h.handicap??1;
 const hp=h.probabilities||h; const hw=hp.handicap_home_win??hp.home_win, hd=hp.handicap_draw??hp.draw, hl=hp.handicap_home_lose??hp.home_lose;
 const sample=p.training_sample_count??val.sample_count??'未提供';
 const acc=val.validation_accuracy??val.accuracy;
 const runId=data.run_id??p.run_id??'未提供';
 const model=data.model_version??p.model_version??'未提供';
 const items=[['主胜',pct(home)],['平局',pct(draw)],['客胜',pct(away)]];
 const handicapItems=[['让胜',pct(hw)],['让平',pct(hd)],['让负',pct(hl)]];
 const validation=acc==null?'未提供':(Number(acc)*100).toFixed(2)+'%';
 const scope=p.prediction_scope||data.prediction_scope||'历史数据基线模型；未纳入本场实时伤停、首发、赔率及天气';
 const score=p.score_prediction||{},totals=p.totals_prediction||{},htft=p.half_time_full_time_prediction||{},modules=p.market_module_status||{};
 const moduleLabel={trained:'已训练',trained_quality_pass:'验证通过，可作为候选方向',trained_quality_warning:'已计算但验证未通过，暂不作可靠推荐',completed:'本次已计算',needs_retraining:'等待该联赛重新训练',unavailable:'暂不可用',unavailable_no_verified_half_time_history:'缺少经核验半场比分历史',unavailable_no_verified_corner_history:'缺少经核验角球历史',unavailable_no_verified_set_piece_history:'缺少经核验定位球历史',audit_only_not_model_input:'仅记录，不作为模型输入',not_in_model_inputs:'尚未纳入模型输入'};
 const moduleName={one_x_two:'胜平负',handicap_1x2:'让球胜平负',exact_score:'比分',goal_totals:'总进球数',half_time_full_time:'半全场',corners:'角球',set_pieces:'定位球',live_odds:'实时赔率',lineups_injuries:'首发与伤停'};
 const moduleRows=Object.entries(modules).map(([k,v])=>'<div class="metric"><b>'+esc(moduleName[k]||k)+'</b><strong>'+esc(moduleLabel[v]||v)+'</strong></div>').join('');
 const scoreRows=(score.top_scorelines||[]).map(s=>'<div class="metric"><b>'+esc(s.home_goals)+':'+esc(s.away_goals)+'</b><strong>'+pct(s.probability)+'</strong></div>').join('');
 const totalDist=totals.distribution||{};
 const totalRows=Object.entries(totalDist).map(([k,v])=>'<div class="metric"><b>总进球 '+esc(k)+'</b><strong>'+pct(v)+'</strong></div>').join('');
 const htftRows=Object.entries(htft.distribution||{}).map(([k,v])=>'<div class="metric"><b>'+esc(k)+'</b><strong>'+pct(v)+'</strong></div>').join('');
 readyOut.innerHTML='<div class="report"><h3>模型运行完成</h3><p><b>比赛：</b>'+esc(name)+'</p><p><b>运行编号：</b>'+esc(runId)+'　<b>模型：</b>'+esc(model)+'</p><h4>一、胜平负概率</h4><div class="report-grid">'+items.map(a=>'<div class="metric"><b>'+a[0]+'</b><strong>'+a[1]+'</strong></div>').join('')+'</div><h4>二、让球胜平负（模型情景线，非博彩公司盘口）</h4><p>让球方向：'+(hs==='home'?(Number(line)>0?'主队受让':'主队让'):'客队让')+'，让球数：'+esc(line)+'</p><div class="report-grid">'+handicapItems.map(a=>'<div class="metric"><b>'+a[0]+'</b><strong>'+a[1]+'</strong></div>').join('')+'</div><p><b>让球模型验证：</b>'+esc(h.validation_quality||'未提供')+'；'+(h.recommendation_eligible===true?'已通过独立验证，可作为候选方向。':'尚未通过独立验证，不作为可靠推荐。')+'</p>'+(h.quality_warning?'<p class="notice">'+esc(h.quality_warning)+'</p>':'')+'<h4>三、比分预测（训练模型）</h4>'+(score.status==='completed'?'<p>联合比分分布由主客队进球边际模型独立近似，4+为进球区间，不冒充精确比分。</p><div class="report-grid">'+scoreRows+'</div>':'<p class="notice">暂不可用：'+esc(score.reason||'该联赛模型尚未完成多市场重新训练')+'</p>')+'<h4>四、总进球数预测</h4>'+(totals.status==='completed'?'<div class="report-grid">'+totalRows+'</div><p>独立验证：'+esc(totals.validation_quality||'未提供')+'；'+(totals.validation_quality==='validated_better_than_prevalence_baseline'?'已通过历史验证。':'尚未通过历史验证，结果仅供参考。')+'</p>'+(totals.quality_warning?'<p class="notice">'+esc(totals.quality_warning)+'</p>':''):'<p class="notice">暂不可用：'+esc(totals.reason||'该联赛模型尚未完成多市场重新训练')+'</p>')+'<h4>五、半全场九种结果</h4>'+(htft.status==='completed'?'<p>训练样本：'+esc(htft.sample_count)+'场半场比分已核验比赛。</p><div class="report-grid">'+htftRows+'</div>':'<p class="notice">暂不可用：'+esc(htft.reason||'没有足够的经核验半场比分历史。')+'</p>')+'<h4>六、其他模块真实状态</h4><div class="report-grid">'+moduleRows+'</div><h4>七、模型验证与数据范围</h4><p>训练样本：'+esc(sample)+'场；历史验证准确率：'+esc(validation)+'</p><p>'+esc(scope)+'</p><p class="notice">比分联合分布采用独立边际近似；半全场、角球、定位球、实时赔率和阵容尚未形成可验证的独立预测模型，不输出虚构概率。</p><details><summary>查看原始返回数据（JSON）</summary><pre>'+esc(JSON.stringify(data,null,2))+'</pre></details></div>';
}
async function runReadyPrediction(){const id=readySel.value;if(!id){readyOut.textContent='请先选择一场已核验比赛。';return;}const matchLabel=readySel.options[readySel.selectedIndex]?.textContent||'';readyRun.disabled=true;readyOut.textContent='正在调用在线模型并写入本次运行记录…';try{const response=await fetch('/v1/predictions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({match_id:Number(id)})});const data=await response.json();if(!response.ok){readyOut.innerHTML='<div class="report"><h3>本次未生成预测</h3><p>服务器返回 HTTP '+response.status+'。</p><p>'+esc(data.detail?.message||data.detail||data.message||'请查看原始返回信息。')+'</p><details open><summary>错误详情</summary><pre>'+esc(JSON.stringify(data,null,2))+'</pre></details></div>';return;}renderPrediction(data,matchLabel);}catch(e){readyOut.textContent='运行失败：'+e.message;}finally{readyRun.disabled=false;}}
readyRefresh.addEventListener('click',loadReadyMatches);readyRun.addEventListener('click',runReadyPrediction);readySel.addEventListener('change',()=>{const o=readySel.options[readySel.selectedIndex];if(o&&o.value){readyOut.innerHTML='<b>已选择比赛：</b><p>'+esc(o.textContent)+'</p><p>点击“运行在线模型”开始本场计算。</p>';loadEnrichment(o.value);}});
async function fetchJson(url,timeoutMs=12000){const controller=new AbortController();const timer=setTimeout(()=>controller.abort(),timeoutMs);try{const r=await fetch(url,{signal:controller.signal,cache:'no-store'});const body=await r.json();if(!r.ok)throw new Error('HTTP '+r.status+'：'+JSON.stringify(body));return body}catch(e){if(e.name==='AbortError')throw new Error(url+' 请求超时（12秒）');throw e}finally{clearTimeout(timer)}}
async function init(){box.textContent='正在检查服务器、数据库和模型状态…';try{const [s,l]=await Promise.all([fetchJson('/v1/system/status'),fetchJson('/v1/leagues')]);const pm=s.prediction_engine||{};box.innerHTML='<b>系统连接正常</b><p>运行版本：'+esc(s.version)+'；环境：'+esc(s.environment)+'</p><p>数据库：'+(s.database_configured?'已配置':'未配置')+'</p><p>数据采集：独立公开多来源爬虫；Sportradar 与 API-Football 已排除。</p><p>联赛模型：'+esc(pm.ready_leagues??0)+' / '+esc(pm.total_leagues??7)+' 个模型已就绪。注意：模型就绪不代表每场比赛均有预测资格，仍须逐场通过数据质量检查。</p><details><summary>查看系统原始状态</summary><pre>'+esc(JSON.stringify(s,null,2))+'</pre></details>';sel.innerHTML=Object.entries(l).map(([k,v])=>'<option value="'+k+'">'+v.name+'</option>').join('')}catch(e){box.innerHTML='<b>系统状态读取失败</b><p>'+esc(e.message)+'。可刷新页面重试；当前无法确认服务状态。</p>';}}
document.getElementById('matchForm').addEventListener('submit',async e=>{e.preventDefault();btn.disabled=true;try{
const p={league_key:sel.value,home_team:document.getElementById('home').value.trim(),away_team:document.getElementById('away').value.trim(),is_adult_competition:true};
const k=document.getElementById('kickoff').value;if(k)p.kickoff_utc=new Date(k).toISOString();
const cr=await fetch('/v1/matches',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(p)});const m=await cr.json();if(!cr.ok)throw new Error(JSON.stringify(m));
const sr=await fetch('/v1/matches/'+m.id+'/sync-fixture',{method:'POST'});const verified=await sr.json();if(!sr.ok)throw new Error('官方赛程核验未通过：'+JSON.stringify(verified));
const pr=await fetch('/v1/predictions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({match_id:m.id})});const r=await pr.json();
out.textContent='比赛记录：'+JSON.stringify(m,null,2)+'\\n预测资格检查（HTTP '+pr.status+'）：\\n'+JSON.stringify(r,null,2);
}catch(err){out.textContent='操作失败：'+err.message}finally{btn.disabled=false}});
function connectionText(data,status){const s=data.status||data.detail?.status||'';let heading='连接检查未完成',desc='服务器未返回可识别的连接状态。';if(status>=200&&status<300&&(s==='connected'||data.accessible===true)){heading='Sportradar 连接成功';desc='服务器已使用已配置的密钥访问 Sportradar 数据目录。';}else if(s==='not_configured'){heading='尚未配置 Sportradar 密钥';desc='请在 Render 环境变量中配置 SPORTRADAR_API_KEY 后再测试。';}else if(s==='failed'||status>=400){heading='Sportradar 连接失败';desc=data.detail?.message||data.message||'上游服务暂时不可用、请求受限或连接超时。';}else if(s==='cooldown'){heading='连接检查请求过于频繁';desc='请等待服务器提示的冷却时间后再试。';}return '<b>'+esc(heading)+'</b><p>'+esc(desc)+'</p><p>HTTP 状态：'+status+'；连接状态：'+esc(s||'未知')+'</p><details><summary>查看技术返回详情</summary><pre>'+esc(JSON.stringify(data,null,2))+'</pre></details>';}
let activeMarketMatchId=null;
async function loadMarketComparison(matchId){
 activeMarketMatchId=matchId;
 const panel=document.getElementById('liveMarketResult');
 if(!panel)return;
 panel.innerHTML='<div class="empty-state">正在读取实时盘口与报价时间…</div>';
 try{
  const data=await fetchJson('/v1/matches/'+encodeURIComponent(matchId)+'/market-comparison');
  const plates=data.plates||{};
  const quotes=Array.isArray(data.quotes)?data.quotes:[];
  const statusLabel=(v)=>v==='live'?'实时数据已核验':v==='not_connected'?'数据源未接通':'暂无有效报价';
  const bet365=plates.bet365||{};
  const bet365Quotes=Array.isArray(bet365.quotes)?bet365.quotes:[];
  if(bet365Quotes.length){
   const best=bet365Quotes.slice().sort((a,b)=>a.age_minutes-b.age_minutes)[0];
   document.getElementById('market365Line').value=best.handicap_line??'';
   if(best.source_quote_timestamp){
    const d=new Date(best.source_quote_timestamp);
    const local=new Date(d.getTime()-d.getTimezoneOffset()*60000);
    document.getElementById('market365Time').value=local.toISOString().slice(0,16);
   }
  }
  const rows=quotes.map(q=>'<tr><td>'+esc(q.bookmaker)+'</td><td>'+esc(q.handicap_line)+'</td><td>'+esc(q.home_odds??'—')+' / '+esc(q.away_odds??'—')+'</td><td>'+esc(q.age_minutes)+'分钟</td><td>'+esc(new Date(q.source_quote_timestamp).toLocaleString())+'</td></tr>').join('');
  const plateHtml=[['竞彩',plates.jingcai],['北单',plates.beidan],['365',bet365]].map(([name,p])=>'<div class="market-chip"><b>'+name+'</b><strong class="'+(p?.status==='live'?'alert-ok':'alert-a')+'">'+statusLabel(p?.status)+'</strong></div>').join('');
  panel.innerHTML='<div class="market-summary">'+plateHtml+'<div class="market-chip"><b>有效博彩公司</b><strong>'+esc(data.bookmaker_count??0)+'</strong></div></div>'+
   (rows?'<table class="market-table"><tr><td>博彩公司</td><td>主队让球</td><td>主 / 客赔率</td><td>报价年龄</td><td>报价时间</td></tr>'+rows+'</table>':'<div class="empty-state">当前比赛没有通过时间戳与新鲜度验收的实时亚洲让球报价。历史赔率和爬虫抓取时间不会冒充实时赔率。</div>')+
   '<p class="fine-print">竞彩、北单状态按独立官方数据源验收；未接通时不参与三盘差异等级计算。当前接口仅将 SportMonks 返回且报价时间在30分钟内的博彩公司盘口认定为有效实时数据。</p>';
 }catch(e){panel.innerHTML='<div class="empty-state">实时盘口读取失败：'+esc(e.message)+'</div>';}
}
document.getElementById('refreshLiveMarkets').addEventListener('click',()=>{if(activeMarketMatchId)loadMarketComparison(activeMarketMatchId);});
function quarterLine(value){const n=Number(value);if(!Number.isFinite(n))return null;return Math.round(n*4)/4;}
function lineText(value){const n=quarterLine(value);if(n===null)return '缺失';return (n>0?'+':'')+String(n);}
function renderMarketConversion(){
 const lot=quarterLine(document.getElementById('lotteryLine').value);
 const north=quarterLine(document.getElementById('northHandicap').value);
 const live=quarterLine(document.getElementById('market365Line').value);
 const result=document.getElementById('marketResult');
 if([lot,north,live].some(v=>v===null)){result.innerHTML='<div class="empty-state">请完整填写竞彩、北单和365三方盘口。暂不进行缺失值推算。</div>';return;}
 const northOdds=['northWin','northDraw','northLose'].map(id=>Number(document.getElementById(id).value));
 const oddsValid=northOdds.every(v=>Number.isFinite(v)&&v>1);
 const diffLottery=Math.round(Math.abs(lot-live)*4);
 const diffNorth=Math.round(Math.abs(north-live)*4);
 const maxDiff=Math.max(diffLottery,diffNorth);
 const level=maxDiff>=2?'S级':maxDiff>=1?'A级':'一致';
 const cls=maxDiff>=2?'alert-s':maxDiff>=1?'alert-a':'alert-ok';
 const northOddsText=oddsValid?'<tr><td>北单官方胜/平/负赔率</td><td>'+northOdds.map(v=>v.toFixed(2)).join(' / ')+'</td></tr>':'<tr><td>北单胜/平/负赔率</td><td>未提供（不参与换算）</td></tr>';
 const quoteTime=document.getElementById('market365Time').value;
 const timeText=quoteTime?new Date(quoteTime).toLocaleString():'未提供';
 result.innerHTML='<div class="market-summary"><div class="market-chip"><b>最高盘级差</b><strong class="'+cls+'">'+maxDiff+'级</strong></div><div class="market-chip"><b>预警等级</b><strong class="'+cls+'">'+level+'</strong></div><div class="market-chip"><b>统一比较基准</b><strong>主队视角</strong></div></div><table class="market-table"><tr><td>竞彩折算盘口</td><td>'+lineText(lot)+'</td></tr><tr><td>北单官方让球（主队视角）</td><td>'+lineText(north)+'</td></tr><tr><td>365实盘盘口</td><td>'+lineText(live)+'</td></tr><tr><td>竞彩 vs 365</td><td>'+diffLottery+'级</td></tr><tr><td>北单 vs 365</td><td>'+diffNorth+'级</td></tr>'+northOddsText+'<tr><td>365盘口时间</td><td>'+esc(timeText)+'</td></tr></table><p class="'+cls+'"><b>'+level+'预警：</b>'+(maxDiff>=2?'三方盘口差异达到2级或以上，盘口指数明显背离。':maxDiff>=1?'三方盘口存在1级差异，需留意盘口差异。':'三方盘口当前一致。')+'</p><p class="fine-print">本结果只计算盘口级差；未接入或未填写的资金流、成交量及报价来源不会被推断。</p>';
}
document.getElementById('convertMarkets').addEventListener('click',renderMarketConversion);
document.getElementById('resetMarkets').addEventListener('click',()=>{document.getElementById('lotteryLine').value='';document.getElementById('northHandicap').value='';document.getElementById('market365Line').value='';document.getElementById('northWin').value='';document.getElementById('northDraw').value='';document.getElementById('northLose').value='';document.getElementById('market365Time').value='';document.getElementById('marketResult').innerHTML='<div class="empty-state">已清空。录入真实盘口后再执行换算。</div>';});
init();loadReadyMatches();
</script></body></html>"""

@app.get("/", response_class=HTMLResponse)
def prediction_page():
    response = HTMLResponse(content=PREDICTION_PAGE)
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

@app.get("/health")
def health():
    return {"status": "ok", "service": "football-ai-pro", "version": "3.10.0"}


@app.get("/v1/system/database-status")
def database_status(db: Session = Depends(get_db)):
    """Verify database schema and expose aggregate historical/training progress only."""
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        tables = set(inspect(engine).get_table_names())
        required = {
            "matches", "data_snapshots", "model_runs",
            "historical_match_records", "league_model_artifacts",
        }
        missing = sorted(required - tables)
        history_counts = []
        trained_models = []
        if not missing:
            grouped = db.query(
                HistoricalMatchRecord.league_key,
                HistoricalMatchRecord.validation_status,
                func.count(HistoricalMatchRecord.id),
            ).group_by(
                HistoricalMatchRecord.league_key,
                HistoricalMatchRecord.validation_status,
            ).all()
            counts = {}
            for league, validation, count in grouped:
                if league not in counts:
                    counts[league] = {"league_key": league, "accepted": 0, "quarantined": 0, "total_audit_rows": 0}
                counts[league]["total_audit_rows"] += int(count)
                if validation == "accepted":
                    counts[league]["accepted"] += int(count)
                else:
                    counts[league]["quarantined"] += int(count)
            history_counts = list(counts.values())
            trained_models = [
                {
                    "league_key": item.league_key,
                    "status": item.status,
                    "sample_count": item.sample_count,
                    "team_count": item.team_count,
                    "trained_at": item.trained_at.isoformat() if item.trained_at else None,
                }
                for item in db.query(LeagueModelArtifact).order_by(LeagueModelArtifact.league_key).all()
            ]
        return {
            "status": "connected" if not missing else "connected_missing_tables",
            "database_configured": bool(settings.database_url),
            "required_tables_present": not missing,
            "missing_tables": missing,
            "required_tables": sorted(required),
            "historical_progress": history_counts,
            "trained_models": trained_models,
        }
    except Exception as exc:
        return {
            "status": "connection_failed",
            "database_configured": bool(settings.database_url),
            "error_type": type(exc).__name__,
        }

@app.get("/v1/system/status")
def system_status(db: Session = Depends(get_db)):
    model_states = {key: get_league_model_status(db, key) for key in COLLECTION_LEAGUES}
    ready_model_count = sum(1 for item in model_states.values() if item.get("model_ready"))
    return {
        "version": "3.10.0",
        "environment": settings.app_env,
        "database_configured": bool(settings.database_url),
        "data_collection": {
            "mode": "public_multi_source_crawler",
            "crawler_excluded_providers": ["Sportradar website", "API-Football"],
            "authorized_api_providers": ["Sportradar Soccer API"],
            "training_import_is_separate_from_crawler_quarantine": True,
        },
        "prediction_engine": {"ready": ready_model_count > 0, "ready_leagues": ready_model_count, "multi_market_ready_leagues": sum(1 for item in model_states.values() if item.get("multi_market_ready")), "total_leagues": len(COLLECTION_LEAGUES), "note": "Score and totals modules require the latest league-specific multi-market training artifact; half-time/full-time, corners and set pieces remain unavailable until verified training data exists."},
        "prediction_allowed": None,
        "prediction_permission": {
            "scope": "per_match",
            "status": "requires_match_check",
            "note": "Global status cannot authorize every fixture. Each match is checked independently by the verified fresh pre-match snapshot and league-model gates when /v1/predictions is called.",
        },
    }

@app.get("/v1/providers/sportradar/test-connection")
@app.post("/v1/providers/sportradar/test-connection")
async def test_sportradar_connection():
    """Run one server-side, authenticated read-only catalog request; throttled to protect quota."""
    global _last_sportradar_test_at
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


@app.get("/v1/providers/sportradar/coverage-check")
async def sportradar_coverage_check():
    """One-request catalog lookup for the configured target adult men's competitions."""
    global _last_sportradar_coverage_at
    if not settings.sportradar_api_key:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured",
            "message": "SPORTRADAR_API_KEY is not configured in Render.",
        })
    now = time.monotonic()
    remaining = SPORTRADAR_TEST_COOLDOWN_SECONDS - (now - _last_sportradar_coverage_at)
    if remaining > 0:
        raise HTTPException(status_code=429, detail={
            "status": "cooldown",
            "retry_after_seconds": int(remaining) + 1,
            "message": "Coverage check is rate-limited to one request per minute.",
        })
    _last_sportradar_coverage_at = now
    try:
        client = SportradarClient()
        competitions = await client.fetch_competitions()
        result = client.summarize_target_competitions(competitions)
        return {"status": "catalog_checked", "provider": "sportradar", **result}
    except ProviderNotConfigured:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured", "message": "SPORTRADAR_API_KEY is not configured."
        }) from None
    except SportradarAPIError as exc:
        code = 504 if exc.category == "timeout" else 429 if exc.category == "rate_limit" else 502
        raise HTTPException(status_code=code, detail={
            "status": "failed", "category": exc.category,
            "upstream_status": exc.status_code, "message": str(exc),
        }) from None


@app.get("/v1/providers/sportradar/seasons-check")
async def sportradar_seasons_check():
    """Check season-feed access for the configured target adult men's competitions."""
    global _last_sportradar_seasons_at
    if not settings.sportradar_api_key:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured",
            "message": "SPORTRADAR_API_KEY is not configured in Render.",
        })

    now = time.monotonic()
    cooldown_seconds = 300
    remaining = cooldown_seconds - (now - _last_sportradar_seasons_at)
    if remaining > 0:
        raise HTTPException(status_code=429, detail={
            "status": "cooldown",
            "retry_after_seconds": int(remaining) + 1,
            "message": "Season access check is limited to one run every five minutes.",
        })

    _last_sportradar_seasons_at = now
    targets = {
        "EPL": {"name": "Premier League", "competition_id": "sr:competition:17"},
        "LALIGA": {"name": "LaLiga", "competition_id": "sr:competition:8"},
        "SERIE_A": {"name": "Serie A", "competition_id": "sr:competition:23"},
        "BUNDESLIGA": {"name": "Bundesliga", "competition_id": "sr:competition:35"},
        "LIGUE_1": {"name": "Ligue 1", "competition_id": "sr:competition:34"},
        "J_LEAGUE": {"name": "J1 League", "competition_id": "sr:competition:196"},
        "A_LEAGUE_MEN": {"name": "A-League", "competition_id": "sr:competition:136"},
        "EFL_CHAMPIONSHIP": {"name": "EFL Championship", "competition_id": "sr:competition:18"},
    }

    client = SportradarClient()
    results = {}
    requests_made = 0
    rate_limited = False
    for key, target in targets.items():
        if rate_limited:
            results[key] = {
                **target, "status": "not_checked",
                "reason": "Skipped because Sportradar rate limit was reached.",
            }
            continue
        requests_made += 1
        try:
            data = await client.fetch_competition_seasons(target["competition_id"])
            results[key] = {**target, "status": "accessible", **data}
        except SportradarAPIError as exc:
            results[key] = {
                **target, "status": "failed", "category": exc.category,
                "upstream_status": exc.status_code, "message": str(exc),
            }
            if exc.category == "rate_limit":
                rate_limited = True
        except ProviderNotConfigured:
            raise HTTPException(status_code=503, detail={
                "status": "not_configured", "message": "SPORTRADAR_API_KEY is not configured."
            }) from None

    accessible = sum(1 for item in results.values() if item["status"] == "accessible")
    return {
        "status": "seasons_checked",
        "provider": "sportradar",
        "access_level": client.access_level,
        "requests_made": requests_made,
        "accessible_leagues": accessible,
        "total_leagues": len(targets),
        "leagues": results,
        "validation_scope": "season catalog access only; schedules, teams, lineups and match feeds remain untested",
    }


@app.get("/v1/providers/sportradar/seasons-check/{league_key}")
async def sportradar_single_league_seasons_check(league_key: str):
    """Check season-feed access for exactly one configured adult men's league."""
    global _last_sportradar_single_season_at
    if not settings.sportradar_api_key:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured",
            "message": "SPORTRADAR_API_KEY is not configured in Render.",
        })

    targets = {
        "EPL": {"name": "Premier League", "competition_id": "sr:competition:17"},
        "LALIGA": {"name": "LaLiga", "competition_id": "sr:competition:8"},
        "SERIE_A": {"name": "Serie A", "competition_id": "sr:competition:23"},
        "BUNDESLIGA": {"name": "Bundesliga", "competition_id": "sr:competition:35"},
        "LIGUE_1": {"name": "Ligue 1", "competition_id": "sr:competition:34"},
        "J_LEAGUE": {"name": "J1 League", "competition_id": "sr:competition:196"},
        "A_LEAGUE_MEN": {"name": "A-League", "competition_id": "sr:competition:136"},
        "EFL_CHAMPIONSHIP": {"name": "EFL Championship", "competition_id": "sr:competition:18"},
    }
    key = league_key.upper()
    target = targets.get(key)
    if target is None:
        raise HTTPException(status_code=400, detail={
            "status": "unsupported_league",
            "allowed_leagues": list(targets),
        })

    now = time.monotonic()
    cooldown_seconds = 60
    remaining = cooldown_seconds - (now - _last_sportradar_single_season_at)
    if remaining > 0:
        raise HTTPException(status_code=429, detail={
            "status": "cooldown",
            "retry_after_seconds": int(remaining) + 1,
            "message": "Single-league season check is limited to one upstream request per minute.",
        })

    _last_sportradar_single_season_at = now
    client = SportradarClient()
    try:
        data = await client.fetch_competition_seasons(target["competition_id"])
        return {
            "status": "accessible",
            "provider": "sportradar",
            "access_level": client.access_level,
            "league_key": key,
            **target,
            **data,
            "validation_scope": "one competition season catalog only; schedules, teams, lineups and match feeds remain untested",
        }
    except ProviderNotConfigured:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured", "message": "SPORTRADAR_API_KEY is not configured."
        }) from None
    except SportradarAPIError as exc:
        code = 504 if exc.category == "timeout" else 429 if exc.category == "rate_limit" else 502
        raise HTTPException(status_code=code, detail={
            "status": "failed",
            "league_key": key,
            "category": exc.category,
            "upstream_status": exc.status_code,
            "message": str(exc),
        }) from None


@app.get("/v1/providers/sportradar/schedules-check/{league_key}")
async def sportradar_single_league_schedule_check(league_key: str):
    """Check one known, date-current season schedule with a single bounded upstream request."""
    global _last_sportradar_schedule_at
    if not settings.sportradar_api_key:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured",
            "message": "SPORTRADAR_API_KEY is not configured in Render.",
        })
    targets = {
        "EPL": {"name": "Premier League", "season_id": "sr:season:140756", "season_name": "Premier League 26/27", "competition_id": "sr:competition:17"},
        "LALIGA": {"name": "LaLiga", "season_id": "sr:season:142176", "season_name": "LaLiga 26/27", "competition_id": "sr:competition:8"},
        "SERIE_A": {"name": "Serie A", "season_id": "sr:season:140782", "season_name": "Serie A 26/27", "competition_id": "sr:competition:23"},
        "BUNDESLIGA": {"name": "Bundesliga", "season_id": "sr:season:140768", "season_name": "Bundesliga 26/27", "competition_id": "sr:competition:35"},
        "LIGUE_1": {"name": "Ligue 1", "season_id": "sr:season:140780", "season_name": "Ligue 1 26/27", "competition_id": "sr:competition:34"},
        "J_LEAGUE": {"name": "J1 League", "season_id": "sr:season:142740", "season_name": "J1 League 26/27", "competition_id": "sr:competition:196"},
        "A_LEAGUE_MEN": {"name": "A-League", "season_id": "sr:season:144174", "season_name": "A-League 26/27", "competition_id": "sr:competition:136"},
        "EFL_CHAMPIONSHIP": {"name": "EFL Championship", "season_id": "sr:season:118699", "season_name": "EFL Championship 26/27", "competition_id": "sr:competition:18"},
    }
    key = league_key.upper()
    target = targets.get(key)
    if target is None:
        raise HTTPException(status_code=400, detail={
            "status": "unsupported_league", "allowed_leagues": list(targets),
        })
    now = time.monotonic()
    cooldown_seconds = 60
    remaining = cooldown_seconds - (now - _last_sportradar_schedule_at)
    if remaining > 0:
        raise HTTPException(status_code=429, detail={
            "status": "cooldown",
            "retry_after_seconds": int(remaining) + 1,
            "message": "Single-league schedule check is limited to one upstream request per minute.",
        })
    _last_sportradar_schedule_at = now
    client = SportradarClient()
    try:
        data = await client.fetch_season_schedule(target["season_id"], limit=10)
        return {
            "status": "accessible",
            "provider": "sportradar",
            "access_level": client.access_level,
            "league_key": key,
            **target,
            **data,
            "validation_scope": "one season schedule feed, first 10 events only; teams, lineups and detailed match statistics remain untested",
        }
    except ProviderNotConfigured:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured", "message": "SPORTRADAR_API_KEY is not configured."
        }) from None
    except SportradarAPIError as exc:
        code = 504 if exc.category == "timeout" else 429 if exc.category == "rate_limit" else 502
        raise HTTPException(status_code=code, detail={
            "status": "failed", "league_key": key, "category": exc.category,
            "upstream_status": exc.status_code, "message": str(exc),
        }) from None


@app.get("/v1/providers/sportradar/upcoming-check/{league_key}")
async def sportradar_upcoming_schedule_check(league_key: str):
    """Fetch a full bounded season schedule and return future scheduled, deduplicated events."""
    global _last_sportradar_upcoming_at
    if not settings.sportradar_api_key:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured",
            "message": "SPORTRADAR_API_KEY is not configured in Render.",
        })
    targets = {
        "EPL": {"name": "Premier League", "season_id": "sr:season:140756", "competition_id": "sr:competition:17"},
        "LALIGA": {"name": "LaLiga", "season_id": "sr:season:142176", "competition_id": "sr:competition:8"},
        "SERIE_A": {"name": "Serie A", "season_id": "sr:season:140782", "competition_id": "sr:competition:23"},
        "BUNDESLIGA": {"name": "Bundesliga", "season_id": "sr:season:140768", "competition_id": "sr:competition:35"},
        "LIGUE_1": {"name": "Ligue 1", "season_id": "sr:season:140780", "competition_id": "sr:competition:34"},
        "J_LEAGUE": {"name": "J1 League", "season_id": "sr:season:142740", "competition_id": "sr:competition:196"},
        "A_LEAGUE_MEN": {"name": "A-League", "season_id": "sr:season:144174", "competition_id": "sr:competition:136"},
        "EFL_CHAMPIONSHIP": {"name": "EFL Championship", "season_id": "sr:season:118699", "competition_id": "sr:competition:18"},
    }
    key = league_key.upper()
    target = targets.get(key)
    if target is None:
        raise HTTPException(status_code=400, detail={
            "status": "unsupported_league", "allowed_leagues": list(targets),
        })
    now = time.monotonic()
    remaining = 60 - (now - _last_sportradar_upcoming_at)
    if remaining > 0:
        raise HTTPException(status_code=429, detail={
            "status": "cooldown", "retry_after_seconds": int(remaining) + 1,
            "message": "Upcoming schedule check is limited to one upstream request per minute.",
        })
    _last_sportradar_upcoming_at = now
    from datetime import datetime, timezone
    client = SportradarClient()
    try:
        data = await client.fetch_season_schedule(target["season_id"], limit=1000)
        observed_at = datetime.now(timezone.utc)
        seen = set()
        upcoming = []
        duplicate_count = 0
        excluded_status_counts = {}
        invalid_time_count = 0
        for match in data["matches"]:
            event_id = match.get("sport_event_id")
            if not event_id or event_id in seen:
                duplicate_count += 1
                continue
            seen.add(event_id)
            status = str(match.get("status") or "").lower()
            if status not in {"not_started", "scheduled"}:
                excluded_status_counts[status or "missing"] = excluded_status_counts.get(status or "missing", 0) + 1
                continue
            try:
                kickoff = datetime.fromisoformat(str(match.get("start_time")).replace("Z", "+00:00"))
                if kickoff.tzinfo is None:
                    kickoff = kickoff.replace(tzinfo=timezone.utc)
            except (TypeError, ValueError):
                invalid_time_count += 1
                continue
            if kickoff <= observed_at:
                continue
            upcoming.append(match)
        upcoming.sort(key=lambda item: item["start_time"])
        count = data["returned_match_count"]
        return {
            "status": "accessible", "provider": "sportradar",
            "access_level": client.access_level, "league_key": key,
            **target, "generated_at": data["generated_at"],
            "observed_at": observed_at.isoformat(),
            "season_events_returned": count,
            "upcoming_match_count": len(upcoming),
            "upcoming_matches": upcoming,
            "duplicate_or_missing_id_count": duplicate_count,
            "excluded_status_counts": excluded_status_counts,
            "invalid_time_count": invalid_time_count,
            "may_be_truncated": count >= 1000,
            "validation_scope": "one season schedule request, up to 1000 events; returns only future events with not_started/scheduled status; team, lineup, injury, odds and detailed statistics feeds remain untested",
        }
    except ProviderNotConfigured:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured", "message": "SPORTRADAR_API_KEY is not configured."
        }) from None
    except SportradarAPIError as exc:
        code = 504 if exc.category == "timeout" else 429 if exc.category == "rate_limit" else 502
        raise HTTPException(status_code=code, detail={
            "status": "failed", "league_key": key, "category": exc.category,
            "upstream_status": exc.status_code, "message": str(exc),
        }) from None


@app.get("/v1/models/status/{league_key}")
def model_status_for_league(league_key: str, db: Session = Depends(get_db)):
    key = league_key.strip().upper()
    if key not in LEAGUES:
        raise HTTPException(status_code=404, detail="Unknown league key")
    return {
        "status": "model_status",
        "league_key": key,
        **get_league_model_status(db, key),
    }


@app.get("/v1/models/status")
def model_status(db: Session = Depends(get_db)):
    """Return readiness for each independently trained league model."""
    statuses = {key: get_league_model_status(db, key) for key in COLLECTION_LEAGUES}
    ready = sum(1 for item in statuses.values() if item.get("model_ready"))
    return {
        "status": "model_status",
        "ready_leagues": ready,
        "total_leagues": len(LEAGUES),
        "models": statuses,
        "prediction_scope": "per-league module readiness; each match still requires verified fresh pre-match data",
        "multi_market_ready_leagues": sum(1 for item in statuses.values() if item.get("multi_market_ready")),
        "market_modules": {key: item.get("modules", {}) for key, item in statuses.items()},
    }


_model_retrain_all_errors: list[dict[str, str]] = []


def _run_all_models_synchronously() -> dict:
    """Train all leagues in this request and hold a PostgreSQL advisory lock across commits."""
    global _model_retrain_all_running
    _model_retrain_all_errors.clear()
    lock_key = 731104281
    with engine.connect() as connection:
        lock_acquired = False
        try:
            if connection.dialect.name == "postgresql":
                lock_acquired = bool(connection.execute(
                    text("SELECT pg_try_advisory_lock(:lock_key)"),
                    {"lock_key": lock_key},
                ).scalar())
                if not lock_acquired:
                    raise HTTPException(status_code=409, detail={"status": "training_already_running"})
            with Session(bind=connection) as training_db:
                for key in COLLECTION_LEAGUES:
                    try:
                        result = train_league_model(training_db, key)
                        if result.get("status") != "trained":
                            _model_retrain_all_errors.append({
                                "league_key": key,
                                "error": f"Training did not complete: {result.get('status', 'unknown_status')}",
                            })
                    except Exception as exc:
                        training_db.rollback()
                        _model_retrain_all_errors.append({
                            "league_key": key,
                            "error": f"{type(exc).__name__}: {exc}",
                        })
                        logger.exception("Multi-market retraining failed for league %s", key)
                _model_retrain_all_running = False
                return retrain_all_models_status(training_db)
        finally:
            if lock_acquired:
                connection.execute(
                    text("SELECT pg_advisory_unlock(:lock_key)"),
                    {"lock_key": lock_key},
                )
                connection.commit()


@app.get("/v1/models/retrain-all")
def retrain_all_models_status(db: Session = Depends(get_db)):
    """Deployment readiness and durable per-league progress for provider-free retraining."""
    statuses = {key: get_league_model_status(db, key) for key in LEAGUES}
    ready = [
        key for key, item in statuses.items()
        if item.get("model_version") == "fapro-softmax-1.3-kickoff-grouped"
        and item.get("multi_market_ready") is True
    ]
    quality_ready = [
        key for key, item in statuses.items()
        if item.get("multi_market_ready") is True
        and item.get("quality_status") == "validated_better_than_prevalence_baseline"
        and isinstance(item.get("metrics"), dict)
        and item["metrics"].get("prevalence_baseline_brier_score") is not None
    ]
    market_quality_ready = [
        key for key, item in statuses.items()
        if isinstance(item.get("metrics"), dict)
        and all(
            isinstance(item["metrics"].get(field), dict)
            and item["metrics"][field].get("prevalence_baseline_brier_score") is not None
            and item["metrics"][field].get("quality_status") == "validated_better_than_prevalence_baseline"
            for field in (
                "goal_margin_validation", "home_goal_validation",
                "away_goal_validation", "total_goal_validation",
            )
        )
    ]
    state = (
        "running" if _model_retrain_all_running
        else "completed" if len(ready) == len(LEAGUES) and len(quality_ready) == len(LEAGUES)
        and len(market_quality_ready) == len(LEAGUES) and not _model_retrain_all_errors
        else "partial" if ready
        else "not_started"
    )
    return {
        "deployment_ready": True,
        "deployment_revision": "fapro-3.10-multimarket-r16",
        "deployment_commit": os.getenv("RENDER_GIT_COMMIT"),
        "status": state,
        "target_model_version": "fapro-softmax-1.3-kickoff-grouped",
        "multi_market_ready_leagues": len(ready),
        "quality_ready_leagues": len(quality_ready),
        "market_quality_ready_leagues": len(market_quality_ready),
        "total_leagues": len(COLLECTION_LEAGUES),
        "ready_leagues": ready,
        "models": statuses,
        "provider_requests_made": 0,
        "training_errors": list(_model_retrain_all_errors),
    }


@app.post("/v1/models/retrain-all", status_code=200)
def retrain_all_models(
    x_collection_token: str | None = Header(default=None),
):
    """Run authenticated provider-free training synchronously; return only after commits."""
    global _model_retrain_all_running
    expected_token = settings.fap_collection_token or settings.sportradar_test_token
    if not expected_token or not x_collection_token or not secrets.compare_digest(x_collection_token, expected_token):
        raise HTTPException(status_code=401, detail={"status": "unauthorized"})
    if _model_retrain_all_running:
        raise HTTPException(status_code=409, detail={"status": "training_already_running"})
    _model_retrain_all_running = True
    try:
        return _run_all_models_synchronously()
    finally:
        _model_retrain_all_running = False

_model_retrain_all_running = False


def _train_single_league_synchronously(key: str) -> dict:
    """Train one league while holding a database-level lock for this operation."""
    lock_key = 731104281
    with engine.connect() as connection:
        lock_acquired = False
        try:
            if connection.dialect.name == "postgresql":
                lock_acquired = bool(connection.execute(
                    text("SELECT pg_try_advisory_lock(:lock_key)"),
                    {"lock_key": lock_key},
                ).scalar())
                if not lock_acquired:
                    raise HTTPException(status_code=409, detail={"status": "training_already_running"})
            with Session(bind=connection) as training_db:
                result = train_league_model(training_db, key)
                model_status = get_league_model_status(training_db, key)
                return {
                    "status": result.get("status"),
                    "league_key": key,
                    "training_result": result,
                    "model": model_status,
                    "deployment_commit": os.getenv("RENDER_GIT_COMMIT"),
                }
        finally:
            if lock_acquired:
                connection.execute(
                    text("SELECT pg_advisory_unlock(:lock_key)"),
                    {"lock_key": lock_key},
                )
                connection.commit()


@app.post("/v1/models/retrain/{league_key}", status_code=200)
def retrain_one_league(
    league_key: str,
    x_collection_token: str | None = Header(default=None),
):
    """Authenticated synchronous retraining for one league, safe to run as a short job."""
    expected_token = settings.fap_collection_token or settings.sportradar_test_token
    if not expected_token or not x_collection_token or not secrets.compare_digest(x_collection_token, expected_token):
        raise HTTPException(status_code=401, detail={"status": "unauthorized"})
    key = league_key.upper()
    if key not in LEAGUES:
        raise HTTPException(status_code=400, detail={"status": "unsupported_league", "allowed_leagues": list(LEAGUES)})
    return _train_single_league_synchronously(key)


@app.post("/v1/models/{league_key}/train")
def train_model(league_key: str, db: Session = Depends(get_db)):
    """Train one league model from accepted, evidence-verified completed history."""
    global _last_model_train_at
    key = league_key.upper()
    if key not in LEAGUES:
        raise HTTPException(status_code=400, detail={"status": "unsupported_league", "allowed_leagues": list(LEAGUES)})
    now = time.monotonic()
    remaining = MODEL_TRAIN_COOLDOWN_SECONDS - (now - _last_model_train_at)
    if remaining > 0:
        raise HTTPException(status_code=429, detail={
            "status": "cooldown", "retry_after_seconds": int(remaining) + 1,
            "message": "Model training is rate-limited to one league every five minutes.",
        })
    _last_model_train_at = now
    try:
        result = train_league_model(db, key)
    except Exception:
        db.rollback()
        raise
    if result.get("status") == "insufficient_verified_history":
        return result
    return result


_RESULT_RECONCILE_COOLDOWN_SECONDS = 6 * 60 * 60
_last_result_reconcile_at = 0.0


@app.post("/v1/results/reconcile")
async def reconcile_official_results(
    x_collection_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    """Import official completed results from bounded adult-league Sportradar schedules."""
    global _last_result_reconcile_at
    expected_token = settings.fap_collection_token or settings.sportradar_test_token
    if not expected_token or not x_collection_token or not secrets.compare_digest(x_collection_token, expected_token):
        raise HTTPException(status_code=401, detail={"status": "unauthorized"})
    if not settings.sportradar_api_key:
        raise HTTPException(status_code=503, detail={"status": "not_configured", "provider": "sportradar"})
    remaining = _RESULT_RECONCILE_COOLDOWN_SECONDS - (time.monotonic() - _last_result_reconcile_at)
    if remaining > 0:
        raise HTTPException(status_code=429, detail={
            "status": "cooldown",
            "retry_after_seconds": int(remaining) + 1,
            "message": "Full seven-league result reconciliation is limited to once every six hours.",
        })

    targets = {
        "EPL": "sr:season:140756",
        "LALIGA": "sr:season:142176",
        "SERIE_A": "sr:season:140782",
        "BUNDESLIGA": "sr:season:140768",
        "LIGUE_1": "sr:season:140780",
        "J_LEAGUE": "sr:season:142740",
        "A_LEAGUE_MEN": "sr:season:144174",
    }
    _last_result_reconcile_at = time.monotonic()
    client = SportradarClient()
    observed_at = datetime.now(timezone.utc)
    report = {
        "status": "completed_with_possible_partial_coverage",
        "provider": "sportradar",
        "observed_at": observed_at.isoformat(),
        "provider_requests_planned": len(targets),
        "provider_requests_made": 0,
        "inserted": 0,
        "already_present": 0,
        "quarantined_conflicts": 0,
        "leagues": {},
        "production_model_changed": False,
    }

    for league_key, season_id in targets.items():
        try:
            schedule = await client.fetch_season_schedule(season_id, limit=1000)
            report["provider_requests_made"] += 1
            extracted = extract_official_results(league_key, season_id, schedule, observed_at=observed_at)
            league_report = {
                "status": "processed",
                "schedule_rows": len(schedule.get("matches", [])),
                "accepted_candidates": extracted["accepted_candidate_count"],
                "inserted": 0,
                "already_present": 0,
                "quarantined_conflicts": 0,
                "excluded": extracted["excluded"],
                "in_feed_conflicts": extracted["conflicts"],
            }
            for candidate in extracted["accepted_candidates"]:
                existing = (
                    db.query(HistoricalMatchRecord)
                    .filter(
                        HistoricalMatchRecord.league_key == league_key,
                        HistoricalMatchRecord.provider_match_id == candidate["provider_match_id"],
                    )
                    .order_by(HistoricalMatchRecord.id.desc())
                    .first()
                )
                candidate_kickoff = datetime.fromisoformat(candidate["kickoff_utc"])
                existing_kickoff = existing.kickoff_utc if existing else None
                if existing_kickoff and existing_kickoff.tzinfo is None:
                    existing_kickoff = existing_kickoff.replace(tzinfo=timezone.utc)
                exact_existing_result = bool(
                    existing
                    and existing.home_team_id == candidate["home_team_id"]
                    and existing.away_team_id == candidate["away_team_id"]
                    and existing_kickoff == candidate_kickoff
                    and existing.home_score == candidate["home_score"]
                    and existing.away_score == candidate["away_score"]
                )
                if (
                    exact_existing_result
                    and existing.validation_status == "accepted"
                    and existing.evidence_status == "official_confirmed"
                ):
                    league_report["already_present"] += 1
                    report["already_present"] += 1
                    continue

                # A matching user-screenshot record can be supplemented by an
                # independent official provider record; only mismatched values conflict.
                is_conflict = existing is not None and not exact_existing_result
                reasons = ["provider_event_result_or_identity_conflicts_with_existing_record"] if is_conflict else []
                db.add(HistoricalMatchRecord(
                    league_key=league_key,
                    dataset_key=season_id,
                    provider_match_id=candidate["provider_match_id"],
                    kickoff_utc=candidate_kickoff,
                    home_team_id=candidate["home_team_id"],
                    home_team=candidate["home_team"],
                    away_team_id=candidate["away_team_id"],
                    away_team=candidate["away_team"],
                    home_score=candidate["home_score"],
                    away_score=candidate["away_score"],
                    match_status=candidate["match_status"],
                    source=candidate["source"],
                    evidence_status="official_conflict_quarantined" if is_conflict else candidate["evidence_status"],
                    validation_status="quarantined" if is_conflict else candidate["validation_status"],
                    quarantine_reasons=reasons,
                    record_fingerprint=candidate["record_fingerprint"],
                    raw_record=candidate["raw_record"],
                    observed_at=observed_at,
                ))
                if is_conflict:
                    league_report["quarantined_conflicts"] += 1
                    report["quarantined_conflicts"] += 1
                else:
                    league_report["inserted"] += 1
                    report["inserted"] += 1

                db.query(Match).filter(
                    Match.league_key == league_key,
                    Match.provider_match_id == candidate["provider_match_id"],
                ).update({"status": candidate["match_status"]}, synchronize_session=False)

            report["leagues"][league_key] = league_report
            db.commit()
        except (ProviderNotConfigured, SportradarAPIError) as exc:
            db.rollback()
            report["leagues"][league_key] = {
                "status": "unavailable",
                "error_category": getattr(exc, "category", "not_configured"),
                "message": str(exc),
            }
        except Exception as exc:
            db.rollback()
            logger.exception("Official result reconciliation failed for %s", league_key)
            report["leagues"][league_key] = {"status": "failed", "error_type": type(exc).__name__}

    failed = [key for key, value in report["leagues"].items() if value["status"] != "processed"]
    report["failed_leagues"] = failed
    if failed:
        report["status"] = "partial"
    return report


@app.get("/v1/leagues")
def leagues():
    return LEAGUES


@app.get("/v1/matches/ready")
def ready_matches(db: Session = Depends(get_db)):
    """List preloaded upcoming fixtures that pass the same freshness gate as prediction."""
    now = datetime.now(timezone.utc)
    candidates = (
        db.query(Match)
        .filter(
            Match.is_adult_competition.is_(True),
            Match.status.in_(["scheduled", "not_started"]),
            Match.kickoff_utc.is_not(None),
            Match.kickoff_utc > now,
        )
        .order_by(Match.kickoff_utc.asc())
        .limit(100)
        .all()
    )
    ready = []
    required_sections = {"fixture", "recent_form", "team_statistics"}
    for match in candidates:
        snapshots = (
            db.query(DataSnapshot)
            .filter(
                DataSnapshot.match_id == match.id,
                DataSnapshot.source_status == "verified",
            )
            .order_by(DataSnapshot.captured_at.desc())
            .limit(10)
            .all()
        )
        selected = None
        for snapshot in snapshots:
            payload = snapshot.payload if isinstance(snapshot.payload, dict) else {}
            if payload.get("snapshot_scope") != "pre_match_baseline":
                continue
            if payload.get("prediction_scope") != "limited_1x2_historical_baseline":
                continue
            if not required_sections.issubset(set(payload.get("verified_sections") or [])):
                continue
            if not isinstance(payload.get("squad_status"), dict) or not payload["squad_status"].get("status"):
                continue
            if not isinstance(payload.get("lineup_status"), dict) or not payload["lineup_status"].get("status"):
                continue
            try:
                observed = datetime.fromisoformat(str(payload.get("observed_at")).replace("Z", "+00:00"))
            except (TypeError, ValueError):
                continue
            if observed.tzinfo is None or observed.utcoffset() is None:
                continue
            age = (now - observed.astimezone(timezone.utc)).total_seconds()
            if 0 <= age <= 6 * 60 * 60:
                selected = snapshot
                break
        if selected is None:
            continue
        ready.append({
            "match_id": match.id,
            "league_key": match.league_key,
            "home_team": match.home_team,
            "away_team": match.away_team,
            "kickoff_utc": match.kickoff_utc.isoformat(),
            "provider_match_id": match.provider_match_id,
            "snapshot_id": selected.id,
            "snapshot_captured_at": selected.captured_at.isoformat(),
            "prediction_scope": "limited_1x2_historical_baseline",
            "data_readiness": "verified_pre_match_snapshot",
            "prediction_eligibility": "checked_at_prediction_run",
        })
    return {"status": "ok", "count": len(ready), "matches": ready}

@app.post("/v1/matches/{match_id}/sync-fixture")
async def sync_match_fixture(match_id: int, db: Session = Depends(get_db)):
    """Match the entered fixture to one exact official future schedule row and freeze a verified snapshot."""
    global _last_fixture_sync_at
    match = db.get(Match, match_id)
    if match is None:
        raise HTTPException(status_code=404, detail="Match not found.")
    targets = {
        "EPL": "sr:season:140756",
        "LALIGA": "sr:season:142176",
        "SERIE_A": "sr:season:140782",
        "BUNDESLIGA": "sr:season:140768",
        "LIGUE_1": "sr:season:140780",
        "J_LEAGUE": "sr:season:142740",
        "A_LEAGUE_MEN": "sr:season:144174",
        "EFL_CHAMPIONSHIP": "sr:season:118699",
    }
    season_id = targets.get(match.league_key.upper())
    if not season_id:
        raise HTTPException(status_code=400, detail={"status": "unsupported_league"})
    if not match.is_adult_competition:
        raise HTTPException(status_code=400, detail={"status": "youth_competition_excluded"})
    remaining = FIXTURE_SYNC_COOLDOWN_SECONDS - (time.monotonic() - _last_fixture_sync_at)
    if remaining > 0:
        raise HTTPException(status_code=429, detail={
            "status": "cooldown", "retry_after_seconds": int(remaining) + 1,
            "message": "Fixture verification is limited to one provider request per minute.",
        })
    _last_fixture_sync_at = time.monotonic()
    client = SportradarClient()
    try:
        schedule = await client.fetch_season_schedule(season_id, limit=1000)
        observed_at = datetime.now(timezone.utc)
        matched = find_verified_upcoming_fixture(
            schedule, match.home_team, match.away_team, now=observed_at
        )
        if matched.get("status") != "verified":
            raise HTTPException(status_code=409, detail=matched)
        fixture = matched["fixture"]
        if match.kickoff_utc is not None:
            supplied = match.kickoff_utc
            if supplied.tzinfo is None:
                supplied = supplied.replace(tzinfo=timezone.utc)
            official = datetime.fromisoformat(fixture["kickoff_utc"].replace("Z", "+00:00"))
            if abs((supplied - official).total_seconds()) > 300:
                raise HTTPException(status_code=409, detail={
                    "status": "kickoff_conflict",
                    "message": "Entered kickoff differs from official schedule by more than five minutes.",
                    "official_kickoff_utc": fixture["kickoff_utc"],
                })
        match.provider_match_id = fixture["sport_event_id"]
        match.kickoff_utc = datetime.fromisoformat(fixture["kickoff_utc"].replace("Z", "+00:00"))
        match.status = fixture["match_status"]
        snapshot = DataSnapshot(
            match_id=match.id,
            source="Sportradar Soccer v4 season schedule",
            source_status="verified",
            captured_at=observed_at,
            payload={
                "sport_event_id": fixture["sport_event_id"],
                "kickoff_utc": fixture["kickoff_utc"],
                "home_team_id": fixture["home_team_id"],
                "home_team": fixture["home_team"],
                "away_team_id": fixture["away_team_id"],
                "away_team": fixture["away_team"],
                "match_status": fixture["match_status"],
                "start_time_confirmed": fixture["start_time_confirmed"],
                "coverage": fixture.get("coverage"),
                "provider_generated_at": fixture.get("provider_generated_at"),
                "observed_at": observed_at.isoformat(),
                "snapshot_scope": "official fixture identity, team order, kickoff and pre-match status only",
            },
            notes="Official fixture snapshot verified. Lineups, injuries, odds and detailed team/player statistics are not included in this schedule snapshot.",
        )
        db.add(snapshot)
        db.flush()

        # Persist event feeds separately as partial, unverified evidence.
        # Feed access alone must never satisfy the prediction quality gate.
        match_feeds = await client.fetch_match_data(fixture["sport_event_id"])

        # Build a usable, explicitly limited 1X2 baseline snapshot from
        # verified same-league results and exact provider team IDs.
        history_rows = (
            db.query(HistoricalMatchRecord)
            .filter(
                HistoricalMatchRecord.league_key == match.league_key,
                HistoricalMatchRecord.validation_status == "accepted",
                HistoricalMatchRecord.evidence_status.in_(["official_confirmed", "user_screenshot_confirmed"]),
                HistoricalMatchRecord.match_status.in_(["closed", "ended", "finished"]),
                HistoricalMatchRecord.home_score.is_not(None),
                HistoricalMatchRecord.away_score.is_not(None),
                HistoricalMatchRecord.kickoff_utc.is_not(None),
                HistoricalMatchRecord.kickoff_utc < datetime.fromisoformat(fixture["kickoff_utc"].replace("Z", "+00:00")),
            )
            .order_by(HistoricalMatchRecord.kickoff_utc.desc(), HistoricalMatchRecord.id.desc())
            .limit(1500)
            .all()
        )
        form_sections = {}
        team_statistics = {}
        for team_id in (fixture["home_team_id"], fixture["away_team_id"]):
            team_rows = []
            for row in history_rows:
                if row.home_team_id == team_id:
                    team_rows.append({
                        "points": 3 if row.home_score > row.away_score else 1 if row.home_score == row.away_score else 0,
                        "goals_for": row.home_score, "goals_against": row.away_score,
                    })
                elif row.away_team_id == team_id:
                    team_rows.append({
                        "points": 3 if row.away_score > row.home_score else 1 if row.home_score == row.away_score else 0,
                        "goals_for": row.away_score, "goals_against": row.home_score,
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

        if len(form_sections) == 2:
            baseline_snapshot = DataSnapshot(
                match_id=match.id,
                source="Sportradar fixture plus verified same-league historical results",
                source_status="verified",
                captured_at=datetime.now(timezone.utc),
                payload={
                    "snapshot_scope": "pre_match_baseline",
                    "observed_at": datetime.now(timezone.utc).isoformat(),
                    "sport_event_id": fixture["sport_event_id"],
                    "fixture": fixture,
                    "recent_form": form_sections,
                    "team_statistics": team_statistics,
                    "squad_status": {
                        "status": "not_covered",
                        "detail": "Configured provider feed does not supply verified injury/suspension status in this workflow.",
                    },
                    "lineup_status": {
                        "status": "not_yet_confirmed_or_unavailable",
                        "feed_status": match_feeds.get("feeds", {}).get("lineups", {}).get("status"),
                        "detail": "No confirmed starting XI is asserted by this baseline.",
                    },
                    "verified_sections": ["fixture", "recent_form", "team_statistics"],
                    "prediction_scope": "limited_1x2_historical_baseline",
                    "limitations": ["injuries_not_verified", "lineups_not_confirmed", "odds_not_included"],
                },
                notes="Limited 1X2 baseline only. Explicitly excludes unverified squad and lineup information.",
            )
            db.add(baseline_snapshot)

        detail_snapshot = DataSnapshot(
            match_id=match.id,
            source="Sportradar Soccer v4 event summary and lineups",
            source_status="unverified",
            captured_at=datetime.now(timezone.utc),
            payload={
                **match_feeds,
                "snapshot_scope": "partial_match_feeds",
                "required_but_not_verified": [
                    "recent_form", "team_statistics", "squad_status", "lineup_status"
                ],
            },
            notes="Partial event feeds retained for review; not prediction eligible.",
        )
        db.add(detail_snapshot)
        db.commit()
        db.refresh(snapshot)
        db.refresh(detail_snapshot)
        return {
            "status": "verified",
            "match_feeds_status": match_feeds.get("status"),
            "match_feeds_snapshot_id": detail_snapshot.id,
            "match_id": match.id,
            "sport_event_id": match.provider_match_id,
            "snapshot_id": snapshot.id,
            "source_status": snapshot.source_status,
            "fixture": fixture,
            "missing_data": ["lineups", "injuries", "odds", "detailed_team_player_statistics"],
        }
    except HTTPException:
        raise
    except ProviderNotConfigured:
        db.rollback()
        raise HTTPException(status_code=503, detail={"status": "not_configured", "message": "SPORTRADAR_API_KEY is not configured."}) from None
    except SportradarAPIError as exc:
        db.rollback()
        code = 504 if exc.category == "timeout" else 429 if exc.category == "rate_limit" else 502
        raise HTTPException(status_code=code, detail={
            "status": "failed", "category": exc.category,
            "upstream_status": exc.status_code, "message": str(exc),
        }) from None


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

@app.get("/v1/matches/{match_id}/market-comparison")
def match_market_comparison(match_id: int, db: Session = Depends(get_db)):
    """Return only timestamp-verified, fresh pre-kickoff Asian handicap quotes."""
    match = db.get(Match, match_id)
    if not match:
        raise HTTPException(status_code=404, detail="Match not found.")
    if not match.kickoff_utc:
        return {"status": "missing_fixture_time", "match_id": match_id, "quotes": [],
                "plates": {"jingcai": {"status": "not_connected"},
                           "beidan": {"status": "not_connected"},
                           "bet365": {"status": "missing"}}}
    match_key = canonical_match_key(match.league_key, {
        "home_team": match.home_team, "away_team": match.away_team,
        "kickoff_utc": match.kickoff_utc.isoformat(),
    })
    now = datetime.now(timezone.utc)
    rows = db.query(OddsMarketSnapshot).filter(
        OddsMarketSnapshot.league_key == match.league_key,
        OddsMarketSnapshot.canonical_match_key == match_key,
        OddsMarketSnapshot.market_type == "asian_handicap",
        OddsMarketSnapshot.is_pre_kickoff.is_(True),
        OddsMarketSnapshot.snapshot_stage == "latest_pre_match",
        OddsMarketSnapshot.quality_status == "accessible",
    ).order_by(OddsMarketSnapshot.captured_at.desc()).all()
    quotes = []
    seen = set()
    for row in rows:
        raw = row.raw_payload if isinstance(row.raw_payload, dict) else {}
        quote_stamp = raw.get("source_quote_timestamp")
        if not quote_stamp:
            continue
        try:
            quoted_at = datetime.fromisoformat(str(quote_stamp).replace("Z", "+00:00"))
            if quoted_at.tzinfo is None:
                quoted_at = quoted_at.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        age_minutes = (now - quoted_at.astimezone(timezone.utc)).total_seconds() / 60
        if age_minutes < -2 or age_minutes > 30:
            continue
        # Historical/static files and scrape-time-only observations are not live prices.
        if row.source_name != "SportMonks odds and match detail":
            continue
        key = (row.bookmaker.casefold(), row.handicap_line or "")
        if key in seen:
            continue
        seen.add(key)
        quotes.append({
            "source": row.source_name, "bookmaker": row.bookmaker,
            "market_type": row.market_type, "handicap_line": row.handicap_line,
            "home_odds": (row.decimal_odds or {}).get("home"),
            "away_odds": (row.decimal_odds or {}).get("away"),
            "snapshot_stage": row.snapshot_stage,
            "source_quote_timestamp": quoted_at.astimezone(timezone.utc).isoformat(),
            "captured_at": row.captured_at.isoformat() if row.captured_at else None,
            "age_minutes": round(max(0, age_minutes), 1),
            "quality_status": row.quality_status,
        })
    quotes.sort(key=lambda item: (item["bookmaker"].casefold(), float(item["handicap_line"] or 0)))
    bet365 = [item for item in quotes if item["bookmaker"].casefold().replace(" ", "") == "bet365"]
    return {
        "status": "live" if quotes else "no_fresh_timestamped_quotes",
        "match_id": match_id, "league_key": match.league_key,
        "match": {"home_team": match.home_team, "away_team": match.away_team,
                  "kickoff_utc": match.kickoff_utc.isoformat()},
        "freshness_limit_minutes": 30,
        "bookmaker_count": len({item["bookmaker"] for item in quotes}),
        "quotes": quotes,
        "plates": {
            "jingcai": {"status": "not_connected", "detail": "竞彩官方赔率源尚未通过线上访问与比赛身份匹配验收。"},
            "beidan": {"status": "not_connected", "detail": "北单官方赔率源尚未通过线上访问与比赛身份匹配验收。"},
            "bet365": {"status": "live" if bet365 else "missing",
                       "quotes": bet365},
        },
        "note": "Only SportMonks bookmaker quote timestamps within 30 minutes are returned. No scrape time is substituted for bookmaker quote time.",
    }


@app.post("/v1/predictions")
def predict(payload: PredictionRequest, db: Session = Depends(get_db)):
    match = db.get(Match, payload.match_id)
    if not match:
        raise HTTPException(status_code=404, detail="Match not found.")
    result = run_prediction(db, match)
    if result["status"] != "completed":
        raise HTTPException(status_code=503, detail=result)
    return result
