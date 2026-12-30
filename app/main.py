# Trigger multi-market retraining workflow after queue recovery.
import asyncio
import time
import os
import secrets
import logging
import threading
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

from fastapi import FastAPI, Depends, HTTPException, Header
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session
from sqlalchemy import inspect, text, func, select
from app.config import settings
from app.database import Base, engine, get_db, SessionLocal
from app.models import Match, DataSnapshot, ModelRun, SportradarSeasonCatalog, OddsMarketSnapshot, TrainingJob, WorkerHeartbeat
from app.models_history import HistoricalMatchRecord  # register history table before create_all
from app.models_trained import LeagueModelArtifact  # register trained model artifacts
from app.services.league_model import train_league_model, get_league_model_status, MODEL_VERSION, MIN_TRAINING_MATCHES, MIN_RETRAIN_BATCH_MATCHES, count_training_eligible_matches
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

_DB_SCHEMA_READY = False
_DB_SCHEMA_LOCK = threading.Lock()


def _initialize_database_once():
    """Create tables and apply additive migrations after the database is reachable."""
    global _DB_SCHEMA_READY
    if _DB_SCHEMA_READY:
        return
    with _DB_SCHEMA_LOCK:
        if _DB_SCHEMA_READY:
            return
        Base.metadata.create_all(bind=engine)
        # create_all creates new tables but does not add columns to an existing table.
        # Keep this additive migration safe for both PostgreSQL and SQLite deployments.
        with engine.begin() as connection:
            table_names = set(inspect(connection).get_table_names())
            season_catalog_columns = (
                {column["name"] for column in inspect(connection).get_columns("sportradar_season_catalogs")}
                if "sportradar_season_catalogs" in table_names else set()
            )
            if "schedule_offsets" not in season_catalog_columns:
                connection.execute(text("ALTER TABLE sportradar_season_catalogs ADD COLUMN schedule_offsets JSON"))
            crawler_tables = set(inspect(connection).get_table_names())
            if "historical_match_records" in crawler_tables:
                history_columns = {column["name"] for column in inspect(connection).get_columns("historical_match_records")}
                if "training_eligible" not in history_columns:
                    connection.execute(text(
                        "ALTER TABLE historical_match_records "
                        "ADD COLUMN training_eligible BOOLEAN NOT NULL DEFAULT FALSE"
                    ))
                connection.execute(text(
                    "CREATE INDEX IF NOT EXISTS ix_history_league_training_eligible "
                    "ON historical_match_records (league_key, training_eligible)"
                ))
                # Match history complement joins use this exact canonical JSON key.
                # The expression index avoids scanning every historical row per league.
                connection.execute(text(
                    "CREATE INDEX IF NOT EXISTS ix_history_league_canonical_match_key "
                    "ON historical_match_records (league_key, (raw_record ->> 'canonical_match_key'))"
                ))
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
        _DB_SCHEMA_READY = True


# Local/test SQLite has no remote DNS dependency and may be initialized eagerly.
# Production PostgreSQL initialization is deferred to the retrying startup hook.
if engine.dialect.name == "sqlite":
    _initialize_database_once()


app = FastAPI(title="Football AI Pro", version="3.10.0")

@app.on_event("startup")
async def initialize_database_on_startup():
    """Do not crash the API process on a transient Render Postgres DNS outage."""
    for attempt in range(4):
        try:
            await asyncio.to_thread(_initialize_database_once)
            logger.info("database schema initialization complete")
            return
        except Exception as exc:
            wait_seconds = min(20, 3 * (2 ** attempt))
            logger.warning(
                "database startup initialization unavailable attempt=%s error=%s retry_in=%ss",
                attempt + 1, type(exc).__name__, wait_seconds,
            )
            if attempt < 3:
                await asyncio.sleep(wait_seconds)
    logger.error(
        "database remains unavailable after bounded startup retries; API stays alive and collection loop will retry"
    )
# Legacy provider routers and their startup schedulers are intentionally not mounted.
# Public multi-source web crawler is the sole collection entry point.
app.include_router(odds_fusion_experiment_router)
app.include_router(public_efl_import_router)
app.include_router(web_crawler_router)
# API-Football is the authorized secondary verification API; it is never scraped as a public website.
app.include_router(api_football_checks_router)


# Run all eight active adult men's league collectors inside the API service.
# GitHub-hosted runners are blocked by the public edge challenge on collection POSTs;
# a single in-service scheduler is therefore the authoritative collection trigger.
# Collections are awaited serially so they cannot overlap one another.
COLLECTION_LEAGUES = (
    "EPL", "EFL_CHAMPIONSHIP", "LALIGA", "SERIE_A",
    "BUNDESLIGA", "LIGUE_1", "J_LEAGUE", "A_LEAGUE_MEN",
)

# Model status and retraining cover the eight active adult men's target leagues.
MODEL_LEAGUES = ("EPL", "EFL_CHAMPIONSHIP", "LALIGA", "SERIE_A", "BUNDESLIGA", "LIGUE_1", "J_LEAGUE", "A_LEAGUE_MEN")
COLLECTION_INTERVAL_SECONDS = 300
MIN_PROMOTED_ROWS_FOR_AUTO_RETRAIN = MIN_RETRAIN_BATCH_MATCHES


async def _registered_collection_loop():
    # Historical complement runs as a separate bounded background task. Do not
    # hold up fresh multi-source collection until every legacy quarantine row
    # has been revisited; both tasks retain their own small database batches.
    complement_task = getattr(app.state, "historical_complement_task", None)
    if complement_task is not None:
        logger.info("historical complement remains active alongside network collection")
    # Start after the API has completed startup and database initialization.
    await asyncio.sleep(120)
    logger.info("public crawler background loop started")
    while True:
        if not settings.fap_collection_token:
            logger.error("public crawler not started: FAP_COLLECTION_TOKEN is not configured")
            return
        promoted_for_retrain = {}
        # Recover abandoned training leases before checking the global memory
        # gate. A dead worker can otherwise leave a durable job marked running
        # and suppress every league's collector until the lease expires.
        try:
            from app.worker import _recover_interrupted_jobs
            await asyncio.to_thread(_recover_interrupted_jobs)
        except Exception as recovery_exc:
            logger.warning(
                "training lease recovery before collection failed error=%s",
                type(recovery_exc).__name__,
            )
        # One database preflight per full collection pass. Retrying separately
        # for all eight leagues multiplied an outage into several minutes of
        # needless connection attempts and delayed recovery.
        database_ready = False
        for db_attempt in range(5):
            try:
                def check_database():
                    _initialize_database_once()
                    with SessionLocal() as db:
                        db.execute(text("SELECT 1"))
                await asyncio.to_thread(check_database)
                database_ready = True
                break
            except Exception as db_exc:
                wait_seconds = min(30, 3 * (2 ** db_attempt))
                logger.warning(
                    "public crawler database preflight failed attempt=%s error=%s retry_in=%ss",
                    db_attempt + 1, type(db_exc).__name__, wait_seconds,
                )
                if db_attempt < 4:
                    await asyncio.sleep(wait_seconds)
        if not database_ready:
            logger.error("public crawler collection pass deferred: database unavailable")
            await asyncio.sleep(30)
            continue

        database_lost = False
        for league_key in COLLECTION_LEAGUES:
            try:
                def run_collection(current_league=league_key):
                    return asyncio.run(collect_registered_sources(
                        current_league, dry_run=False,
                        x_collection_token=settings.fap_collection_token,
                    ))
                result = await asyncio.to_thread(run_collection)
                logger.info(
                    "public crawler league=%s status=%s gate_owner=%s sources=%s rows=%s odds=%s",
                    league_key, result.get("status"), result.get("memory_gate_owner"),
                    result.get("sources_attempted"), result.get("rows_seen"),
                    sum(int(item.get("odds_snapshots_stored", 0) or 0)
                        for item in result.get("source_results", [])),
                )
                promoted_count = int(result.get("history_promoted", 0) or 0)
                logger.info(
                    "public crawler promotion league=%s promoted=%s skipped_unverified=%s",
                    league_key, promoted_count,
                    result.get("history_skipped_quality", result.get("fixtures_skipped_unverified", 0)),
                )
                if promoted_count > 0:
                    promoted_for_retrain[league_key] = promoted_count
            except Exception as crawler_exc:
                logger.exception("public crawler failed for league=%s", league_key)
                if type(crawler_exc).__name__ == "OperationalError":
                    database_lost = True
                    break
        if database_lost:
            logger.error("public crawler pass stopped after database connection loss")
            await asyncio.sleep(30)
            continue
        for current_league, promoted_count in promoted_for_retrain.items():
            try:
                def queue_promoted_history(league=current_league):
                    with SessionLocal() as db:
                        job = _enqueue_training_job(
                            db, league, queue_after_active=True,
                        )
                        return job.id, job.status
                job_id, job_status = await asyncio.to_thread(queue_promoted_history)
                logger.info(
                    "crawler retrain queued league=%s promoted=%s job=%s status=%s",
                    current_league, promoted_count, job_id, job_status,
                )
            except Exception:
                logger.exception("crawler retrain queue failed league=%s", current_league)
        await asyncio.sleep(COLLECTION_INTERVAL_SECONDS)


async def _historical_complement_backfill():
    """Drain quarantine in small batches under a cross-instance PostgreSQL lease."""
    await asyncio.sleep(10)
    from app.services.crawler_training_bridge import promote_completed_crawler_history
    from app.services.web_crawler import CrawlerRecord

    # Prevent old/new Render instances from running overlapping backfills during deploys.
    advisory_lock_key = 730361002
    lock_connection = engine.connect()
    try:
        acquired = bool(lock_connection.execute(
            text("SELECT pg_try_advisory_lock(:lock_key)"),
            {"lock_key": advisory_lock_key},
        ).scalar())
        if not acquired:
            logger.info("historical complement skipped: another instance owns the database lease")
            return

        logger.info("historical complement backfill task started leagues=%s batch_size=10", len(COLLECTION_LEAGUES))

        def next_quarantine_batch(league_key: str, after_id: int):
            with SessionLocal() as db:
                # Target the 441 legacy quarantined history rows by their
                # canonical fixture keys. Do not spend the one-time complement
                # pass draining unrelated crawler rows before reaching them.
                legacy_fixture_keys = select(
                    HistoricalMatchRecord.raw_record["canonical_match_key"].as_string()
                ).where(
                    HistoricalMatchRecord.league_key == league_key,
                    HistoricalMatchRecord.validation_status == "quarantined",
                    HistoricalMatchRecord.training_eligible.is_(False),
                    HistoricalMatchRecord.raw_record["canonical_match_key"].as_string().is_not(None),
                )
                return db.scalars(
                    select(CrawlerRecord.id)
                    .where(
                        CrawlerRecord.league_key == league_key,
                        CrawlerRecord.status == "quarantined",
                        CrawlerRecord.canonical_match_key.in_(legacy_fixture_keys),
                        CrawlerRecord.payload["is_adult_competition"].as_boolean().is_(True),
                        # Historical-only archive rows are the target of this
                        # legacy-history repair; the bridge still enforces all
                        # pre-match timestamp and leakage restrictions.
                        CrawlerRecord.payload["match_status"].as_string().in_(("closed", "ended", "finished")),
                        CrawlerRecord.id > after_id,
                    )
                    .order_by(CrawlerRecord.id.asc())
                    .limit(10)
                ).all()

        for league_key in COLLECTION_LEAGUES:
            cursor_id = 0
            batches = 0
            totals = {"history_promoted": 0, "history_partial_enrichment": 0,
                      "history_skipped_quality": 0, "history_skipped_identity": 0}
            while batches < 1000:
                record_ids = None
                for attempt in range(3):
                    try:
                        record_ids = await asyncio.to_thread(next_quarantine_batch, league_key, cursor_id)
                        break
                    except Exception as exc:
                        logger.warning(
                            "historical complement batch lookup retry league=%s cursor=%s attempt=%s error=%s detail=%s",
                            league_key, cursor_id, attempt + 1, type(exc).__name__, str(exc)[:400],
                        )
                        await asyncio.sleep(5 * (attempt + 1))
                if record_ids is None:
                    logger.error("historical complement stopped after lookup failures league=%s cursor=%s", league_key, cursor_id)
                    break
                if not record_ids:
                    break

                next_cursor = max(int(item) for item in record_ids)
                result = None
                for attempt in range(3):
                    try:
                        result = await asyncio.to_thread(
                            promote_completed_crawler_history,
                            league_key,
                            record_ids=record_ids,
                        )
                        break
                    except Exception as exc:
                        logger.warning(
                            "historical complement batch retry league=%s cursor=%s attempt=%s error=%s detail=%s",
                            league_key, next_cursor, attempt + 1, type(exc).__name__, str(exc)[:400],
                        )
                        await asyncio.sleep(10 * (attempt + 1))
                if result is None:
                    logger.error(
                        "historical complement stopped after commit failures league=%s cursor=%s; batch remains retryable",
                        league_key, cursor_id,
                    )
                    break

                cursor_id = next_cursor
                batches += 1
                for name in totals:
                    totals[name] += int(result.get(name, 0) or 0)
                logger.info(
                    "historical complement batch league=%s batch=%s cursor=%s promoted=%s partial=%s skipped_quality=%s skipped_identity=%s",
                    league_key, batches, cursor_id,
                    result.get("history_promoted", 0),
                    result.get("history_partial_enrichment", 0),
                    result.get("history_skipped_quality", 0),
                    result.get("history_skipped_identity", 0),
                )
                await asyncio.sleep(0.5)

            logger.info(
                "historical complement league finished league=%s batches=%s cursor=%s promoted=%s partial=%s skipped_quality=%s skipped_identity=%s",
                league_key, batches, cursor_id, totals["history_promoted"],
                totals["history_partial_enrichment"], totals["history_skipped_quality"],
                totals["history_skipped_identity"],
            )
        logger.info("historical complement backfill task finished")
    finally:
        try:
            lock_connection.execute(
                text("SELECT pg_advisory_unlock(:lock_key)"),
                {"lock_key": advisory_lock_key},
            )
        finally:
            lock_connection.close()


@app.on_event("startup")
async def start_registered_collection():
    app.state.historical_complement_task = asyncio.create_task(_historical_complement_backfill())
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

.section-head{display:flex;align-items:flex-start;justify-content:space-between;gap:14px}.eyebrow{font-size:10px;letter-spacing:.16em;color:#7164e8;font-weight:900}.section-head h2{margin:5px 0}
.live-dot{font-size:11px;font-weight:750;border:1px solid #bcebdc;color:#168c69;border-radius:99px;padding:6px 10px;background:#edfbf6;white-space:nowrap}
.market-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:18px}.market-panel{background:#f7f9ff;border:1px solid #e3e9f5;border-radius:15px;padding:14px;min-width:0}
.market-panel label{font-size:12px;color:#43516c;margin:3px 0 8px}.market-panel small{display:block;font-size:11px;line-height:1.55;margin:7px 0 12px}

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
<header class="hero"><div class="hero-brand"><div class="hero-mark">⚽</div><h1>Football AI Pro <span style="font-weight:500;opacity:.78">3.10</span></h1></div><p>独立联赛模型 · 实时数据核验 · 赛前预测与盘口对照</p><span class="hero-tag">8个联赛 · 模型独立隔离</span></header>
<section class="card"><h2>系统状态</h2><div id="status" class="status">新版页面已加载，正在连接后端…</div><small>公开网站由爬虫采集；Sportradar 仅通过已配置的授权接口读取赛季目录与官方赛程，不抓取其网站；API-Football 暂不参与本轮映射。</small></section>
<section class="card"><h2>直接运行已核验比赛</h2>
<p><small>按北京时间显示已登记的成年职业赛程；赛前快照缺失的比赛会保留在列表中并标注待补齐，未通过预测门槛时不会输出虚假概率。</small></p>
<label for="readyDate">比赛日期（北京时间）</label><input id="readyDate" type="date">
<label>当日成年职业比赛（快照未齐全的比赛也会显示）</label><select id="readyMatch"><option value="">正在读取比赛赛程…</option></select>
<div class="grid"><button id="readyRefresh" type="button">刷新比赛列表</button><button id="readyRun" type="button" disabled>运行在线模型</button></div>
<div id="readyResult" class="status" style="margin-top:12px">等待加载。</div><div id="enrichmentResult" class="status" style="margin-top:12px">选择比赛后自动读取伤停、首发和盘口数据状态。</div></section>
<section class="card"><div class="section-head"><div><span class="eyebrow">本场比赛数据</span><h2>所选模型比赛实时盘口</h2><p class="muted">仅显示上方已核验比赛对应的自动采集盘口数据。</p></div><span class="live-dot">实时源核验</span></div>
<div id="liveMarketResult" class="market-result" aria-live="polite"><div class="empty-state">选择已核验比赛后，自动读取最近30分钟内带真实博彩公司来源报价时间的亚洲让球数据。</div></div>
<div class="market-actions"><button type="button" id="refreshLiveMarkets">刷新本场实时赔率</button><span class="fine-print">仅展示真实来源报价时间可核验的数据；缺失时明确标记，不进行人工补录。</span></div></section>

<p><small>安全规则：缺少已核验赛前数据或有效联赛模型时，系统会拒绝预测，不会展示模拟概率。</small></p>
<script>
const box=document.getElementById('status');
const readySel=document.getElementById('readyMatch'),readyOut=document.getElementById('readyResult'),readyRun=document.getElementById('readyRun'),readyRefresh=document.getElementById('readyRefresh'),readyDate=document.getElementById('readyDate'),enrichmentOut=document.getElementById('enrichmentResult');
let readyMatchesCache=[];
const LEAGUE_ZH={EPL:'英超',LALIGA:'西甲',SERIE_A:'意甲',BUNDESLIGA:'德甲',LIGUE_1:'法甲',J_LEAGUE:'日职',A_LEAGUE_MEN:'澳超',PRIMEIRA_LIGA:'葡超',EFL_CHAMPIONSHIP:'英冠'};
const TEAM_ZH={
'Arsenal':'阿森纳','Aston Villa':'阿斯顿维拉','Bournemouth':'伯恩茅斯','Brentford':'布伦特福德','Brighton & Hove Albion':'布莱顿','Brighton and Hove Albion':'布莱顿','Burnley':'伯恩利','Chelsea':'切尔西','Chelsea FC':'切尔西','Crystal Palace':'水晶宫','Everton':'埃弗顿','Fulham':'富勒姆','Leeds United':'利兹联','Liverpool':'利物浦','Manchester City':'曼城','Manchester United':'曼联','Newcastle United':'纽卡斯尔联','Nottingham Forest':'诺丁汉森林','Sunderland':'桑德兰','Tottenham Hotspur':'托特纳姆热刺','West Ham United':'西汉姆联','Wolverhampton Wanderers':'狼队',
'Alaves':'阿拉维斯','Athletic Club':'毕尔巴鄂竞技','Athletic Bilbao':'毕尔巴鄂竞技','Atletico Madrid':'马德里竞技','Atlético Madrid':'马德里竞技','Barcelona':'巴塞罗那','Celta Vigo':'塞尔塔','Elche':'埃尔切','Espanyol':'西班牙人','Getafe':'赫塔费','Girona':'赫罗纳','Levante':'莱万特','Mallorca':'马略卡','Osasuna':'奥萨苏纳','Rayo Vallecano':'巴列卡诺','Real Betis':'皇家贝蒂斯','Real Madrid':'皇家马德里','Real Sociedad':'皇家社会','Sevilla':'塞维利亚','Valencia':'瓦伦西亚','Villarreal':'比利亚雷亚尔',
'Atalanta':'亚特兰大','Bologna':'博洛尼亚','Cagliari':'卡利亚里','Como':'科莫','Cremonese':'克雷莫内塞','Fiorentina':'佛罗伦萨','Genoa':'热那亚','Inter':'国际米兰','Internazionale':'国际米兰','Juventus':'尤文图斯','Lazio':'拉齐奥','Lecce':'莱切','Milan':'AC米兰','AC Milan':'AC米兰','Napoli':'那不勒斯','Parma':'帕尔马','Pisa':'比萨','Roma':'罗马','Torino':'都灵','Udinese':'乌迪内斯','Sassuolo':'萨索洛',
'Augsburg':'奥格斯堡','Bayer Leverkusen':'勒沃库森','Bayern Munich':'拜仁慕尼黑','Bayern München':'拜仁慕尼黑','Borussia Dortmund':'多特蒙德','Borussia Mönchengladbach':'门兴格拉德巴赫','Eintracht Frankfurt':'法兰克福','Freiburg':'弗赖堡','Hamburger SV':'汉堡','Heidenheim':'海登海姆','Hoffenheim':'霍芬海姆','Mainz':'美因茨','RB Leipzig':'莱比锡','St Pauli':'圣保利','Union Berlin':'柏林联合','VfB Stuttgart':'斯图加特','Werder Bremen':'云达不来梅','Wolfsburg':'沃尔夫斯堡','FC Köln':'科隆',
'Lens':'朗斯','Lille':'里尔','Lorient':'洛里昂','Lyon':'里昂','Marseille':'马赛','Monaco':'摩纳哥','Nantes':'南特','Nice':'尼斯','Paris FC':'巴黎FC','Paris Saint-Germain':'巴黎圣日耳曼','PSG':'巴黎圣日耳曼','Rennes':'雷恩','Strasbourg':'斯特拉斯堡','Toulouse':'图卢兹','Auxerre':'欧塞尔','Angers':'昂热','Le Havre':'勒阿弗尔','Metz':'梅斯',
'Kashima Antlers':'鹿岛鹿角','Urawa Red Diamonds':'浦和红钻','浦和レッズ':'浦和红钻','Kawasaki Frontale':'川崎前锋','Yokohama F. Marinos':'横滨水手','Gamba Osaka':'大阪钢巴','Cerezo Osaka':'大阪樱花','FC Tokyo':'东京FC','Tokyo Verdy':'东京绿茵','Vissel Kobe':'神户胜利船','Sanfrecce Hiroshima':'广岛三箭','Nagoya Grampus':'名古屋鲸八','Kashiwa Reysol':'柏太阳神','Shonan Bellmare':'湘南比马','Avispa Fukuoka':'福冈黄蜂','Albirex Niigata':'新潟天鹅','Kyoto Sanga':'京都不死鸟','Machida Zelvia':'町田泽维亚','Jubilo Iwata':'磐田喜悦','Consadole Sapporo':'北海道札幌冈萨多',
'Birmingham City':'伯明翰城','Blackburn Rovers':'布莱克本流浪者','Bristol City':'布里斯托尔城','Charlton Athletic':'查尔顿竞技','Coventry City':'考文垂','Derby County':'德比郡','Hull City':'赫尔城','Ipswich Town':'伊普斯维奇','Leicester City':'莱斯特城','Middlesbrough':'米德尔斯堡','Millwall':'米尔沃尔','Norwich City':'诺维奇','Oxford United':'牛津联','Portsmouth':'朴茨茅斯','Preston North End':'普雷斯顿','Queens Park Rangers':'女王公园巡游者','QPR':'女王公园巡游者','Sheffield United':'谢菲尔德联','Sheffield Wednesday':'谢菲尔德星期三','Southampton':'南安普顿','Stoke City':'斯托克城','Swansea City':'斯旺西','Watford':'沃特福德','West Bromwich Albion':'西布朗维奇','Wrexham':'雷克瑟姆','Adelaide United':'阿德莱德联','Adelaide United FC':'阿德莱德联','Auckland FC':'奥克兰FC','Brisbane Roar':'布里斯班狮吼','Central Coast Mariners':'中央海岸水手','Central Coast Mariners FC':'中央海岸水手','Macarthur FC':'麦克阿瑟FC','Melbourne City':'墨尔本城','Melbourne Victory':'墨尔本胜利','Newcastle Jets':'纽卡斯尔喷气机','Perth Glory':'珀斯光荣','Sydney FC':'悉尼FC','Wellington Phoenix':'惠灵顿凤凰','Western Sydney Wanderers':'西悉尼流浪者','Western United':'西部联'
};
function teamZh(name){const raw=String(name||'');if(TEAM_ZH[raw])return TEAM_ZH[raw];return raw.replace(/ FC$/,'足球俱乐部').replace(/ United$/,'联队');}
function leagueZh(key){return LEAGUE_ZH[key]||key;}
const DISPLAY_TIME_ZONE='Asia/Shanghai';
function localDateKey(value){
 const d=new Date(value);if(Number.isNaN(d.getTime()))return '';
 const parts=new Intl.DateTimeFormat('en-CA',{timeZone:DISPLAY_TIME_ZONE,year:'numeric',month:'2-digit',day:'2-digit'}).formatToParts(d);
 const fields=Object.fromEntries(parts.map(p=>[p.type,p.value]));
 return fields.year+'-'+fields.month+'-'+fields.day;
}
function renderReadyMatches(){
 const day=readyDate.value;
 const matches=readyMatchesCache.filter(m=>localDateKey(m.kickoff_utc)===day);
 readySel.innerHTML='';
 if(!matches.length){
  readySel.innerHTML='<option value="">该日期没有已登记的目标联赛比赛</option>';
  readyRun.disabled=true;
  readyOut.innerHTML='<b>该日期暂无已登记赛程。</b><p>日期按美国东部时间筛选；刷新后会重新读取数据库中的成年职业比赛。</p>';
  enrichmentOut.textContent='选择比赛后自动读取伤停、首发和盘口数据状态。';
  return;
 }
 let readyCount=0;
 for(const m of matches){
  const isReady=m.data_readiness==='verified_pre_match_snapshot';
  if(isReady)readyCount++;
  const o=document.createElement('option');
  o.value=m.match_id;
  o.dataset.ready=isReady?'true':'false';
  o.textContent=leagueZh(m.league_key)+'｜'+teamZh(m.home_team)+' vs '+teamZh(m.away_team)+'｜'+new Date(m.kickoff_utc).toLocaleString('zh-CN',{timeZone:DISPLAY_TIME_ZONE})+(isReady?'｜赛前快照已就绪':'｜赛前快照待补齐');
  readySel.appendChild(o);
 }
 readyOut.innerHTML='<b>当日赛程：'+matches.length+' 场；基础赛前快照已就绪 '+readyCount+' 场。</b><p>未就绪的比赛仍可选择查看，但运行按钮会保持关闭，直到对应赛前快照通过核验。</p>';
 showSelectedMatch();
}
async function loadReadyMatches(){
 readyOut.textContent='正在读取全部已登记的成年职业赛程…';
 readyRefresh.disabled=true;
 try{
  if(!readyDate.value){const now=new Date();readyDate.value=localDateKey(now);}
  const data=await fetchJson('/v1/matches/ready?date='+encodeURIComponent(readyDate.value));
  readyMatchesCache=Array.isArray(data.matches)?data.matches:[];
  renderReadyMatches();
 }catch(e){
  readySel.innerHTML='<option value="">赛程读取失败</option>';
  readyRun.disabled=true;
  readyOut.innerHTML='<b>读取比赛列表失败。</b><p>'+esc(e.message)+'</p>';
 }finally{readyRefresh.disabled=false;}
}
function showSelectedMatch(){
 const o=readySel.options[readySel.selectedIndex];
 if(o&&o.value){
  const isReady=o.dataset.ready==='true';
  readyRun.disabled=!isReady;
  readyOut.innerHTML=readyOut.innerHTML+'<p><b>当前选择：</b>'+esc(o.textContent)+'</p>';
  if(!isReady)readyOut.innerHTML+='<p>该场比赛已有赛程记录，但缺少最近6小时内通过核验的赛前基线快照，暂不能运行预测。</p>';
  loadEnrichment(o.value);
 }else{readyRun.disabled=true;}
}
function esc(v){return String(v??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function pct(v){return Number.isFinite(Number(v))?Number(v).toFixed(2)+'%':'未提供';}
function qualityZh(v){const m={validated_better_than_prevalence_baseline:'已优于简单基准，通过独立验证',below_or_not_proven_better_than_prevalence_baseline:'尚未证明优于简单基准',draw_validation_blocked:'平局专项未通过',blocked_draw_validation:'平局专项验证未通过，暂不具备正式推荐资格',no_nested_threshold_candidate:'未找到符合要求的平局阈值',research_only:'仅供研究',champion:'当前基准模型',challenger:'候选模型',production:'正式环境',development:'开发环境',completed:'已完成',partial:'部分完成',blocked:'已阻止',passed:'通过',failed:'未通过',trained:'已完成训练',unavailable:'暂不可用',not_evaluated:'尚未评估'};return m[v]||v||'未提供';}
function reasonZh(v){const m={'No sufficient verified half-time score history; this league requires at least 100 verified HT/FT records.':'缺少足够的已核验半场比分历史；该联赛至少需要100场已核验半全场记录。','No sufficient verified half-time score history':'缺少足够的已核验半场比分历史','No verified corner history':'缺少已核验的角球历史','No verified set-piece history':'缺少已核验的定位球历史','Draw-specific chronological validation has not passed.':'平局专项时间序列验证尚未通过。','Draw validation has not passed':'平局专项验证尚未通过','blocked_draw_validation':'平局专项验证未通过，暂不具备正式推荐资格'};const s=String(v||'');if(m[s])return m[s];if(/draw.*validation.*(not passed|blocked)/i.test(s))return '平局专项验证尚未通过，暂不具备正式推荐资格';if(/insufficient.*(sample|history|records)/i.test(s))return '已核验历史样本不足';return s||'该模块当前不可用';}
function htftLabelZh(k){const m={home_home:'胜胜',home_draw:'胜平',home_away:'胜负',draw_home:'平胜',draw_draw:'平平',draw_away:'平负',away_home:'负胜',away_draw:'负平',away_away:'负负'};return m[k]||k;}

async function loadEnrichment(matchId){
 loadMarketComparison(matchId);
 enrichmentOut.textContent='正在读取已采集的伤停、首发和盘口快照…';
 try{
  const data=await fetchJson('/v1/matches/'+encodeURIComponent(matchId)+'/data-enrichment');
  const feeds=data.feeds||{};
  const espn=feeds['espn:public_availability'];
  const injury=feeds['sportradar:season_missing_players']||espn;
  const lineup=feeds['sportradar:event_lineups']||espn;
  const odds=feeds['sportradar:prematch_odds'];
  const injuryPayload=injury?.payload||{};
  const lineupPayload=lineup?.payload||{};
  const espnInjuries=injuryPayload.injuries||{};
  const espnInjuryCount=['home','away'].reduce((n,side)=>n+Number(espnInjuries[side]?.record_count||0),0);
  const injuryText=injury?(injury.source==='ESPN public availability crawler'?'ESPN第三方伤停报告：'+espnInjuryCount+'条（不等同官方确认）':'已获取 '+esc(injuryPayload.record_count??'—')+' 条赛季缺阵记录'):'暂无成功采集记录';
  const lineupConfirmed=lineupPayload.lineup_status?.status==='not_confirmed'?'ESPN未提供已确认首发':lineupPayload.lineup_status?.status==='third_party_reported'?'ESPN第三方首发相关数据已出现，尚非官方确认':lineupPayload.lineups_confirmed===true?'数据源标记为已确认':lineupPayload.lineups_confirmed===false?'上游尚未确认':'确认状态未提供';
  const lineupText=lineup?('已取得比赛名单/摘要响应；'+lineupConfirmed):'暂无成功采集记录';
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
  enrichmentOut.innerHTML='<b>比赛数据采集状态</b><p>伤停：'+injuryText+'；采集时间：'+stamp(injury)+'</p><p>首发：'+lineupText+'；采集时间：'+stamp(lineup)+'</p><p>盘口赔率：'+oddsText+'；采集时间：'+stamp(odds)+'</p>'+oddsDetails+'<small>赔率快照为上游原始市场数据；接口可访问不等于首发已确认。当前历史基线模型尚未将这些赔率作为预测特征。</small>';
 }catch(e){enrichmentOut.textContent='数据快照读取失败：'+e.message;}
}

function renderPrediction(data,matchLabel){
 const p=data.result||data.prediction||data;
 const oneX=p.one_x_two_prediction||{};
 const x=oneX.probabilities||p.probabilities||p.probability||p;
 const h=p.handicap_prediction||p.handicap||p.handicap_result||{};
 const val=p.validation||p.validation_metrics||{};
 const name=matchLabel||[p.home_team,p.away_team].filter(Boolean).join(' vs ')||'所选比赛';
 const home=x.home_win??x.home??p.home_win, draw=x.draw??p.draw, away=x.away_win??x.away??p.away_win;
 const hs=h.handicap_side||h.side||'home', line=h.home_handicap??h.handicap??1;
 const hp=h.probabilities||h; const hw=hp.handicap_home_win??hp.home_win, hd=hp.handicap_draw??hp.draw, hl=hp.handicap_home_lose??hp.home_lose;
 const sample=p.training_sample_count??val.sample_count??'未提供';
 const acc=val.validation_accuracy??val.accuracy;
 const runId=data.run_id??p.run_id??'未提供';
 const modelRaw=data.model_version??p.model_version??oneX.model_source??'';const model=String(modelRaw).includes('fapro-softmax-1.7-platt-draw-calibration')?'胜平负1.7版（平局概率校准）':qualityZh(modelRaw);
 const items=[['主胜',pct(home)],['平局',pct(draw)],['客胜',pct(away)]];
 const handicapItems=[['让胜',pct(hw)],['让平',pct(hd)],['让负',pct(hl)]];
 const validation=acc==null?'未提供':(Number(acc)*100).toFixed(2)+'%';
 const scope='英超、英冠各自独立模型；使用本联赛已核验历史数据。本场实时伤停、官方首发、赔率、天气、角球及定位球尚未纳入当前模型输入。';
 const score=p.score_prediction||{},totals=p.totals_prediction||{},htft=p.half_time_full_time_prediction||{},modules=p.market_module_status||{};
 const moduleLabel={blocked_draw_validation:'平局专项验证未通过',trained:'已完成训练',trained_quality_pass:'验证通过，可作为候选方向',trained_quality_warning:'已计算但验证未通过，暂不作可靠推荐',completed:'本次已完成计算',needs_retraining:'等待该联赛重新训练',unavailable:'暂不可用',unavailable_no_verified_half_time_history:'缺少经核验的半场比分历史',unavailable_no_verified_corner_history:'缺少经核验的角球历史',unavailable_no_verified_set_piece_history:'缺少经核验的定位球历史',audit_only_not_model_input:'仅作审计记录，未作为模型输入',not_in_model_inputs:'尚未纳入模型输入'};
 const moduleName={one_x_two:'胜平负',handicap_1x2:'让球胜平负',exact_score:'比分',goal_totals:'总进球数',half_time_full_time:'半全场',corners:'角球',set_pieces:'定位球',live_odds:'实时赔率',lineups_injuries:'首发与伤停'};
 const moduleRows=Object.entries(modules).map(([k,v])=>'<div class="metric"><b>'+esc(moduleName[k]||k)+'</b><strong>'+esc(moduleLabel[v]||v)+'</strong></div>').join('');
 const scoreRows=(score.top_scorelines||[]).map(s=>'<div class="metric"><b>'+esc(s.home_goals)+':'+esc(s.away_goals)+'</b><strong>'+pct(s.probability)+'</strong></div>').join('');
 const totalDist=totals.distribution||{};
 const totalRows=Object.entries(totalDist).map(([k,v])=>'<div class="metric"><b>总进球 '+esc(k)+'</b><strong>'+pct(v)+'</strong></div>').join('');
 const htftRows=Object.entries(htft.distribution||{}).map(([k,v])=>'<div class="metric"><b>'+esc(htftLabelZh(k))+'</b><strong>'+pct(v)+'</strong></div>').join('');
 const partialNotice=(p.draw_validation||{}).status!=='passed'?'<p class="notice"><b>平局专项状态：研究观察，非正式推荐。</b>胜平负及其他已训练模块照常输出；平局专项未通过独立验证，不阻塞数据采集、训练或其他市场模块，也不作为正式推荐。'+esc((p.draw_validation||{}).reason||oneX.quality_warning||'')+'</p>':'';
 readyOut.innerHTML='<div class="report"><h3>'+(p.status==='partial'?'模型已运行（研究结果）':'模型运行完成')+'</h3><p><b>比赛：</b>'+esc(name)+'</p><p><b>运行编号：</b>'+esc(runId)+'　<b>模型：</b>'+esc(model)+'</p>'+partialNotice+'<h4>一、胜平负概率</h4><div class="report-grid">'+items.map(a=>'<div class="metric"><b>'+a[0]+'</b><strong>'+a[1]+'</strong></div>').join('')+'</div><h4>二、让球胜平负（模型情景线，非博彩公司盘口）</h4><p>让球方向：'+(hs==='home'?(Number(line)>0?'主队受让':'主队让'):'客队让')+'，让球数：'+esc(line)+'</p><div class="report-grid">'+handicapItems.map(a=>'<div class="metric"><b>'+a[0]+'</b><strong>'+a[1]+'</strong></div>').join('')+'</div><p><b>让球模型验证：</b>'+esc(qualityZh(h.validation_quality))+'；'+(h.recommendation_eligible===true?'已通过独立验证，可作为候选方向。':'尚未通过独立验证，不作为可靠推荐。')+'</p>'+(h.quality_warning?'<p class="notice">'+esc(reasonZh(h.quality_warning))+'</p>':'')+'<h4>三、比分预测（训练模型）</h4>'+(score.status==='completed'?'<p>联合比分分布由主客队进球边际模型独立近似，4+为进球区间，不冒充精确比分。</p><div class="report-grid">'+scoreRows+'</div>':'<p class="notice">暂不可用：'+esc(reasonZh(score.reason||'该联赛模型尚未完成多市场重新训练'))+'</p>')+'<h4>四、总进球数预测</h4>'+(totals.status==='completed'?'<div class="report-grid">'+totalRows+'</div><p>独立验证：'+esc(totals.validation_quality||'未提供')+'；'+(totals.validation_quality==='validated_better_than_prevalence_baseline'?'已通过历史验证。':'尚未通过历史验证，结果仅供参考。')+'</p>'+(totals.quality_warning?'<p class="notice">'+esc(totals.quality_warning)+'</p>':''):'<p class="notice">暂不可用：'+esc(reasonZh(totals.reason||'该联赛模型尚未完成多市场重新训练'))+'</p>')+'<h4>五、半全场九种结果</h4>'+(htft.status==='completed'?'<p>训练样本：'+esc(htft.sample_count)+'场半场比分已核验比赛。</p><div class="report-grid">'+htftRows+'</div>':'<p class="notice">暂不可用：'+esc(reasonZh(htft.reason||'没有足够的经核验半场比分历史。'))+'</p>')+'<h4>六、其他模块真实状态</h4><div class="report-grid">'+moduleRows+'</div><h4>七、模型验证与数据范围</h4><p>训练样本：'+esc(sample)+'场；历史验证准确率：'+esc(validation)+'</p><p>'+esc(scope)+'</p><p class="notice">比分联合分布采用独立边际近似；半全场、角球、定位球、实时赔率和阵容尚未形成可验证的独立预测模型，不输出虚构概率。</p></div>';
}
async function runReadyPrediction(){const id=readySel.value;if(!id){readyOut.textContent='请先选择比赛。';return;}const selectedOption=readySel.options[readySel.selectedIndex];if(selectedOption?.dataset.ready!=='true'){readyOut.textContent='该比赛缺少通过核验的近期赛前快照，不能运行预测。';return;}const matchLabel=selectedOption?.textContent||'';readyRun.disabled=true;readyOut.textContent='正在调用在线模型并写入本次运行记录…';try{const response=await fetch('/v1/predictions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({match_id:Number(id)})});const data=await response.json();if(!response.ok){readyOut.innerHTML='<div class="report"><h3>本次未生成预测</h3><p>服务器返回 HTTP '+response.status+'。</p><p>'+esc(data.detail?.message||data.detail||data.message||'请查看原始返回信息。')+'</p><details open><summary>错误详情</summary><pre>'+esc(JSON.stringify(data,null,2))+'</pre></details></div>';return;}renderPrediction(data,matchLabel);loadMarketComparison(id);}catch(e){readyOut.textContent='运行失败：'+e.message;}finally{readyRun.disabled=false;}}
readyRefresh.addEventListener('click',loadReadyMatches);readyRun.addEventListener('click',runReadyPrediction);readySel.addEventListener('change',()=>{const o=readySel.options[readySel.selectedIndex];if(o&&o.value){const isReady=o.dataset.ready==='true';readyRun.disabled=!isReady;readyOut.innerHTML='<b>已选择比赛：</b><p>'+esc(o.textContent)+'</p>'+(isReady?'<p>赛前快照已就绪，点击“运行在线模型”开始本场计算。</p>':'<p>赛前快照尚未通过核验，当前不能运行预测。</p>');loadEnrichment(o.value);}else{readyRun.disabled=true;}});
readyDate.addEventListener('change',loadReadyMatches);
async function fetchJson(url,timeoutMs=12000){const controller=new AbortController();const timer=setTimeout(()=>controller.abort(),timeoutMs);try{const r=await fetch(url,{signal:controller.signal,cache:'no-store'});const body=await r.json();if(!r.ok)throw new Error('HTTP '+r.status+'：'+JSON.stringify(body));return body}catch(e){if(e.name==='AbortError')throw new Error(url+' 请求超时（12秒）');throw e}finally{clearTimeout(timer)}}
async function init(){box.textContent='正在检查服务器、数据库和模型状态…';try{const s=await fetchJson('/v1/system/status');const pm=s.prediction_engine||{};box.innerHTML='<b>系统连接正常</b><p>运行版本：'+esc(s.version)+'；环境：'+esc(qualityZh(s.environment))+'</p><p>数据库：'+(s.database_configured?'已配置':'未配置')+'</p><p>数据采集：独立公开多来源爬虫；Sportradar 授权接口仅用于许可的数据读取；不抓取其网站。</p><p>联赛模型：'+esc(pm.ready_leagues??0)+' / '+esc(pm.total_leagues??7)+' 个模型已就绪。注意：模型就绪不代表每场比赛均有预测资格，仍须逐场通过数据质量检查。</p>';}catch(e){box.innerHTML='<b>系统状态读取失败</b><p>'+esc(e.message)+'。可刷新页面重试；当前无法确认服务状态。</p>';}}

function connectionText(data,status){const s=data.status||data.detail?.status||'';let heading='连接检查未完成',desc='服务器未返回可识别的连接状态。';if(status>=200&&status<300&&(s==='connected'||data.accessible===true)){heading='Sportradar 连接成功';desc='服务器已使用已配置的密钥访问 Sportradar 数据目录。';}else if(s==='not_configured'){heading='尚未配置 Sportradar 密钥';desc='请在 Render 环境变量中配置 SPORTRADAR_API_KEY 后再测试。';}else if(s==='failed'||status>=400){heading='Sportradar 连接失败';desc=data.detail?.message||data.message||'上游服务暂时不可用、请求受限或连接超时。';}else if(s==='cooldown'){heading='连接检查请求过于频繁';desc='请等待服务器提示的冷却时间后再试。';}return '<b>'+esc(heading)+'</b><p>'+esc(desc)+'</p><p>HTTP 状态：'+status+'；连接状态：'+esc(s||'未知')+'</p><details><summary>查看技术返回详情</summary><pre>'+esc(JSON.stringify(data,null,2))+'</pre></details>';}
let activeMarketMatchId=null;
async function loadMarketComparison(matchId){
 activeMarketMatchId=matchId;
 const panel=document.getElementById('liveMarketResult');
 if(!panel)return;
 panel.innerHTML='<div class="empty-state">正在读取实时盘口与来源报价时间…</div>';
 try{
  const data=await fetchJson('/v1/matches/'+encodeURIComponent(matchId)+'/market-comparison');
  const quotes=Array.isArray(data.quotes)?data.quotes:[];
  const asian=quotes.filter(q=>q.market_type==='asian_handicap');
  const oneX=quotes.filter(q=>q.market_type==='european_1x2'&&q.no_vig_probabilities&&Object.keys(q.no_vig_probabilities).length===3);
  const pctMarket=v=>{const n=Number(v);return Number.isFinite(n)?(n<=1?n*100:n).toFixed(2)+'%':'—';};
  const numericPct=v=>{const n=Number(v);return Number.isFinite(n)?(n<=1?n*100:n):null;};
  const deltaPct=(market,model)=>{const a=numericPct(market),b=numericPct(model);return a===null||b===null?'—':(a-b>0?'+':'')+(a-b).toFixed(2)+'个百分点';};
  const timeBasisZh=q=>q.timestamp_basis==='bookmaker_quote_timestamp'?'博彩公司报价时间':'公开页面更新周期（非单条报价时间）';
  const observedTime=q=>q.source_observed_at?new Date(q.source_observed_at).toLocaleString():'—';
  const comparisonRows=oneX.map(q=>{const p=q.no_vig_probabilities||{};const model=data.model_probabilities||{};const mh=p.home??p.home_win,ma=p.away??p.away_win;return '<tr><td>'+esc(q.bookmaker)+'</td><td>'+pctMarket(mh)+'</td><td>'+pctMarket(p.draw)+'</td><td>'+pctMarket(ma)+'</td><td>'+pctMarket(model.home_win)+'</td><td>'+pctMarket(model.draw)+'</td><td>'+pctMarket(model.away_win)+'</td><td>'+deltaPct(mh,model.home_win)+'</td><td>'+deltaPct(p.draw,model.draw)+'</td><td>'+deltaPct(ma,model.away_win)+'</td><td>'+esc(q.age_minutes)+'分钟</td><td>'+esc(timeBasisZh(q))+'</td><td>'+esc(observedTime(q))+'</td></tr>';}).join('');
  const asianRows=asian.map(q=>'<tr><td>'+esc(q.bookmaker)+'</td><td>'+esc(q.handicap_line??'—')+'</td><td>'+esc(q.home_odds??'—')+' / '+esc(q.away_odds??'—')+'</td><td>'+esc(q.age_minutes)+'分钟</td><td>'+esc(timeBasisZh(q))+'</td><td>'+esc(observedTime(q))+'</td></tr>').join('');
  const modelState=data.model_probabilities?'已读取本场最近一次在线模型运行（运行编号 '+esc(data.model_run_id??'—')+'）':'尚无本场在线模型概率，模型栏暂不显示';
  panel.innerHTML='<div class="market-summary"><div class="market-chip"><b>有效报价来源</b><strong>'+esc(data.bookmaker_count??0)+'</strong></div><div class="market-chip"><b>独立采集来源</b><strong>'+esc(data.independent_source_count??0)+'</strong></div></div><p>'+modelState+'</p>'+
   '<h4>欧洲赔率去水概率 vs 模型胜平负概率</h4>'+(comparisonRows?'<table class="market-table"><tr><td>博彩公司</td><td>赔率主胜</td><td>赔率平局</td><td>赔率客胜</td><td>模型主胜</td><td>模型平局</td><td>模型客胜</td><td>主胜差值</td><td>平局差值</td><td>客胜差值</td><td>报价时效</td><td>时间依据</td><td>页面观测时间</td></tr>'+comparisonRows+'</table>':'<div class="empty-state">当前没有通过比赛身份及有效报价时间/公开页面更新周期核验的欧洲1X2赔率，暂不能进行去水概率对比。</div>')+
   '<h4>亚洲让球实时盘口</h4>'+(asianRows?'<table class="market-table"><tr><td>博彩公司</td><td>让球线</td><td>主队 / 客队赔率</td><td>报价时效</td><td>时间依据</td><td>报价/页面观测时间</td></tr>'+asianRows+'</table>':'<div class="empty-state">当前没有通过时间戳与新鲜度验收的亚洲让球报价。</div>')+
   '<p class="fine-print">去水概率采用比例去除超额水位法；优先使用博彩公司报价时间，若来源只公布页面更新周期则单独标注页面观测时间，不冒充单条报价时间。相同上游的多个博彩公司名称不视为独立来源。</p>';
 }catch(e){panel.innerHTML='<div class="empty-state">实时盘口读取失败：'+esc(e.message)+'</div>';}
}
document.getElementById('refreshLiveMarkets').addEventListener('click',()=>{if(activeMarketMatchId)loadMarketComparison(activeMarketMatchId);});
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
    statuses = {key: get_league_model_status(db, key) for key in MODEL_LEAGUES}
    ready = sum(1 for item in statuses.values() if item.get("model_ready"))
    return {
        "status": "model_status",
        "ready_leagues": ready,
        "total_leagues": len(MODEL_LEAGUES),
        "models": statuses,
        "prediction_scope": "per-league module readiness; each match still requires verified fresh pre-match data",
        "multi_market_ready_leagues": sum(1 for item in statuses.values() if item.get("multi_market_ready")),
        "market_modules": {key: item.get("modules", {}) for key, item in statuses.items()},
    }


def _training_worker_state(db: Session) -> tuple[bool, datetime | None]:
    heartbeat = db.query(WorkerHeartbeat).order_by(WorkerHeartbeat.last_seen_at.desc()).first()
    last_seen = heartbeat.last_seen_at if heartbeat else None
    if last_seen is not None and last_seen.tzinfo is None:
        last_seen = last_seen.replace(tzinfo=timezone.utc)
    online = bool(last_seen and (datetime.now(timezone.utc) - last_seen).total_seconds() <= 120)
    return online, last_seen


def _required_training_sample_count(db: Session, league_key: str) -> int:
    """Initial fit requires 100 strict matches; later fits require 100 new ones."""
    artifact = db.query(LeagueModelArtifact).filter(
        LeagueModelArtifact.league_key == league_key,
    ).first()
    if (
        artifact is not None
        and artifact.model_version == MODEL_VERSION
        and artifact.status == "ready"
        and count_training_eligible_matches(db, league_key) >= int(artifact.sample_count or 0)
        and count_training_eligible_matches(db, league_key) >= MIN_TRAINING_MATCHES
    ):
        return max(
            MIN_TRAINING_MATCHES,
            int(artifact.sample_count or 0) + MIN_RETRAIN_BATCH_MATCHES,
        )
    return MIN_TRAINING_MATCHES


def _enqueue_training_job(
    db: Session, league_key: str, *, queue_after_active: bool = False,
) -> TrainingJob:
    active_jobs = db.query(TrainingJob).filter(
        TrainingJob.league_key == league_key,
        TrainingJob.status.in_(["queued", "running"]),
    ).order_by(TrainingJob.id.desc()).all()
    queued = next((job for job in active_jobs if job.status == "queued"), None)
    if queued is not None:
        return queued
    running = next((job for job in active_jobs if job.status == "running"), None)
    # The active fit will snapshot its own eligible rows. The worker performs a
    # post-fit delta check and queues one follow-up only if a full new batch
    # arrived after that snapshot.
    if running is not None:
        return running

    eligible_count = count_training_eligible_matches(db, league_key)
    required_count = _required_training_sample_count(db, league_key)
    latest = db.query(TrainingJob).filter(
        TrainingJob.league_key == league_key,
    ).order_by(TrainingJob.id.desc()).first()

    if latest is not None and latest.status == "waiting_for_eligible_history":
        latest.result = {
            "status": "waiting_for_eligible_history",
            "eligible_match_count": eligible_count,
            "minimum_match_count": required_count,
        }
        if eligible_count < required_count:
            db.commit()
            return latest
        latest.status = "queued"
        latest.attempts = 0
        latest.started_at = None
        latest.finished_at = None
        latest.lease_owner = None
        latest.error = None
        latest.result = None
        db.commit()
        db.refresh(latest)
        return latest

    if eligible_count < required_count:
        waiting = TrainingJob(
            league_key=league_key,
            status="waiting_for_eligible_history",
            attempts=0,
            max_attempts=4,
            result={
                "status": "waiting_for_eligible_history",
                "eligible_match_count": eligible_count,
                "minimum_match_count": required_count,
            },
        )
        db.add(waiting)
        db.commit()
        db.refresh(waiting)
        return waiting

    # Do not retry a failed insufficient-history job against unchanged evidence.
    if (
        latest is not None
        and latest.status == "failed"
        and isinstance(latest.result, dict)
        and latest.result.get("status") == "insufficient_verified_history"
    ):
        latest_observed_at = db.query(func.max(HistoricalMatchRecord.observed_at)).filter(
            HistoricalMatchRecord.league_key == league_key,
            HistoricalMatchRecord.validation_status == "accepted",
        ).scalar()
        finished_at = latest.finished_at
        if finished_at is not None and finished_at.tzinfo is None:
            finished_at = finished_at.replace(tzinfo=timezone.utc)
        if latest_observed_at is not None and latest_observed_at.tzinfo is None:
            latest_observed_at = latest_observed_at.replace(tzinfo=timezone.utc)
        if latest_observed_at is None or (
            finished_at is not None and latest_observed_at <= finished_at
        ):
            return latest

    job = TrainingJob(league_key=league_key, status="queued", attempts=0, max_attempts=4)
    db.add(job)
    db.commit()
    db.refresh(job)
    return job

_RETRAIN_STATUS_CACHE_TTL_SECONDS = 15
_retrain_status_cache: dict | None = None
_retrain_status_cache_at = 0.0
_retrain_status_cache_lock = threading.Lock()


@app.get("/v1/models/retrain-all")
def retrain_all_models_status():
    """Cached read-only status; polling must not repeatedly hydrate every model artifact."""
    global _retrain_status_cache, _retrain_status_cache_at
    now = time.monotonic()
    with _retrain_status_cache_lock:
        if (
            _retrain_status_cache is not None
            and now - _retrain_status_cache_at < _RETRAIN_STATUS_CACHE_TTL_SECONDS
        ):
            return _retrain_status_cache

    with SessionLocal() as db:
        statuses = {key: get_league_model_status(db, key) for key in MODEL_LEAGUES}
        jobs = db.query(TrainingJob).order_by(TrainingJob.id.desc()).limit(30).all()
        active = [job for job in jobs if job.status in {"queued", "running"}]
        worker_online, last_seen = _training_worker_state(db)
        ready = [key for key, item in statuses.items() if item.get("model_ready") is True]
        quality_ready = [key for key, item in statuses.items()
                         if item.get("quality_status") == "validated_better_than_prevalence_baseline"]
        state = "running" if any(job.status == "running" for job in active) else (
            "queued" if active else "ready" if len(ready) == len(MODEL_LEAGUES) else "partial"
        )
        result = {
            "deployment_ready": True,
            "deployment_revision": "fapro-3.10-durable-worker-r18-draw-gated",
            "deployment_commit": os.getenv("RENDER_GIT_COMMIT"),
            "status": state,
            "target_model_version": MODEL_VERSION,
            "ready_leagues": ready,
            "quality_ready_leagues": quality_ready,
            "multi_market_ready_leagues": sum(1 for item in statuses.values() if item.get("multi_market_ready") is True),
            "market_quality_ready_leagues": sum(1 for item in statuses.values()
                if isinstance(item.get("metrics"), dict) and all(
                    isinstance(item["metrics"].get(field), dict)
                    and item["metrics"][field].get("prevalence_baseline_brier_score") is not None
                    and item["metrics"][field].get("quality_status") == "validated_better_than_prevalence_baseline"
                    for field in ("goal_margin_validation", "home_goal_validation", "away_goal_validation", "total_goal_validation")
                )),
            "total_leagues": len(MODEL_LEAGUES),
            "worker_online": worker_online,
            "worker_last_seen_at": last_seen.isoformat() if last_seen else None,
            "models": statuses,
            "training_jobs": [{
                "job_id": job.id, "league_key": job.league_key, "status": job.status,
                "attempts": job.attempts, "max_attempts": job.max_attempts,
                "created_at": job.created_at.isoformat() if job.created_at else None,
                "started_at": job.started_at.isoformat() if job.started_at else None,
                "finished_at": job.finished_at.isoformat() if job.finished_at else None,
                "error": job.error, "result": job.result,
            } for job in jobs],
            "training_execution": "free_render_api_in_process_worker",
            "provider_requests_made": 0,
        }

    with _retrain_status_cache_lock:
        _retrain_status_cache = result
        _retrain_status_cache_at = time.monotonic()
    return result


@app.post("/v1/models/retrain-all", status_code=202)
def retrain_all_models(
    x_collection_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    """Queue each target league independently; one league never gates another."""
    expected_token = settings.fap_collection_token or settings.sportradar_test_token
    if not expected_token or not x_collection_token or not secrets.compare_digest(x_collection_token, expected_token):
        raise HTTPException(status_code=401, detail={"status": "unauthorized"})
    worker_online, _ = _training_worker_state(db)
    if not worker_online:
        raise HTTPException(status_code=503, detail={"status": "training_worker_offline"})
    queued = [_enqueue_training_job(db, key) for key in ("EPL", "EFL_CHAMPIONSHIP")]
    return {
        "status": "queued",
        "execution": "independent_render_worker",
        "jobs": [{"job_id": job.id, "league_key": job.league_key, "status": job.status} for job in queued],
    }


@app.get("/v1/models/training-jobs/{job_id}")
def training_job_status(job_id: int, db: Session = Depends(get_db)):
    job = db.get(TrainingJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail={"status": "job_not_found"})
    return {
        "job_id": job.id, "league_key": job.league_key, "status": job.status,
        "attempts": job.attempts, "max_attempts": job.max_attempts,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
        "error": job.error, "result": job.result,
    }


@app.post("/v1/models/retrain/{league_key}", status_code=202)
def retrain_one_league(
    league_key: str,
    x_collection_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    """Queue one isolated league model; HTTP returns immediately."""
    expected_token = settings.fap_collection_token or settings.sportradar_test_token
    if not expected_token or not x_collection_token or not secrets.compare_digest(x_collection_token, expected_token):
        raise HTTPException(status_code=401, detail={"status": "unauthorized"})
    key = league_key.upper()
    if key not in MODEL_LEAGUES:
        raise HTTPException(status_code=400, detail={"status": "unsupported_league", "allowed_leagues": list(MODEL_LEAGUES)})
    job = _enqueue_training_job(db, key)
    return {"status": job.status, "job_id": job.id, "league_key": key, "execution": "independent_render_worker"}


@app.post("/v1/models/{league_key}/train", status_code=202)
def train_model(league_key: str, db: Session = Depends(get_db)):
    """Queue model training; no training computation runs in the Web request."""
    key = league_key.upper()
    if key not in MODEL_LEAGUES:
        raise HTTPException(status_code=400, detail={"status": "unsupported_league", "allowed_leagues": list(MODEL_LEAGUES)})
    job = _enqueue_training_job(db, key)
    return {"status": job.status, "job_id": job.id, "league_key": key, "execution": "independent_render_worker"}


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
def ready_matches(date: str | None = None, db: Session = Depends(get_db)):
    """List upcoming target-league fixtures, optionally scoped to a Beijing-time calendar day."""
    now = datetime.now(timezone.utc)
    query = db.query(Match).filter(
        Match.status.in_(["scheduled", "not_started"]),
        Match.kickoff_utc.is_not(None),
        Match.kickoff_utc > now,
        Match.is_adult_competition.is_(True),
        Match.league_key.in_(MODEL_LEAGUES),
    )
    if date:
        try:
            local_start = datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=ZoneInfo("Asia/Shanghai"))
        except ValueError:
            raise HTTPException(status_code=400, detail="date must use YYYY-MM-DD format")
        local_end = local_start + timedelta(days=1)
        query = query.filter(
            Match.kickoff_utc >= local_start.astimezone(timezone.utc),
            Match.kickoff_utc < local_end.astimezone(timezone.utc),
        )
    candidates = query.order_by(Match.kickoff_utc.asc()).limit(300).all()
    listed = []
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
        listed.append({
            "match_id": match.id,
            "league_key": match.league_key,
            "home_team": match.home_team,
            "away_team": match.away_team,
            "kickoff_utc": match.kickoff_utc.isoformat(),
            "provider_match_id": match.provider_match_id,
            "snapshot_id": selected.id if selected is not None else None,
            "snapshot_captured_at": selected.captured_at.isoformat() if selected is not None else None,
            "prediction_scope": "limited_1x2_historical_baseline" if selected is not None else None,
            "data_readiness": "verified_pre_match_snapshot" if selected is not None else "pending_pre_match_snapshot",
            "prediction_eligibility": "checked_at_prediction_run" if selected is not None else "blocked_missing_pre_match_snapshot",
        })
    return {"status": "ok", "count": len(listed), "ready_count": sum(1 for item in listed if item["snapshot_id"] is not None), "matches": listed}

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


# Manual match creation is intentionally disabled; prediction UI only selects pre-existing verified fixtures.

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
        OddsMarketSnapshot.market_type.in_(["asian_handicap", "european_1x2"]),
        OddsMarketSnapshot.is_pre_kickoff.is_(True),
        OddsMarketSnapshot.quality_status == "accessible",
    ).order_by(OddsMarketSnapshot.captured_at.desc()).all()
    quotes = []
    seen = set()
    for row in rows:
        raw = row.raw_payload if isinstance(row.raw_payload, dict) else {}
        quote_stamp = raw.get("source_quote_timestamp")
        timestamp_basis = "bookmaker_quote_timestamp"
        if quote_stamp:
            try:
                observed_at = datetime.fromisoformat(str(quote_stamp).replace("Z", "+00:00"))
                if observed_at.tzinfo is None:
                    observed_at = observed_at.replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            age_minutes = (now - observed_at.astimezone(timezone.utc)).total_seconds() / 60
            if age_minutes < -2 or age_minutes > 30:
                continue
        else:
            # Some public pages explicitly publish their refresh cadence but do
            # not timestamp each bookmaker cell. Keep this distinct from a
            # bookmaker quote timestamp and use only the observed page time.
            cadence = raw.get("source_page_refresh_interval_minutes")
            if (row.quality_status != "accessible"
                    or raw.get("freshness_basis") != "published_page_refresh_cadence"
                    or not isinstance(cadence, (int, float))
                    or cadence <= 0 or cadence > 10
                    or not row.captured_at):
                continue
            observed_at = row.captured_at
            if observed_at.tzinfo is None:
                observed_at = observed_at.replace(tzinfo=timezone.utc)
            age_minutes = (now - observed_at.astimezone(timezone.utc)).total_seconds() / 60
            if age_minutes < -2 or age_minutes > float(cadence):
                continue
            timestamp_basis = "published_page_refresh_cadence"
        # Any registered source may contribute if its bookmaker quote timestamp
        # is explicit and fresh. Source identity remains visible for independence audits.
        key = (row.source_name.casefold(), row.bookmaker.casefold(),
               row.market_type, row.handicap_line or "", row.snapshot_stage)
        if key in seen:
            continue
        seen.add(key)
        quotes.append({
            "source": row.source_name, "bookmaker": row.bookmaker,
            "market_type": row.market_type, "handicap_line": row.handicap_line,
            "decimal_odds": row.decimal_odds or {},
            "no_vig_probabilities": row.no_vig_probabilities or {},
            "overround": row.overround,
            "home_odds": (row.decimal_odds or {}).get("home"),
            "away_odds": (row.decimal_odds or {}).get("away"),
            "snapshot_stage": row.snapshot_stage,
            "source_quote_timestamp": (observed_at.astimezone(timezone.utc).isoformat()
                                       if timestamp_basis == "bookmaker_quote_timestamp" else None),
            "source_observed_at": observed_at.astimezone(timezone.utc).isoformat(),
            "timestamp_basis": timestamp_basis,
            "captured_at": row.captured_at.isoformat() if row.captured_at else None,
            "age_minutes": round(max(0, age_minutes), 1),
            "quality_status": row.quality_status,
        })
    latest_model_run = db.query(ModelRun).filter(
        ModelRun.match_id == match_id,
        ModelRun.status.in_(["completed", "partial"]),
        ModelRun.result.isnot(None),
    ).order_by(ModelRun.completed_at.desc(), ModelRun.id.desc()).first()
    model_probabilities = None
    model_run_id = None
    if latest_model_run and isinstance(latest_model_run.result, dict):
        one_x_two = latest_model_run.result.get("one_x_two_prediction") or {}
        candidate = one_x_two.get("probabilities") or {}
        if all(key in candidate for key in ("home_win", "draw", "away_win")):
            model_probabilities = candidate
            model_run_id = latest_model_run.id
    quotes.sort(key=lambda item: (item["bookmaker"].casefold(), float(item["handicap_line"] or 0)))
    bet365 = [item for item in quotes if item["bookmaker"].casefold().replace(" ", "") == "bet365"]
    independent_sources = sorted({item["source"] for item in quotes})
    return {
        "status": "live" if quotes else "no_fresh_timestamped_quotes",
        "match_id": match_id, "league_key": match.league_key,
        "match": {"home_team": match.home_team, "away_team": match.away_team,
                  "kickoff_utc": match.kickoff_utc.isoformat()},
        "freshness_limit_minutes": 30,
        "bookmaker_count": len({item["bookmaker"] for item in quotes}),
        "independent_source_count": len(independent_sources),
        "independent_sources": independent_sources,
        "model_run_id": model_run_id,
        "model_probabilities": model_probabilities,
        "quotes": quotes,
        "plates": {
            "jingcai": {"status": "not_connected", "detail": "竞彩官方赔率源尚未通过线上访问与比赛身份匹配验收。"},
            "beidan": {"status": "not_connected", "detail": "北单官方赔率源尚未通过线上访问与比赛身份匹配验收。"},
            "bet365": {"status": "live" if bet365 else "missing",
                       "quotes": bet365},
        },
        "note": "Quotes from all registered crawler sources are eligible when their explicit bookmaker quote timestamp is fresh. Distinct bookmaker names from one upstream feed are not counted as independent sources. Opening and latest observations are returned separately; no scrape time is substituted for bookmaker quote time.",
    }


@app.get("/v1/matches/{match_id}/data-enrichment")
def match_data_enrichment(match_id: int, db: Session = Depends(get_db)):
    """Return source-stamped injury, lineup, and odds observations without upgrading their trust level."""
    match = db.get(Match, match_id)
    if not match:
        raise HTTPException(status_code=404, detail="Match not found.")
    snapshots = db.query(DataSnapshot).filter(
        DataSnapshot.match_id == match_id,
    ).order_by(DataSnapshot.captured_at.desc()).limit(40).all()
    feeds = {}
    for snapshot in snapshots:
        payload = snapshot.payload if isinstance(snapshot.payload, dict) else {}
        source = str(snapshot.source or "")
        item = {
            "source": source,
            "source_status": snapshot.source_status,
            "captured_at": snapshot.captured_at.isoformat() if snapshot.captured_at else None,
            "payload": payload,
            "notes": snapshot.notes,
        }
        lowered = source.casefold()
        if source == "ESPN public availability crawler":
            feeds["espn:public_availability"] = item
        elif "season_missing_players" in lowered or "missing_players" in lowered:
            feeds["sportradar:season_missing_players"] = item
        elif "lineup" in lowered or "lineups" in lowered:
            feeds["sportradar:event_lineups"] = item
        elif "prematch_odds" in lowered:
            feeds["sportradar:prematch_odds"] = item
    match_key = canonical_match_key(match.league_key, {
        "home_team": match.home_team, "away_team": match.away_team,
        "kickoff_utc": match.kickoff_utc.isoformat() if match.kickoff_utc else None,
    })
    odds_rows = db.query(OddsMarketSnapshot).filter(
        OddsMarketSnapshot.league_key == match.league_key,
        OddsMarketSnapshot.canonical_match_key == match_key,
    ).order_by(OddsMarketSnapshot.captured_at.desc()).limit(40).all()
    if odds_rows:
        feeds["sportradar:prematch_odds"] = {
            "source": "persisted_odds_market_snapshots",
            "source_status": "accessible",
            "captured_at": odds_rows[0].captured_at.isoformat(),
            "payload": {
                "markets": [{
                    "name": row.market_type,
                    "books": [{
                        "name": row.bookmaker,
                        "outcomes": [
                            {"type": side, "odds_decimal": value}
                            for side, value in (row.decimal_odds or {}).items()
                        ],
                    }],
                    "handicap_line": row.handicap_line,
                    "snapshot_stage": row.snapshot_stage,
                    "quality_status": row.quality_status,
                    "source": row.source_name,
                } for row in odds_rows],
            },
        }
    return {
        "status": "ok", "match_id": match_id, "league_key": match.league_key,
        "feeds": feeds,
        "trust_policy": "accessible and third-party observations are not official confirmation; lineups remain unconfirmed unless the source explicitly confirms them.",
    }


_odds_collection_lock = threading.Lock()
_odds_collection_matches: set[int] = set()


def _collect_match_odds_in_background(match_id: int, league_key: str) -> None:
    """Start a best-effort public-source odds refresh without blocking prediction."""
    with _odds_collection_lock:
        if match_id in _odds_collection_matches:
            logger.info("odds refresh already running match_id=%s", match_id)
            return
        _odds_collection_matches.add(match_id)
    try:
        token = settings.fap_collection_token
        if not token:
            logger.warning("odds refresh skipped match_id=%s reason=FAP_COLLECTION_TOKEN_missing", match_id)
            return
        result = asyncio.run(collect_registered_sources(
            league_key, dry_run=False, x_collection_token=token
        ))
        logger.info(
            "match odds refresh finished match_id=%s league=%s status=%s sources=%s rows=%s",
            match_id, league_key, result.get("status"),
            result.get("sources_attempted"), result.get("rows_seen"),
        )
    except Exception:
        logger.exception("match odds refresh failed match_id=%s league=%s", match_id, league_key)
    finally:
        with _odds_collection_lock:
            _odds_collection_matches.discard(match_id)


@app.post("/v1/predictions")
def predict(payload: PredictionRequest, db: Session = Depends(get_db)):
    match = db.get(Match, payload.match_id)
    if not match:
        raise HTTPException(status_code=404, detail="Match not found.")
    # Odds collection is best-effort and isolated from the prediction request:
    # a failed or slow source must never prevent the league model from running.
    threading.Thread(
        target=_collect_match_odds_in_background,
        args=(match.id, match.league_key),
        name=f"odds-refresh-{match.id}",
        daemon=True,
    ).start()
    result = run_prediction(db, match)
    result["odds_collection"] = {
        "status": "triggered",
        "mode": "background_best_effort",
        "note": "Collection runs independently; this prediction does not wait for source responses.",
    }
    if result["status"] not in {"completed", "partial"}:
        raise HTTPException(status_code=503, detail=result)
    return result
