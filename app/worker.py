"""Durable PostgreSQL-backed training worker hosted inside the existing API process."""
from __future__ import annotations

import os
import socket
import time
import logging
import threading
from datetime import datetime, timezone, timedelta

from sqlalchemy import select, text, func
from sqlalchemy.orm import Session

from app.database import Base, engine, SessionLocal
from app.models import TrainingJob, WorkerHeartbeat
from app.models_history import HistoricalMatchRecord  # register all tables
from app.models_trained import LeagueModelArtifact
from app.services.league_model import train_league_model, MIN_TRAINING_MATCHES, MODEL_VERSION
from app.services.resource_gate import heavy_operation

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("fapro.worker")
WORKER_ID = f"{socket.gethostname()}:{os.getpid()}"
POLL_SECONDS = int(os.getenv("TRAINING_WORKER_POLL_SECONDS", "5"))
RECOVERY_STALE_SECONDS = int(os.getenv("TRAINING_WORKER_STALE_SECONDS", "90"))
HEARTBEAT_SECONDS = 30
_last_heartbeat = 0.0


def _touch_heartbeat() -> None:
    global _last_heartbeat
    now_mono = time.monotonic()
    if now_mono - _last_heartbeat < HEARTBEAT_SECONDS:
        return
    with SessionLocal() as db:
        row = db.get(WorkerHeartbeat, WORKER_ID)
        if row is None:
            row = WorkerHeartbeat(worker_id=WORKER_ID)
            db.add(row)
        row.last_seen_at = datetime.now(timezone.utc)
        db.commit()
    _last_heartbeat = now_mono


def _claim_job() -> int | None:
    with SessionLocal() as db:
        if db.bind.dialect.name == "postgresql":
            row = db.execute(text("""
                UPDATE training_jobs
                   SET status='running', attempts=attempts+1,
                       started_at=:now, lease_owner=:owner, error=NULL
                 WHERE id = (
                    SELECT id FROM training_jobs
                     WHERE status='queued'
                     ORDER BY created_at, id
                     FOR UPDATE SKIP LOCKED LIMIT 1
                 )
                RETURNING id
            """), {"now": datetime.now(timezone.utc), "owner": WORKER_ID}).first()
            db.commit()
            return int(row[0]) if row else None
        job = db.scalar(select(TrainingJob).where(TrainingJob.status == "queued").order_by(TrainingJob.created_at, TrainingJob.id).limit(1))
        if not job:
            return None
        job.status, job.attempts, job.started_at, job.lease_owner = "running", job.attempts + 1, datetime.now(timezone.utc), WORKER_ID
        db.commit()
        return job.id


def _execute(job_id: int) -> None:
    with SessionLocal() as db:
        job = db.get(TrainingJob, job_id)
        if not job or job.status != "running" or job.lease_owner != WORKER_ID:
            return
        league = job.league_key
        try:
            log.info("training job waiting for memory gate job=%s league=%s", job.id, league)
            with heavy_operation(f"training:{job.id}:{league}"):
                log.info("training job acquired memory gate job=%s league=%s", job.id, league)
                result = train_league_model(db, league)
            log.info("training job released memory gate job=%s league=%s", job.id, league)
            db.refresh(job)
            job.result = result if isinstance(result, dict) else {"result": str(result)}
            if result.get("status") == "trained":
                job.status = "completed"
                job.error = None
            else:
                job.status = "failed"
                job.error = f"Training returned {result.get('status', 'unknown_status')}"
            job.finished_at = datetime.now(timezone.utc)
            db.commit()
            log.info("training job=%s league=%s status=%s", job_id, league, job.status)
        except Exception as exc:
            db.rollback()
            job = db.get(TrainingJob, job_id)
            if job:
                job.error = f"{type(exc).__name__}: {exc}"[:4000]
                job.lease_owner = None
                if job.attempts < job.max_attempts:
                    job.status = "queued"
                else:
                    job.status = "failed"
                    job.finished_at = datetime.now(timezone.utc)
                db.commit()
            log.exception("training job failed job=%s league=%s", job_id, league)


def _recover_interrupted_jobs() -> None:
    # Recover by the owning worker's heartbeat, not job age. A healthy long
    # training run may exceed the stale window; its heartbeat must protect it.
    stale_before = datetime.now(timezone.utc) - timedelta(seconds=RECOVERY_STALE_SECONDS)
    with SessionLocal() as db:
        rows = db.scalars(select(TrainingJob).where(
            TrainingJob.status == "running",
        )).all()
        for job in rows:
            heartbeat = db.get(WorkerHeartbeat, job.lease_owner) if job.lease_owner else None
            last_seen = heartbeat.last_seen_at if heartbeat else None
            if last_seen is not None and last_seen.tzinfo is None:
                last_seen = last_seen.replace(tzinfo=timezone.utc)
            if last_seen is not None and last_seen >= stale_before:
                continue
            # If no heartbeat row exists yet, allow a newly claimed job its
            # initial grace period before treating the lease as interrupted.
            started_at = job.started_at
            if started_at is not None and started_at.tzinfo is None:
                started_at = started_at.replace(tzinfo=timezone.utc)
            if last_seen is None and started_at is not None and started_at >= stale_before:
                continue
            job.lease_owner = None
            if job.attempts < job.max_attempts:
                job.status = "queued"
                job.error = "Worker heartbeat became stale; durable job re-queued."
            elif not (
                isinstance(job.result, dict)
                and job.result.get("recovery_retry_extension_used") is True
            ):
                # Grant one bounded recovery-only retry when a worker disappears
                # at the configured attempt limit. A second stale failure is final.
                job.max_attempts += 1
                job.result = {"recovery_retry_extension_used": True}
                job.status = "queued"
                job.error = "Worker heartbeat became stale at the attempt limit; one recovery-only retry was granted."
            else:
                job.status = "failed"
                job.error = "Worker heartbeat became stale after the recovery-only retry was exhausted."
                job.finished_at = datetime.now(timezone.utc)
        # Rescue a recent lease already marked failed by the prior recovery policy.
        # Restrict this to the exact stale-worker error and a short window so older
        # unrelated failed jobs are not reopened.
        recent_cutoff = datetime.now(timezone.utc) - timedelta(minutes=10)
        recently_stale_failed = db.scalars(select(TrainingJob).where(
            TrainingJob.status == "failed",
            TrainingJob.error == "Worker heartbeat became stale and maximum attempts were exhausted.",
            TrainingJob.started_at >= recent_cutoff,
        )).all()
        for failed_job in recently_stale_failed:
            if (
                isinstance(failed_job.result, dict)
                and failed_job.result.get("recovery_retry_extension_used") is True
            ):
                continue
            failed_job.max_attempts += 1
            failed_job.result = {"recovery_retry_extension_used": True}
            failed_job.status = "queued"
            failed_job.finished_at = None
            failed_job.lease_owner = None
            failed_job.error = "Recent stale worker lease recovered; one bounded retry was granted."
        db.commit()



def _enqueue_stale_target_models() -> None:
    """Queue initial/replacement fits once verified result history reaches the minimum."""
    target_leagues = (
        "EPL", "EFL_CHAMPIONSHIP", "LALIGA", "SERIE_A",
        "BUNDESLIGA", "LIGUE_1", "J_LEAGUE", "A_LEAGUE_MEN",
    )
    evidence_statuses = (
        "official_confirmed", "user_screenshot_confirmed",
        "independently_cross_checked", "cross_checked", "result_history_match",
        "independent_result_source_and_accepted_history_match",
    )
    gate_name = (
        "complete_team_technical_stats AND complete_player_match_stats AND pre_match_player_form "
        "AND verified_pre_match_XI AND pre_match_availability_for_both_teams AND verified_pre_match_odds"
    )
    queued = []
    with SessionLocal() as db:
        for league in target_leagues:
            filters = (
                HistoricalMatchRecord.league_key == league,
                HistoricalMatchRecord.validation_status == "accepted",
                HistoricalMatchRecord.evidence_status.in_(evidence_statuses),
                HistoricalMatchRecord.match_status.in_(("closed", "ended", "finished")),
                HistoricalMatchRecord.kickoff_utc.is_not(None),
                HistoricalMatchRecord.home_score.is_not(None),
                HistoricalMatchRecord.away_score.is_not(None),
                HistoricalMatchRecord.home_team_id.is_not(None),
                HistoricalMatchRecord.away_team_id.is_not(None),
            )
            summary = db.execute(select(
                func.count(HistoricalMatchRecord.id),
                func.max(HistoricalMatchRecord.kickoff_utc),
                func.max(HistoricalMatchRecord.observed_at),
            ).where(*filters)).one()
            match_count, latest_kickoff, latest_observed = summary
            if int(match_count or 0) < MIN_TRAINING_MATCHES:
                continue

            # Fast candidate preflight: result-only rows must never enqueue a
            # model fit. The model's Python gate still validates every field;
            # this SQL gate prevents repeatedly launching expensive jobs when
            # the six required evidence families are absent altogether.
            dialect = db.get_bind().dialect.name
            if dialect == "postgresql":
                strict_count = db.execute(text("""
                    SELECT COUNT(*)
                      FROM historical_match_records
                     WHERE league_key = :league
                       AND validation_status = 'accepted'
                       AND evidence_status IN (
                           'official_confirmed', 'user_screenshot_confirmed',
                           'independently_cross_checked', 'cross_checked',
                           'result_history_match',
                           'independent_result_source_and_accepted_history_match'
                       )
                       AND match_status IN ('closed', 'ended', 'finished')
                       AND jsonb_typeof(raw_record::jsonb->'postmatch_team_stats') = 'object'
                       AND jsonb_typeof(raw_record::jsonb->'postmatch_player_stats') = 'array'
                       AND CASE WHEN jsonb_typeof(raw_record::jsonb->'postmatch_player_stats') = 'array'
                                THEN jsonb_array_length(raw_record::jsonb->'postmatch_player_stats') >= 18
                                ELSE FALSE END
                       AND jsonb_typeof(raw_record::jsonb->'pre_match_player_form') = 'object'
                       AND jsonb_typeof(raw_record::jsonb->'pre_match_lineup') = 'object'
                       AND jsonb_typeof(raw_record::jsonb->'pre_match_availability') = 'object'
                       AND jsonb_typeof(raw_record::jsonb->'pre_match_odds_quotes') = 'array'
                       AND CASE WHEN jsonb_typeof(raw_record::jsonb->'pre_match_odds_quotes') = 'array'
                                THEN jsonb_array_length(raw_record::jsonb->'pre_match_odds_quotes') > 0
                                ELSE FALSE END
                """), {"league": league}).scalar() or 0
            elif dialect == "sqlite":
                strict_count = db.execute(text("""
                    SELECT COUNT(*)
                      FROM historical_match_records
                     WHERE league_key = :league
                       AND validation_status = 'accepted'
                       AND json_type(raw_record, '$.postmatch_team_stats') = 'object'
                       AND json_type(raw_record, '$.postmatch_player_stats') = 'array'
                       AND json_type(raw_record, '$.pre_match_player_form') = 'object'
                       AND json_type(raw_record, '$.pre_match_lineup') = 'object'
                       AND json_type(raw_record, '$.pre_match_availability') = 'object'
                       AND json_type(raw_record, '$.pre_match_odds_quotes') = 'array'
                """), {"league": league}).scalar() or 0
            else:
                strict_count = 0
            if int(strict_count) < MIN_TRAINING_MATCHES:
                continue

            home_ids = set(db.scalars(
                select(HistoricalMatchRecord.home_team_id).where(*filters).distinct()
            ).all())
            away_ids = set(db.scalars(
                select(HistoricalMatchRecord.away_team_id).where(*filters).distinct()
            ).all())
            team_count = len(home_ids | away_ids)
            if team_count < 8:
                continue

            active = db.scalar(select(TrainingJob.id).where(
                TrainingJob.league_key == league,
                TrainingJob.status.in_(("queued", "running")),
            ).limit(1))
            if active is not None:
                continue

            artifact = db.scalar(select(LeagueModelArtifact).where(
                LeagueModelArtifact.league_key == league,
            ))
            if (
                artifact is not None
                and artifact.model_version == MODEL_VERSION
                and artifact.last_training_match_at is not None
                and latest_kickoff is not None
                and artifact.last_training_match_at >= latest_kickoff
            ):
                continue

            latest_job = db.scalar(select(TrainingJob).where(
                TrainingJob.league_key == league,
            ).order_by(TrainingJob.id.desc()).limit(1))
            if (
                latest_job is not None
                and latest_job.status == "failed"
                and isinstance(latest_job.result, dict)
                and latest_job.result.get("training_data_quality_gate") == gate_name
                and latest_job.finished_at is not None
                and latest_observed is not None
                and latest_observed <= latest_job.finished_at
            ):
                continue

            job = TrainingJob(
                league_key=league, status="queued", attempts=0, max_attempts=4,
            )
            db.add(job)
            db.flush()
            queued.append((league, int(match_count), int(strict_count), team_count, job.id))
        db.commit()
    for league, match_count, strict_count, team_count, job_id in queued:
        log.info(
            "initial strict-evidence training queued league=%s result_matches=%s strict_eligible=%s teams=%s job=%s",
            league, match_count, strict_count, team_count, job_id,
        )
    if not queued:
        log.info("no stale league model met the verified-history training minimum")


def _heartbeat_loop() -> None:
    """Keep the worker lease alive while a long model fit is running."""
    while True:
        try:
            _touch_heartbeat()
        except Exception:
            log.exception("training worker heartbeat update failed")
        time.sleep(5)


def main() -> None:
    Base.metadata.create_all(bind=engine)
    _recover_interrupted_jobs()
    _enqueue_stale_target_models()
    log.info("in-process training worker started id=%s", WORKER_ID)
    threading.Thread(
        target=_heartbeat_loop,
        name="fapro-worker-heartbeat",
        daemon=True,
    ).start()
    last_recovery = time.monotonic()
    while True:
        if time.monotonic() - last_recovery >= 60:
            _recover_interrupted_jobs()
            last_recovery = time.monotonic()
        job_id = _claim_job()
        if job_id is None:
            time.sleep(POLL_SECONDS)
            continue
        _execute(job_id)


if __name__ == "__main__":
    main()
