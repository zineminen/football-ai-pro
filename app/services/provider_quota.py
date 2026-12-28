"""Durable rolling-window quota guard and cross-worker request scheduler.

Reservations are made transactionally so Render workers and GitHub-triggered jobs
share one provider-wide request cadence. Cooldowns are durable across processes.
"""
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select, text

from app.database import SessionLocal, engine
from app.models import ProviderRequestUsage, ProviderThrottleState

TRIAL_WINDOW_DAYS = 30
TRIAL_REQUEST_LIMIT = 900  # reserve 100 calls below the nominal 1,000-call trial quota
MIN_REQUEST_INTERVAL_SECONDS = 1.1
MAX_QUEUE_DELAY_SECONDS = 10.0
_LOCK_KEY = 731104280


def _as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def reserve_provider_request(
    endpoint: str,
    *,
    provider: str = "sportradar",
    limit: int = TRIAL_REQUEST_LIMIT,
    window_days: int = TRIAL_WINDOW_DAYS,
    min_interval_seconds: float = MIN_REQUEST_INTERVAL_SECONDS,
    max_queue_delay_seconds: float = MAX_QUEUE_DELAY_SECONDS,
) -> dict:
    """Atomically reserve quota and a globally spaced request slot; fail closed."""
    if limit < 1 or window_days < 1 or min_interval_seconds < 0 or max_queue_delay_seconds < 0:
        raise ValueError("Quota, window, and scheduling limits must be non-negative and valid.")

    ProviderRequestUsage.__table__.create(bind=engine, checkfirst=True)
    ProviderThrottleState.__table__.create(bind=engine, checkfirst=True)
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=window_days)

    with SessionLocal() as db:
        with db.begin():
            if db.get_bind().dialect.name == "postgresql":
                db.execute(text("SELECT pg_advisory_xact_lock(:lock_key)"), {"lock_key": _LOCK_KEY})

            throttle = db.get(ProviderThrottleState, provider)
            if throttle:
                blocked_until = _as_utc(throttle.blocked_until)
                if blocked_until > now:
                    return {
                        "allowed": False,
                        "reason": "provider_cooldown",
                        "cooldown_reason": throttle.reason,
                        "retry_after_seconds": round((blocked_until - now).total_seconds(), 3),
                    }

            used = db.scalar(
                select(func.count())
                .select_from(ProviderRequestUsage)
                .where(
                    ProviderRequestUsage.provider == provider,
                    ProviderRequestUsage.requested_at >= cutoff,
                )
            ) or 0
            if used >= limit:
                return {
                    "allowed": False,
                    "reason": "trial_quota_guard",
                    "used": int(used),
                    "limit": limit,
                    "remaining": 0,
                    "window_days": window_days,
                }

            latest = db.scalar(
                select(func.max(ProviderRequestUsage.requested_at))
                .where(ProviderRequestUsage.provider == provider)
            )
            slot_at = max(now, _as_utc(latest) + timedelta(seconds=min_interval_seconds)) if latest else now
            wait_seconds = max(0.0, (slot_at - now).total_seconds())
            if wait_seconds > max_queue_delay_seconds:
                return {
                    "allowed": False,
                    "reason": "provider_queue_backpressure",
                    "retry_after_seconds": round(wait_seconds, 3),
                    "max_queue_delay_seconds": max_queue_delay_seconds,
                }

            db.add(ProviderRequestUsage(
                provider=provider,
                endpoint=endpoint[:240],
                requested_at=slot_at,
            ))
            db.flush()
            return {
                "allowed": True,
                "used": int(used) + 1,
                "limit": limit,
                "remaining": max(0, limit - int(used) - 1),
                "window_days": window_days,
                "scheduled_at": slot_at.isoformat(),
                "wait_seconds": round(wait_seconds, 3),
            }


def mark_provider_cooldown(
    provider: str = "sportradar",
    *,
    seconds: float,
    reason: str,
) -> dict:
    """Persist a provider-wide cooldown so all workers stop sending requests."""
    if seconds <= 0:
        seconds = 1.0
    ProviderThrottleState.__table__.create(bind=engine, checkfirst=True)
    now = datetime.now(timezone.utc)
    blocked_until = now + timedelta(seconds=seconds)
    with SessionLocal() as db:
        with db.begin():
            if db.get_bind().dialect.name == "postgresql":
                db.execute(text("SELECT pg_advisory_xact_lock(:lock_key)"), {"lock_key": _LOCK_KEY})
            state = db.get(ProviderThrottleState, provider)
            if state is None:
                state = ProviderThrottleState(
                    provider=provider,
                    blocked_until=blocked_until,
                    reason=reason[:48],
                    updated_at=now,
                )
                db.add(state)
            else:
                existing = _as_utc(state.blocked_until)
                if blocked_until > existing:
                    state.blocked_until = blocked_until
                    state.reason = reason[:48]
                state.updated_at = now
            db.flush()
    return {"provider": provider, "blocked_until": blocked_until.isoformat(), "reason": reason}
