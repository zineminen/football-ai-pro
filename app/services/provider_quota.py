"""Durable rolling-window quota guard for Sportradar trial requests.

Every outbound Soccer and Odds Comparison request reserves one ledger row
before network I/O. The PostgreSQL advisory lock makes the count-and-reserve
operation atomic across Render workers and GitHub-triggered requests.
"""
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select, text

from app.database import Base, SessionLocal, engine
from app.models import ProviderRequestUsage

TRIAL_WINDOW_DAYS = 30
TRIAL_REQUEST_LIMIT = 900  # reserve 100 calls below the nominal 1,000-call trial quota
MIN_REQUEST_INTERVAL_SECONDS = 1.1  # Shared 1 QPS trial throttle across Soccer and Odds Comparison.
RATE_LIMIT_COOLDOWN_ENDPOINT = "__rate_limit_cooldown__"
DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS = 6 * 60 * 60
_LOCK_KEY = 731104280


def reserve_provider_request(
    endpoint: str,
    *,
    provider: str = "sportradar",
    limit: int = TRIAL_REQUEST_LIMIT,
    window_days: int = TRIAL_WINDOW_DAYS,
) -> dict:
    """Atomically reserve one upstream request, failing closed on DB errors."""
    if limit < 1 or window_days < 1:
        raise ValueError("Quota limit and window must be positive.")

    # Also supports isolated provider-client tests that import no FastAPI app.
    ProviderRequestUsage.__table__.create(bind=engine, checkfirst=True)
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=window_days)

    with SessionLocal() as db:
        with db.begin():
            if db.get_bind().dialect.name == "postgresql":
                db.execute(text("SELECT pg_advisory_xact_lock(:lock_key)"), {"lock_key": _LOCK_KEY})
            cooldown_until = db.scalar(
                select(func.max(ProviderRequestUsage.requested_at))
                .where(
                    ProviderRequestUsage.provider == provider,
                    ProviderRequestUsage.endpoint == RATE_LIMIT_COOLDOWN_ENDPOINT,
                    ProviderRequestUsage.requested_at > now,
                )
            )
            used = db.scalar(
                select(func.count())
                .select_from(ProviderRequestUsage)
                .where(
                    ProviderRequestUsage.provider == provider,
                    ProviderRequestUsage.endpoint != RATE_LIMIT_COOLDOWN_ENDPOINT,
                    ProviderRequestUsage.requested_at >= cutoff,
                )
            ) or 0
            if cooldown_until is not None:
                cooldown_utc = cooldown_until.replace(tzinfo=timezone.utc) if cooldown_until.tzinfo is None else cooldown_until.astimezone(timezone.utc)
                return {
                    "allowed": False,
                    "used": int(used),
                    "limit": limit,
                    "remaining": max(0, limit - int(used)),
                    "window_days": window_days,
                    "cooldown_until": cooldown_utc.isoformat(),
                    "retry_after_seconds": max(0.0, (cooldown_utc - now).total_seconds()),
                }
            if used >= limit:
                return {
                    "allowed": False,
                    "used": int(used),
                    "limit": limit,
                    "remaining": 0,
                    "window_days": window_days,
                }
            # Reserve a globally spaced request slot while holding the same
            # database advisory lock used by every Render worker. Soccer and
            # Odds Comparison share the same Sportradar key and QPS budget.
            latest = db.scalar(
                select(func.max(ProviderRequestUsage.requested_at))
                .where(ProviderRequestUsage.provider == provider)
            )
            min_interval = MIN_REQUEST_INTERVAL_SECONDS if provider == "sportradar" else 0.0
            slot_at = now
            if latest is not None and min_interval > 0:
                latest_utc = latest.replace(tzinfo=timezone.utc) if latest.tzinfo is None else latest.astimezone(timezone.utc)
                slot_at = max(now, latest_utc + timedelta(seconds=min_interval))
            wait_seconds = max(0.0, (slot_at - now).total_seconds())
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
                "wait_seconds": wait_seconds,
                "scheduled_at": slot_at.isoformat(),
            }

def defer_provider_requests(
    retry_after_seconds: float | None = None,
    *,
    provider: str = "sportradar",
    default_cooldown_seconds: int = DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS,
) -> dict:
    """Persist a provider-wide cooldown after HTTP 429; no follow-up requests are sent meanwhile."""
    seconds = max(60.0, float(retry_after_seconds or default_cooldown_seconds))
    now = datetime.now(timezone.utc)
    cooldown_until = now + timedelta(seconds=seconds)
    ProviderRequestUsage.__table__.create(bind=engine, checkfirst=True)
    with SessionLocal() as db:
        with db.begin():
            if db.get_bind().dialect.name == "postgresql":
                db.execute(text("SELECT pg_advisory_xact_lock(:lock_key)"), {"lock_key": _LOCK_KEY})
            existing = db.scalar(
                select(ProviderRequestUsage)
                .where(
                    ProviderRequestUsage.provider == provider,
                    ProviderRequestUsage.endpoint == RATE_LIMIT_COOLDOWN_ENDPOINT,
                    ProviderRequestUsage.requested_at > now,
                )
                .order_by(ProviderRequestUsage.requested_at.desc())
                .limit(1)
            )
            if existing is not None:
                if existing.requested_at.tzinfo is None:
                    existing_until = existing.requested_at.replace(tzinfo=timezone.utc)
                else:
                    existing_until = existing.requested_at.astimezone(timezone.utc)
                cooldown_until = max(cooldown_until, existing_until)
                existing.requested_at = cooldown_until
            else:
                db.add(ProviderRequestUsage(
                    provider=provider,
                    endpoint=RATE_LIMIT_COOLDOWN_ENDPOINT,
                    requested_at=cooldown_until,
                ))
            db.flush()
    return {
        "provider": provider,
        "cooldown_until": cooldown_until.isoformat(),
        "retry_after_seconds": max(0.0, (cooldown_until - now).total_seconds()),
    }
