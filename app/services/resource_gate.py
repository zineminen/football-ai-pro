"""Process- and database-wide gate for memory-intensive training and crawling."""

import threading
from contextlib import contextmanager

from sqlalchemy import text

# Render can run more than one API/worker instance. A process-local lock alone
# permits each replica to start a full crawler or trainer at the same time.
# The PostgreSQL advisory lock serializes those operations across replicas.
HEAVY_OPERATION_LOCK = threading.Lock()
_OWNER_LOCK = threading.Lock()
_HEAVY_OPERATION_OWNER: str | None = None
_LOCK_CONNECTION = None
_ADVISORY_LOCK_KEY = 0x464150524F  # stable, application-specific "FAPRO" key


def acquire_heavy_operation(owner: str, timeout: float = -1) -> bool:
    """Acquire the local gate and a shared PostgreSQL advisory lock."""
    acquired = HEAVY_OPERATION_LOCK.acquire(True, timeout)
    if not acquired:
        return False

    global _HEAVY_OPERATION_OWNER, _LOCK_CONNECTION
    connection = None
    try:
        # Import lazily to avoid a module cycle during application startup.
        from app.database import engine

        if engine.dialect.name == "postgresql":
            connection = engine.connect()
            shared_acquired = bool(connection.execute(
                text("SELECT pg_try_advisory_lock(:lock_key)"),
                {"lock_key": _ADVISORY_LOCK_KEY},
            ).scalar())
            connection.commit()
            if not shared_acquired:
                connection.close()
                HEAVY_OPERATION_LOCK.release()
                return False
            _LOCK_CONNECTION = connection
        with _OWNER_LOCK:
            _HEAVY_OPERATION_OWNER = owner
        return True
    except Exception:
        if connection is not None:
            try:
                connection.invalidate()
            except Exception:
                pass
            try:
                connection.close()
            except Exception:
                pass
        HEAVY_OPERATION_LOCK.release()
        return False


def release_heavy_operation(owner: str | None = None) -> None:
    """Release the shared lock before releasing the process-local gate."""
    global _HEAVY_OPERATION_OWNER, _LOCK_CONNECTION
    connection = _LOCK_CONNECTION
    _LOCK_CONNECTION = None
    if connection is not None:
        try:
            connection.execute(
                text("SELECT pg_advisory_unlock(:lock_key)"),
                {"lock_key": _ADVISORY_LOCK_KEY},
            )
            connection.commit()
        except Exception:
            # Invalidate the pooled DBAPI connection so PostgreSQL closes the
            # session and releases any advisory lock that could not be unlocked.
            try:
                connection.invalidate()
            except Exception:
                pass
        finally:
            try:
                connection.close()
            except Exception:
                pass
    with _OWNER_LOCK:
        _HEAVY_OPERATION_OWNER = None
    HEAVY_OPERATION_LOCK.release()


def heavy_operation_owner() -> str | None:
    with _OWNER_LOCK:
        return _HEAVY_OPERATION_OWNER


@contextmanager
def heavy_operation(owner: str):
    if not acquire_heavy_operation(owner):
        raise RuntimeError(f"could not acquire shared memory gate for {owner}")
    try:
        yield
    finally:
        release_heavy_operation(owner)
