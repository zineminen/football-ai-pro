"""Process-local gate for memory-intensive training and full-league crawling."""

import threading
from contextlib import contextmanager

# The free Render API instance has a 512 MiB memory ceiling. Training and
# full-league HTML/JSON collection must not allocate their working sets together.
HEAVY_OPERATION_LOCK = threading.Lock()
_OWNER_LOCK = threading.Lock()
_HEAVY_OPERATION_OWNER: str | None = None


def acquire_heavy_operation(owner: str, timeout: float = -1) -> bool:
    """Acquire the process memory gate and record the owning operation."""
    acquired = HEAVY_OPERATION_LOCK.acquire(True, timeout)
    if acquired:
        global _HEAVY_OPERATION_OWNER
        with _OWNER_LOCK:
            _HEAVY_OPERATION_OWNER = owner
    return acquired


def release_heavy_operation(owner: str | None = None) -> None:
    """Release the process memory gate and clear its diagnostic owner."""
    global _HEAVY_OPERATION_OWNER
    with _OWNER_LOCK:
        _HEAVY_OPERATION_OWNER = None
    HEAVY_OPERATION_LOCK.release()


def heavy_operation_owner() -> str | None:
    with _OWNER_LOCK:
        return _HEAVY_OPERATION_OWNER


@contextmanager
def heavy_operation(owner: str):
    if not acquire_heavy_operation(owner):
        raise RuntimeError(f"could not acquire memory gate for {owner}")
    try:
        yield
    finally:
        release_heavy_operation(owner)
