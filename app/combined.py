"""Run the durable queue consumer in-process to avoid a separately billed worker."""
from __future__ import annotations

import logging
import threading
import time

from app.main import app
from app.worker import main as training_worker_main

logger = logging.getLogger("fapro.worker.supervisor")


def _supervise_training_worker() -> None:
    retry_delay = 15
    while True:
        try:
            training_worker_main()
            retry_delay = 15
        except Exception:
            logger.exception("in-process training worker stopped; retrying")
            time.sleep(retry_delay)
            retry_delay = min(120, retry_delay * 2)


_worker_thread = threading.Thread(
    target=_supervise_training_worker,
    name="fapro-training-worker",
    daemon=True,
)
_worker_thread.start()
app.state.training_worker_thread = _worker_thread
logger.info("in-process durable training worker launched")
