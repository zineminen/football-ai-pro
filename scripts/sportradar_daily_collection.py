"""One-shot entrypoint for a dedicated Render Cron Job.

This deliberately does not start the FastAPI in-process background runner.
It reuses the audited, rate-limited league importer and exits after one pass.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys

from app.config import settings
from app.providers.sportradar_batch import AUTO_LEAGUES, _run_league, _state


async def main() -> int:
    if not settings.sportradar_api_key:
        print(json.dumps({"status": "blocked", "reason": "SPORTRADAR_API_KEY_missing"}))
        return 2

    _state.update({
        "status": "running",
        "enabled": True,
        "completed": 0,
        "current": None,
        "started_at": None,
        "last_error": None,
    })
    failures = []
    for league in AUTO_LEAGUES:
        try:
            ok = await _run_league(league)
            if not ok:
                failures.append({"league": league, "reason": "provider_entitlement_or_authentication"})
                break
        except Exception as exc:  # preserve earlier league writes; report exact failed league
            logging.exception("daily_collection_failed league=%s", league)
            failures.append({"league": league, "reason": type(exc).__name__})
            break

    result = {
        "status": "completed" if not failures else "partial_failure",
        "leagues_processed": len(AUTO_LEAGUES) - len(failures),
        "leagues_total": len(AUTO_LEAGUES),
        "historical_results_count": len(_state.get("historical_results", [])),
        "failures": failures,
        "note": "A completed collection pass is not a prediction run; match snapshots and model_runs are separate gates.",
    }
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
