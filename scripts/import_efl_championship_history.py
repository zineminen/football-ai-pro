#!/usr/bin/env python3
"""Cross-check EFL history against two public archives and persist in batches."""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.public_efl_history import collect_cross_checked_efl_history

API_BASE = os.environ.get("FOOTBALL_AI_PRO_API", "https://football-ai-pro-api.onrender.com").rstrip("/")
TOKEN = os.environ.get("FAP_COLLECTION_TOKEN", "")


def post_batch(records):
    body = json.dumps({"records": records}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        f"{API_BASE}/v1/history/public-import/efl-championship",
        data=body,
        headers={
            "Content-Type": "application/json",
            "X-Collection-Token": TOKEN,
            "User-Agent": "FootballAIPro-EFL-HistoryImporter/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))
    if result.get("status") != "imported" or result.get("accepted") != len(records) or result.get("quarantined") != 0:
        raise RuntimeError(f"Import batch failed acceptance: {result}")
    return result


def main():
    health_url = f"{API_BASE}/v1/history/public-import/efl-championship/health"
    for attempt in range(36):
        try:
            with urllib.request.urlopen(health_url, timeout=15) as response:
                if json.loads(response.read().decode()).get("status") == "ready":
                    break
        except Exception:
            time.sleep(10)
    else:
        raise RuntimeError("Render public EFL import endpoint did not become ready.")
    if not TOKEN:
        raise RuntimeError("FAP_COLLECTION_TOKEN is required.")
    records, report = collect_cross_checked_efl_history()
    inserted = already_present = 0
    for start in range(0, len(records), 400):
        result = post_batch(records[start:start + 400])
        inserted += result["persistence"]["inserted"]
        already_present += result["persistence"]["already_present"]
        print(json.dumps({
            "batch": start // 400 + 1,
            "accepted": result["accepted"],
            "inserted": result["persistence"]["inserted"],
            "already_present": result["persistence"]["already_present"],
        }))
    train_request = urllib.request.Request(
        f"{API_BASE}/v1/models/retrain/EFL_CHAMPIONSHIP",
        data=b"",
        headers={"X-Collection-Token": TOKEN},
        method="POST",
    )
    with urllib.request.urlopen(train_request, timeout=240) as response:
        training = json.loads(response.read().decode("utf-8"))
    if training.get("status") != "trained":
        raise RuntimeError(f"Independent Championship model training failed: {training}")
    print(json.dumps({
        "training": training,
        "status": "completed",
        "league_key": "EFL_CHAMPIONSHIP",
        "cross_check_report": report,
        "accepted": len(records),
        "inserted": inserted,
        "already_present": already_present,
        "kickoff_precision": "date_only",
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
