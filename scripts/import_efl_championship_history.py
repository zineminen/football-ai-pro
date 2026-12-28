#!/usr/bin/env python3
"""Cross-check EFL history against two public archives and persist in batches."""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from urllib.error import HTTPError, URLError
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
    transient_http_statuses = {408, 425, 429, 500, 502, 503, 504}
    for attempt in range(1, 7):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                result = json.loads(response.read().decode("utf-8"))
            if result.get("status") != "imported" or result.get("accepted") != len(records) or result.get("quarantined") != 0:
                raise RuntimeError(f"Import batch failed acceptance: {result}")
            return result
        except HTTPError as exc:
            if exc.code not in transient_http_statuses or attempt == 6:
                detail = exc.read().decode("utf-8", errors="replace")[:2000]
                raise RuntimeError(f"Import API HTTP {exc.code}: {detail}") from exc
            delay = min(60, 5 * (2 ** (attempt - 1)))
            print(json.dumps({
                "batch_retry": attempt,
                "http_status": exc.code,
                "retry_in_seconds": delay,
                "idempotent_retry": True,
            }), flush=True)
            time.sleep(delay)
        except (TimeoutError, URLError) as exc:
            if attempt == 6:
                raise
            delay = min(60, 5 * (2 ** (attempt - 1)))
            print(json.dumps({
                "batch_retry": attempt,
                "network_error": str(exc),
                "retry_in_seconds": delay,
                "idempotent_retry": True,
            }), flush=True)
            time.sleep(delay)
    raise RuntimeError("Import batch exhausted retry attempts.")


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
    deduplication = {
        "duplicate_groups_merged": 0,
        "duplicate_rows_removed": 0,
        "conflict_groups_quarantined": 0,
    }
    for start in range(0, len(records), 400):
        result = post_batch(records[start:start + 400])
        inserted += result["persistence"]["inserted"]
        already_present += result["persistence"]["already_present"]
        batch_deduplication = result["persistence"].get("deduplication") or {}
        for key in deduplication:
            deduplication[key] += int(batch_deduplication.get(key, 0) or 0)
        if deduplication["conflict_groups_quarantined"]:
            raise RuntimeError(
                "Canonical history dedupe found conflicting duplicate identities; "
                "training is blocked pending review."
            )
        print(json.dumps({
            "batch": start // 400 + 1,
            "accepted": result["accepted"],
            "inserted": result["persistence"]["inserted"],
            "already_present": result["persistence"]["already_present"],
            "duplicate_groups_merged": batch_deduplication.get("duplicate_groups_merged", 0),
            "duplicate_rows_removed": batch_deduplication.get("duplicate_rows_removed", 0),
        }))
    train_started_at = __import__("datetime").datetime.now(__import__("datetime").timezone.utc)
    training = None
    for attempt in range(1, 21):
        train_request = urllib.request.Request(
            f"{API_BASE}/v1/models/retrain/EFL_CHAMPIONSHIP",
            data=b"",
            headers={"X-Collection-Token": TOKEN},
            method="POST",
        )
        try:
            with urllib.request.urlopen(train_request, timeout=600) as response:
                training = json.loads(response.read().decode("utf-8"))
            if training.get("status") == "trained":
                break
            raise RuntimeError(f"Independent Championship model training failed: {training}")
        except HTTPError as exc:
            if exc.code not in {409, 429, 502, 503, 504}:
                raise
            # A gateway response can arrive while the API is committing the
            # artifact. Check durable state before ever submitting a second fit.
            try:
                with urllib.request.urlopen(f"{API_BASE}/v1/models/status/EFL_CHAMPIONSHIP", timeout=30) as response:
                    state = json.loads(response.read().decode("utf-8"))
                model = state
                trained_at = model.get("trained_at")
                if trained_at:
                    parsed = __import__("datetime").datetime.fromisoformat(trained_at.replace("Z", "+00:00"))
                    if parsed >= train_started_at and model.get("model_ready") is True:
                        training = {"status": "trained", "verified_via": "durable_model_artifact"}
                        break
            except Exception:
                pass
            if exc.code == 409:
                if attempt == 20:
                    raise
                delay = 30
            else:
                if attempt == 6:
                    raise
                delay = 300 if exc.code == 429 else 30
            print(json.dumps({"training_attempt": attempt, "http_status": exc.code, "retry_in_seconds": delay}))
            time.sleep(delay)
    if not training or training.get("status") != "trained":
        raise RuntimeError("EFL historical data imported, but independent model training did not complete.")

    # Verify the reported walk-forward window is aligned to the actual
    # chronological 60% boundary of the cross-checked EFL match dates.
    training_metrics = (training.get("training_result") or {}).get("metrics") or training.get("metrics") or {}
    walk_forward = training_metrics.get("walk_forward_validation") or {}
    folds = walk_forward.get("fold_details") or []
    distinct_dates = sorted({record["kickoff_utc"][:10] for record in records})
    expected_first_fold_date = distinct_dates[max(1, int(len(distinct_dates) * 0.60))]
    if not folds:
        raise RuntimeError("EFL training returned no walk-forward validation folds.")
    reported_first_fold_date = str(folds[0].get("validation_start_group", ""))[:10]
    if reported_first_fold_date != expected_first_fold_date:
        raise RuntimeError(
            "EFL walk-forward chronology mismatch: "
            f"expected {expected_first_fold_date}, got {reported_first_fold_date}."
        )
    challenger = training_metrics.get("expanded_feature_challenger") or {}
    if not isinstance(challenger.get("class_diagnostics"), dict):
        raise RuntimeError("EFL challenger class diagnostics are missing; refusing validation sign-off.")

    print(json.dumps({
        "status": "completed",
        "league_key": "EFL_CHAMPIONSHIP",
        "cross_check_report": report,
        "accepted": len(records),
        "inserted": inserted,
        "already_present": already_present,
        "deduplication": deduplication,
        "kickoff_precision": "date_only",
        "training": training,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
