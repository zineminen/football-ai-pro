"""Read-only chronological A/B evaluation of 1.3 vs 1.4 draw-proximity features.

Requires FOOTBALL_AI_PRO_READONLY_DATABASE_URL (or DATABASE_URL) pointing to a
read-only PostgreSQL role. This command never writes model artifacts or app data.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.orm import Session

# The experiment accepts a dedicated read-only secret and maps it to the app setting.
if os.getenv("FOOTBALL_AI_PRO_READONLY_DATABASE_URL"):
    os.environ["DATABASE_URL"] = os.environ["FOOTBALL_AI_PRO_READONLY_DATABASE_URL"]

from app.database import engine
from app.leagues import LEAGUES
from app.models_history import HistoricalMatchRecord
from app.services.league_model import (
    _build_rows,
    _walk_forward_validation,
    _has_half_time_record,
)


def _load_verified_records(db: Session, league_key: str) -> list[HistoricalMatchRecord]:
    records = list(db.scalars(
        select(HistoricalMatchRecord)
        .where(
            HistoricalMatchRecord.league_key == league_key,
            HistoricalMatchRecord.validation_status == "accepted",
            HistoricalMatchRecord.evidence_status.in_(
                ["official_confirmed", "user_screenshot_confirmed"]
            ),
            HistoricalMatchRecord.match_status.in_(["closed", "ended", "finished"]),
        )
        .order_by(HistoricalMatchRecord.kickoff_utc.asc(), HistoricalMatchRecord.id.asc())
    ))

    # Mirror production's one-event deduplication rule without mutating records.
    deduplicated: dict[str, HistoricalMatchRecord] = {}
    for record in records:
        event_key = record.provider_match_id or f"row:{record.id}"
        previous = deduplicated.get(event_key)
        if previous is None:
            deduplicated[event_key] = record
            continue
        current_rich = int(_has_half_time_record(record))
        previous_rich = int(_has_half_time_record(previous))
        current_time = record.imported_at or record.observed_at
        previous_time = previous.imported_at or previous.observed_at
        if current_rich > previous_rich or (
            current_rich == previous_rich and current_time > previous_time
        ):
            deduplicated[event_key] = record

    return sorted(
        deduplicated.values(),
        key=lambda row: (
            row.kickoff_utc or datetime.min.replace(tzinfo=timezone.utc),
            row.id,
        ),
    )


def _summarize(result: dict[str, Any]) -> dict[str, Any]:
    folds = result.get("fold_details", [])
    n = sum(int(fold["validation_matches"]) for fold in folds)
    if not n:
        return {
            "validation_matches": 0,
            "accuracy": None,
            "brier_score": None,
            "log_loss": None,
            "draw_recall": None,
            "draw_precision": None,
            "draw_f1": None,
            "draw_top_picks": 0,
            "fold_count": len(folds),
        }
    weighted = lambda key: sum(
        float(fold[key]) * int(fold["validation_matches"]) for fold in folds
    ) / n
    diagnostics = result.get("class_diagnostics", {})
    recall = diagnostics.get("class_recall", {})
    predicted = diagnostics.get("predicted_class_counts", {})
    confusion = diagnostics.get("confusion_matrix_true_by_predicted", {})
    draw_true_positives = int(confusion.get("draw", {}).get("draw", 0))
    draw_predictions = int(predicted.get("draw", 0))
    draw_precision = draw_true_positives / draw_predictions if draw_predictions else None
    draw_recall = recall.get("draw")
    draw_f1 = (
        2 * draw_precision * draw_recall / (draw_precision + draw_recall)
        if draw_precision is not None and draw_recall is not None
        and draw_precision + draw_recall > 0 else None
    )
    return {
        "validation_matches": n,
        "accuracy": weighted("model_accuracy"),
        "brier_score": result.get("model_brier_score"),
        "log_loss": weighted("model_log_loss"),
        "draw_recall": draw_recall,
        "draw_precision": draw_precision,
        "draw_f1": draw_f1,
        "draw_top_picks": draw_predictions,
        "fold_count": len(folds),
        "improved_folds_vs_prevalence": result.get("improved_folds"),
        # Preserve the nested chronological draw-bias experiment; it is essential draw-specific evidence.
        "nested_draw_calibration_experiment": result.get("nested_draw_calibration_experiment"),
        "fold_details": [
            {
                "fold": fold.get("fold"),
                "train_matches": fold.get("train_matches"),
                "validation_matches": fold.get("validation_matches"),
                "validation_class_counts": fold.get("validation_class_counts"),
                "validation_draw_count": (fold.get("validation_class_counts") or {}).get("draw", 0),
                "validation_draw_rate": (
                    (fold.get("validation_class_counts") or {}).get("draw", 0)
                    / fold["validation_matches"]
                    if fold.get("validation_matches") else None
                ),
                "draw_sample_status": (
                    "low_draw_sample" if (fold.get("validation_class_counts") or {}).get("draw", 0) < 10
                    else "usable_for_fold_diagnostic"
                ),
                "predicted_class_counts": fold.get("predicted_class_counts"),
                "class_recall": fold.get("class_recall"),
                "nested_draw_calibration": fold.get("nested_draw_calibration"),
                "draw_probability_calibration_bins": fold.get("draw_probability_calibration_bins"),
            }
            for fold in folds
        ],
    }


def evaluate(db: Session) -> dict[str, Any]:
    output: dict[str, Any] = {
        "status": "completed",
        "evaluation": "same verified records; expanding chronological windows; whole kickoff groups",
        "baseline": "fapro-softmax-1.3-kickoff-grouped (first four features)",
        "candidate": "fapro-softmax-1.4-draw-proximity (seven features)",
        "production_artifacts_written": False,
        "leagues": {},
    }
    for league_key in LEAGUES:
        records = _load_verified_records(db, league_key)
        rows, _, _, teams = _build_rows(records)
        valid_records = [
            row for row in records
            if row.home_team_id and row.away_team_id
            and row.home_score is not None and row.away_score is not None
        ]
        # _build_rows skips only rows missing the same required fields.
        if len(rows) != len(valid_records):
            raise RuntimeError(
                f"{league_key}: feature/record alignment mismatch "
                f"({len(rows)} != {len(valid_records)}); refusing evaluation"
            )
        group_keys = [
            row.kickoff_utc if row.kickoff_utc is not None else ("missing", row.id)
            for row in valid_records
        ]
        baseline_rows = [(features[:4], label) for features, label in rows]
        baseline = _walk_forward_validation(
            baseline_rows, group_keys=group_keys, folds=4, initial_train_fraction=0.60
        )
        candidate = _walk_forward_validation(
            rows, group_keys=group_keys, folds=4, initial_train_fraction=0.60
        )
        output["leagues"][league_key] = {
            "verified_matches": len(rows),
            "team_count": len(teams),
            "baseline_1_3": _summarize(baseline),
            "candidate_1_4": _summarize(candidate),
            "candidate_brier_delta": (
                _summarize(candidate)["brier_score"] - _summarize(baseline)["brier_score"]
                if _summarize(candidate)["brier_score"] is not None
                and _summarize(baseline)["brier_score"] is not None else None
            ),
            "candidate_log_loss_delta": (
                _summarize(candidate)["log_loss"] - _summarize(baseline)["log_loss"]
                if _summarize(candidate)["log_loss"] is not None
                and _summarize(baseline)["log_loss"] is not None else None
            ),
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="/tmp/draw-proximity-ab.json")
    args = parser.parse_args()
    if not (os.getenv("FOOTBALL_AI_PRO_READONLY_DATABASE_URL") or os.getenv("DATABASE_URL")):
        raise SystemExit(
            "Missing FOOTBALL_AI_PRO_READONLY_DATABASE_URL; configure a read-only PostgreSQL URL."
        )

    # Enforce transaction-level read-only mode before any ORM SELECT.
    with engine.connect() as connection:
        with connection.begin():
            connection.execute(text("SET TRANSACTION READ ONLY"))
            with Session(bind=connection, autoflush=False, autocommit=False) as db:
                report = evaluate(db)

    report["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "output": str(target),
        "leagues_evaluated": len(report["leagues"]),
        "production_artifacts_written": False,
    }, indent=2))


if __name__ == "__main__":
    main()
