"""Read-only audit of completed online predictions against verified final results.

The audit keeps only the latest completed pre-kickoff run per provider event and
model version. It never writes to the database or model artifacts.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import text

if os.getenv("FOOTBALL_AI_PRO_READONLY_DATABASE_URL"):
    os.environ["DATABASE_URL"] = os.environ["FOOTBALL_AI_PRO_READONLY_DATABASE_URL"]

from app.database import engine

AUDIT_SQL = text("""
WITH ranked_results AS (
    SELECT
        h.*,
        ROW_NUMBER() OVER (
            PARTITION BY h.league_key, h.provider_match_id
            ORDER BY
                CASE WHEN (
                    COALESCE(h.raw_record::jsonb ? 'half_time_home_score', false)
                    OR COALESCE(h.raw_record::jsonb ? 'half_time_away_score', false)
                ) THEN 1 ELSE 0 END DESC,
                COALESCE(h.imported_at, h.observed_at) DESC,
                h.id DESC
        ) AS result_rank
    FROM historical_match_records h
    WHERE h.validation_status = 'accepted'
      AND h.evidence_status IN ('official_confirmed', 'user_screenshot_confirmed')
      AND h.match_status IN ('closed', 'ended', 'finished')
      AND h.provider_match_id IS NOT NULL
      AND h.kickoff_utc IS NOT NULL
      AND h.home_score IS NOT NULL
      AND h.away_score IS NOT NULL
),
ranked_runs AS (
    SELECT
        mr.id AS run_id,
        mr.model_version,
        mr.started_at,
        mr.completed_at,
        mr.result::jsonb AS result,
        m.id AS match_id,
        m.league_key,
        m.provider_match_id,
        m.home_team,
        m.away_team,
        m.kickoff_utc,
        rr.home_score,
        rr.away_score,
        rr.evidence_status,
        rr.source AS result_source,
        rr.id AS result_record_id,
        odds.payload->'odds_consensus_1x2' AS market_consensus,
        odds.captured_at AS market_captured_at,
        odds.payload->>'market_count' AS market_count,
        ROW_NUMBER() OVER (
            PARTITION BY m.league_key, m.provider_match_id, mr.model_version
            ORDER BY mr.started_at DESC, mr.id DESC
        ) AS run_rank
    FROM model_runs mr
    JOIN matches m ON m.id = mr.match_id
    JOIN ranked_results rr
      ON rr.league_key = m.league_key
     AND rr.provider_match_id = m.provider_match_id
     AND rr.result_rank = 1
    LEFT JOIN LATERAL (
        SELECT ds.captured_at, ds.payload::jsonb AS payload
        FROM data_snapshots ds
        WHERE ds.match_id = m.id
          AND ds.source = 'sportradar:prematch_odds'
          AND ds.captured_at <= mr.started_at
          AND ds.captured_at < m.kickoff_utc
        ORDER BY ds.captured_at DESC, ds.id DESC
        LIMIT 1
    ) odds ON TRUE
    WHERE mr.status = 'completed'
      AND m.is_adult_competition IS TRUE
      AND m.provider_match_id IS NOT NULL
      AND m.kickoff_utc IS NOT NULL
      AND mr.started_at < m.kickoff_utc
      AND rr.kickoff_utc = m.kickoff_utc
)
SELECT
    run_id, model_version, started_at, completed_at, result,
    match_id, league_key, provider_match_id, home_team, away_team,
    kickoff_utc, home_score, away_score, evidence_status,
    result_source, result_record_id, market_consensus, market_captured_at, market_count
FROM ranked_runs
WHERE run_rank = 1
ORDER BY kickoff_utc ASC, league_key ASC, provider_match_id ASC
""")


def _outcome(home_score: int, away_score: int) -> str:
    if home_score > away_score:
        return "home_win"
    if home_score == away_score:
        return "draw"
    return "away_win"


def _normalize_probabilities(raw: Any, aliases: dict[str, str] | None = None) -> dict[str, float] | None:
    if not isinstance(raw, dict):
        return None
    aliases = aliases or {key: key for key in ("home_win", "draw", "away_win")}
    try:
        values = {target: float(raw[source]) for source, target in aliases.items()}
    except (KeyError, TypeError, ValueError):
        return None
    if any(not math.isfinite(value) or value < 0 for value in values.values()):
        return None
    total = sum(values.values())
    if total <= 0:
        return None
    return {key: value / total for key, value in values.items()}


def _probabilities(result: Any) -> dict[str, float] | None:
    if not isinstance(result, dict):
        return None
    return _normalize_probabilities(result.get("probabilities"))


def _market_probabilities(row: dict[str, Any]) -> dict[str, float] | None:
    market = row.get("market_consensus")
    if not isinstance(market, dict) or market.get("status") != "calculated":
        return None
    return _normalize_probabilities(
        market, {"home": "home_win", "draw": "draw", "away": "away_win"}
    )

def _summarize_with_probability_source(rows: list[dict[str, Any]], probability_getter: Any) -> dict[str, Any]:
    """Calculate strict multiclass metrics for one probability source."""
    valid: list[tuple[dict[str, Any], dict[str, float], str]] = []
    excluded_missing_probabilities = 0
    for row in rows:
        probs = probability_getter(row)
        if probs is None:
            excluded_missing_probabilities += 1
            continue
        actual = _outcome(int(row["home_score"]), int(row["away_score"]))
        valid.append((row, probs, actual))

    if not valid:
        return {
            "prediction_count": 0,
            "accuracy": None,
            "brier_score": None,
            "log_loss": None,
            "draw_precision": None,
            "draw_recall": None,
            "draw_f1": None,
            "draw_actual_count": 0,
            "draw_top_picks": 0,
            "excluded_missing_probabilities": excluded_missing_probabilities,
            "confusion_matrix_true_by_predicted": {},
        }

    classes = ("home_win", "draw", "away_win")
    confusion = {actual: {predicted: 0 for predicted in classes} for actual in classes}
    correct = 0
    brier_total = 0.0
    loss_total = 0.0
    draw_actual = 0
    draw_predictions = 0
    draw_hits = 0
    for _, probs, actual in valid:
        predicted = max(classes, key=lambda key: probs[key])
        confusion[actual][predicted] += 1
        correct += int(predicted == actual)
        draw_actual += int(actual == "draw")
        draw_predictions += int(predicted == "draw")
        draw_hits += int(predicted == "draw" and actual == "draw")
        brier_total += sum((probs[key] - float(key == actual)) ** 2 for key in classes)
        loss_total -= math.log(max(1e-15, probs[actual]))

    count = len(valid)
    precision = draw_hits / draw_predictions if draw_predictions else None
    recall = draw_hits / draw_actual if draw_actual else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0
        else None
    )
    return {
        "prediction_count": count,
        "accuracy": correct / count,
        "brier_score": brier_total / count,
        "log_loss": loss_total / count,
        "draw_precision": precision,
        "draw_recall": recall,
        "draw_f1": f1,
        "draw_actual_count": draw_actual,
        "draw_top_picks": draw_predictions,
        "excluded_missing_probabilities": excluded_missing_probabilities,
        "confusion_matrix_true_by_predicted": confusion,
    }


def summarize_predictions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return _summarize_with_probability_source(rows, lambda row: _probabilities(row.get("result")))


def summarize_market_predictions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return _summarize_with_probability_source(rows, _market_probabilities)


def build_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["league_key"]), str(row.get("model_version") or "unknown"))].append(row)

    groups: dict[str, Any] = {}
    for (league, version), group_rows in sorted(grouped.items()):
        key = f"{league}::{version}"
        metrics = summarize_predictions(group_rows)
        market_covered_rows = [row for row in group_rows if _market_probabilities(row) is not None]
        market_metrics = summarize_market_predictions(group_rows)
        model_on_market_subset = summarize_predictions(market_covered_rows)
        metrics["model_on_market_covered_subset"] = {
            **model_on_market_subset,
            "same_events_as_market_reference": True,
        }
        metrics["market_reference"] = {
            **market_metrics,
            "available_snapshot_count": sum(row.get("market_consensus") is not None for row in group_rows),
            "calculated_snapshot_count": len(market_covered_rows),
            "reference_only_not_model_input": True,
            "timestamp_policy": "latest complete de-vig market snapshot captured no later than the model prediction timestamp and before kickoff",
        }
        metrics["matches"] = [
            {
                "run_id": row["run_id"],
                "provider_match_id": row["provider_match_id"],
                "home_team": row["home_team"],
                "away_team": row["away_team"],
                "kickoff_utc": row["kickoff_utc"].isoformat() if hasattr(row["kickoff_utc"], "isoformat") else str(row["kickoff_utc"]),
                "prediction_started_at": row["started_at"].isoformat() if hasattr(row["started_at"], "isoformat") else str(row["started_at"]),
                "score": f'{row["home_score"]}-{row["away_score"]}',
                "actual": _outcome(int(row["home_score"]), int(row["away_score"])),
                "probabilities": row.get("result", {}).get("probabilities") if isinstance(row.get("result"), dict) else None,
                "result_evidence": row["evidence_status"],
                "result_source": row["result_source"],
                "market_consensus": row.get("market_consensus"),
                "market_captured_at": row["market_captured_at"].isoformat() if hasattr(row.get("market_captured_at"), "isoformat") else (str(row.get("market_captured_at")) if row.get("market_captured_at") else None),
                "market_count": row.get("market_count"),
            }
            for row in group_rows
        ]
        groups[key] = metrics

    return {
        "status": "completed",
        "audit_method": "latest completed pre-kickoff prediction per adult provider event and model version; accepted official/user-screenshot final result; exact league, provider event ID and kickoff match",
        "database_read_only": True,
        "production_artifacts_written": False,
        "deduplicated_event_version_count": len(rows),
        "groups": groups,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="/tmp/football-ai-pro-postmatch-audit.json")
    args = parser.parse_args()
    if not (os.getenv("FOOTBALL_AI_PRO_READONLY_DATABASE_URL") or os.getenv("DATABASE_URL")):
        raise SystemExit("Missing FOOTBALL_AI_PRO_READONLY_DATABASE_URL (read-only PostgreSQL role required).")

    with engine.connect() as connection:
        with connection.begin():
            connection.execute(text("SET TRANSACTION READ ONLY"))
            rows = [dict(row) for row in connection.execute(AUDIT_SQL).mappings().all()]

    report = build_report(rows)
    report["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "output": str(target),
        "deduplicated_event_version_count": report["deduplicated_event_version_count"],
        "groups": {
            key: {name: value for name, value in metrics.items() if name != "matches"}
            for key, metrics in report["groups"].items()
        },
        "production_artifacts_written": False,
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
