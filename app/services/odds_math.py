"""No-vig market math and kickoff-relative odds snapshot classification."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

SNAPSHOT_TARGETS = {"T-120": 120, "T-60": 60, "T-30": 30}
SNAPSHOT_TOLERANCE_MINUTES = 7


def decimal_odds_to_no_vig(odds: dict[str, Any]) -> dict[str, Any]:
    """Normalize reciprocal decimal prices; returns probabilities and overround."""
    if not isinstance(odds, dict) or len(odds) < 2:
        raise ValueError("at least two market selections are required")
    decimal: dict[str, float] = {}
    for selection, raw in odds.items():
        value = float(raw)
        if not selection or value <= 1.0:
            raise ValueError("decimal odds must be greater than 1.0")
        decimal[str(selection)] = value
    implied = {key: 1.0 / value for key, value in decimal.items()}
    book_sum = sum(implied.values())
    if book_sum <= 0:
        raise ValueError("invalid implied probability sum")
    probabilities = {key: value / book_sum for key, value in implied.items()}
    return {
        "decimal_odds": decimal,
        "implied_probabilities": implied,
        "no_vig_probabilities": probabilities,
        "overround": book_sum - 1.0,
        "selection_count": len(decimal),
        "method": "proportional_overround_removal",
    }


def classify_snapshot_stage(kickoff_utc: datetime, captured_at: datetime,
                            *, source_marks_opening: bool = False) -> str | None:
    """Opening requires explicit source evidence; timed snapshots use fixed windows."""
    kickoff = kickoff_utc if kickoff_utc.tzinfo else kickoff_utc.replace(tzinfo=timezone.utc)
    captured = captured_at if captured_at.tzinfo else captured_at.replace(tzinfo=timezone.utc)
    if captured >= kickoff:
        return None
    if source_marks_opening:
        return "opening"
    minutes_to_kickoff = (kickoff.astimezone(timezone.utc) -
                          captured.astimezone(timezone.utc)).total_seconds() / 60
    for stage, target in SNAPSHOT_TARGETS.items():
        if abs(minutes_to_kickoff - target) <= SNAPSHOT_TOLERANCE_MINUTES:
            return stage
    return None


def validate_market_snapshot(market_type: str, line: str | None,
                             odds: dict[str, Any], is_pre_kickoff: bool) -> dict[str, Any]:
    if not is_pre_kickoff:
        raise ValueError("in-play and post-kickoff prices cannot enter pre-match odds snapshots")
    if market_type not in {"european_1x2", "asian_handicap"}:
        raise ValueError("only European 1X2 and Asian handicap markets are accepted here")
    if market_type == "european_1x2" and set(odds) != {"home", "draw", "away"}:
        raise ValueError("European 1X2 requires home, draw and away prices")
    if market_type == "asian_handicap" and (not line or set(odds) != {"home", "away"}):
        raise ValueError("Asian handicap requires a line and both home/away prices")
    return decimal_odds_to_no_vig(odds)
