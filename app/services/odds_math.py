"""No-vig market math and kickoff-relative odds snapshot classification."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

SNAPSHOT_TARGETS = {"T-24H": 1440, "T-6H": 360, "T-1H": 60, "T-30M": 30}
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
    return "latest_pre_match"


def validate_market_snapshot(market_type: str, line: str | None,
                             odds: dict[str, Any], is_pre_kickoff: bool) -> dict[str, Any]:
    if not is_pre_kickoff:
        raise ValueError("in-play and post-kickoff prices cannot enter pre-match odds snapshots")
    supported = {
        "european_1x2", "asian_handicap", "european_handicap",
        "over_under", "both_teams_to_score", "draw_no_bet", "double_chance",
    }
    if market_type not in supported:
        raise ValueError("unsupported pre-match market type")
    if market_type == "european_1x2" and set(odds) != {"home", "draw", "away"}:
        raise ValueError("European 1X2 requires home, draw and away prices")
    if market_type in {"asian_handicap", "european_handicap", "over_under"} and not line:
        raise ValueError("handicap and totals markets require their source line")
    if market_type == "over_under" and set(odds) != {"over", "under"}:
        raise ValueError("over/under requires over and under prices")
    if market_type == "both_teams_to_score" and set(odds) != {"yes", "no"}:
        raise ValueError("both-teams-to-score requires yes and no prices")
    if market_type == "draw_no_bet" and set(odds) != {"home", "away"}:
        raise ValueError("draw-no-bet requires home and away prices")
    if market_type == "asian_handicap" and set(odds) != {"home", "away"}:
        raise ValueError("Asian handicap requires home and away prices")
    if len(odds) < 2:
        raise ValueError("at least two market selections are required")
    return decimal_odds_to_no_vig(odds)
