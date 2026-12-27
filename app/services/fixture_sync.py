"""Strict matching of a user-entered fixture to an official provider schedule row."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any


def _norm(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").casefold())


def find_verified_upcoming_fixture(
    schedule: dict[str, Any],
    home_name: str,
    away_name: str,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Find exactly one future scheduled fixture with confirmed teams and kickoff."""
    observed = now or datetime.now(timezone.utc)
    matches = schedule.get("matches") if isinstance(schedule.get("matches"), list) else []
    home_key, away_key = _norm(home_name), _norm(away_name)
    if not home_key or not away_key or home_key == away_key:
        return {"status": "blocked", "reason": "invalid_requested_team_identity"}

    candidates = []
    for row in matches:
        if not isinstance(row, dict):
            continue
        event_id = row.get("sport_event_id")
        if not isinstance(event_id, str) or not event_id.startswith("sr:sport_event:"):
            continue
        if str(row.get("status") or "").lower() not in {"not_started", "scheduled"}:
            continue
        if row.get("start_time_confirmed") is not True:
            continue
        competitors = row.get("competitors") if isinstance(row.get("competitors"), list) else []
        home = next((item for item in competitors if isinstance(item, dict) and item.get("qualifier") == "home"), None)
        away = next((item for item in competitors if isinstance(item, dict) and item.get("qualifier") == "away"), None)
        if not home or not away:
            continue
        if _norm(home.get("name")) != home_key or _norm(away.get("name")) != away_key:
            continue
        try:
            kickoff = datetime.fromisoformat(str(row.get("start_time")).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            continue
        if kickoff.tzinfo is None or kickoff.utcoffset() is None or kickoff <= observed:
            continue
        if not home.get("id") or not away.get("id"):
            continue
        candidates.append({
            "sport_event_id": event_id,
            "kickoff_utc": kickoff.astimezone(timezone.utc).isoformat(),
            "home_team_id": home["id"],
            "home_team": home["name"],
            "away_team_id": away["id"],
            "away_team": away["name"],
            "match_status": row["status"],
            "start_time_confirmed": True,
            "coverage": row.get("coverage"),
            "provider_generated_at": schedule.get("generated_at"),
        })

    if len(candidates) != 1:
        return {
            "status": "blocked",
            "reason": "fixture_not_found" if not candidates else "fixture_match_ambiguous",
            "candidate_count": len(candidates),
        }
    return {"status": "verified", "fixture": candidates[0]}
