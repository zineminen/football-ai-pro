"""Bounded, read-only collector for completed Sportradar match summaries.

This collector is deliberately not scheduled or wired to a write endpoint.
It can be enabled only after per-league feed entitlement and real payload
coverage have been reviewed.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from app.providers.sportradar import SportradarClient
from app.providers.sportradar_normalizer import normalize_sportradar_summary

DEFAULT_REQUEST_GAP_SECONDS = 61


async def collect_completed_match_samples(
    client: SportradarClient,
    league_key: str,
    season_id: str,
    *,
    schedule_limit: int = 1000,
    max_matches: int = 1,
    request_gap_seconds: float = DEFAULT_REQUEST_GAP_SECONDS,
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
) -> dict[str, Any]:
    """Fetch a bounded set of completed summaries; never writes to storage."""
    if not 1 <= schedule_limit <= 1000:
        raise ValueError("schedule_limit must be between 1 and 1000")
    if not 1 <= max_matches <= 20:
        raise ValueError("max_matches must be between 1 and 20")
    if request_gap_seconds < 0:
        raise ValueError("request_gap_seconds cannot be negative")

    schedule = await client.fetch_season_schedule(season_id, limit=schedule_limit)
    completed = []
    seen: set[str] = set()
    for item in schedule.get("matches", []):
        if not isinstance(item, dict):
            continue
        event_id = item.get("sport_event_id")
        if (
            isinstance(event_id, str)
            and event_id.startswith("sr:sport_event:")
            and event_id not in seen
            and str(item.get("status") or "").lower() in {"closed", "ended", "finished"}
        ):
            seen.add(event_id)
            completed.append(item)

    samples = []
    for index, match in enumerate(completed[:max_matches]):
        if index:
            await sleep(request_gap_seconds)
        event_id = match["sport_event_id"]
        payload = await client._get_json(f"sport_events/{event_id}/summary")
        normalized = normalize_sportradar_summary(league_key, payload)
        normalized_id = normalized.get("record", {}).get("provider_match_id")
        if normalized_id != event_id:
            normalized["status"] = "quarantined"
            normalized.setdefault("reasons", []).append("summary_event_id_mismatch")
        samples.append({
            "schedule_event_id": event_id,
            "schedule_start_time": match.get("start_time"),
            "normalization": normalized,
        })

    accepted = sum(1 for item in samples if item["normalization"]["status"] == "accepted")
    quarantined = len(samples) - accepted
    return {
        "status": "sampled" if samples else "no_completed_matches_in_schedule_window",
        "league_key": league_key.upper(),
        "season_id": season_id,
        "schedule_events_returned": schedule.get("returned_match_count", 0),
        "completed_events_found": len(completed),
        "summaries_requested": len(samples),
        "accepted_records": accepted,
        "quarantined_records": quarantined,
        "samples": samples,
        "persisted": False,
        "validation_scope": "bounded read-only sample only; no database writes, full-season pagination or ongoing collection",
        "observed_at": datetime.now(timezone.utc).isoformat(),
    }
