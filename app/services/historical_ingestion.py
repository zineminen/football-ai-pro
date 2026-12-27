"""Orchestrate bounded historical collection and auditable persistence.

This module is intentionally an explicit callable, not an automatic scheduler.
It must not be enabled on ephemeral storage as a durable collection pipeline.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.providers.sportradar import SportradarClient
from app.services.historical_repository import persist_historical_import
from app.services.sportradar_historical_collector import collect_completed_match_samples
from app.services.league_model import train_league_model


async def collect_and_persist_completed_match_samples(
    db: Session,
    client: SportradarClient,
    league_key: str,
    season_id: str,
    *,
    schedule_limit: int = 1000,
    max_matches: int = 1,
    request_gap_seconds: float = 61,
) -> dict[str, Any]:
    """Collect a bounded sample, then persist every accepted/quarantined result.

    The caller controls when this runs. The function performs no scheduling,
    does not bypass the provider's rate limit, and reports persistence counts.
    """
    collection = await collect_completed_match_samples(
        client,
        league_key,
        season_id,
        schedule_limit=schedule_limit,
        max_matches=max_matches,
        request_gap_seconds=request_gap_seconds,
    )
    validation_results = [
        sample["normalization"]
        for sample in collection.get("samples", [])
        if isinstance(sample, dict) and isinstance(sample.get("normalization"), dict)
    ]
    persistence = persist_historical_import(db, validation_results)
    model_training = train_league_model(db, league_key)
    return {
        **collection,
        "persisted": True,
        "persistence": persistence,
        "model_training": model_training,
        "accepted_persisted": sum(1 for row in validation_results if row.get("status") == "accepted"),
        "quarantined_persisted": sum(1 for row in validation_results if row.get("status") != "accepted"),
        "validation_scope": (
            "explicit bounded collection and database audit write; not a scheduled job, "
            "not full-season pagination, and database durability depends on configured storage"
        ),
    }
