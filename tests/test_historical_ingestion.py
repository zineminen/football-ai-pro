import asyncio

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models_history import HistoricalMatchRecord
from app.services.historical_ingestion import collect_and_persist_completed_match_samples


class FakeSportradarClient:
    access_level = "trial"

    async def fetch_season_schedule(self, season_id, limit=1000):
        return {
            "generated_at": "2026-12-27T00:00:00Z",
            "returned_match_count": 1,
            "matches": [{
                "sport_event_id": "sr:sport_event:987",
                "start_time": "2026-12-20T16:30:00Z",
                "status": "closed",
            }],
        }

    async def _get_json(self, path):
        assert path == "sport_events/sr:sport_event:987/summary"
        return {
            "generated_at": "2026-12-20T19:00:00Z",
            "sport_event": {
                "id": "sr:sport_event:987",
                "start_time": "2026-12-20T16:30:00Z",
                "competitors": [
                    {"id": "sr:competitor:1", "name": "Home FC", "qualifier": "home"},
                    {"id": "sr:competitor:2", "name": "Away FC", "qualifier": "away"},
                ],
                "sport_event_context": {"competition": {"id": "sr:competition:17"}},
            },
            "sport_event_status": {
                "status": "closed", "home_score": 2, "away_score": 1,
            },
        }


def make_db():
    engine = create_engine("sqlite://", poolclass=StaticPool)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)()


def test_bounded_collector_persists_normalized_history_and_is_idempotent():
    db = make_db()
    client = FakeSportradarClient()

    first = asyncio.run(collect_and_persist_completed_match_samples(
        db, client, "EPL", "sr:season:140756", max_matches=1, request_gap_seconds=0,
    ))
    second = asyncio.run(collect_and_persist_completed_match_samples(
        db, client, "EPL", "sr:season:140756", max_matches=1, request_gap_seconds=0,
    ))

    row_count = db.scalar(select(func.count()).select_from(HistoricalMatchRecord))
    row = db.scalar(select(HistoricalMatchRecord))
    assert first["persisted"] is True
    assert first["persistence"]["inserted"] == 1
    assert first["persistence"]["already_present"] == 0
    assert first["accepted_persisted"] == 1
    assert second["persistence"]["inserted"] == 0
    assert second["persistence"]["already_present"] == 1
    assert row_count == 1
    assert row.validation_status == "accepted"
    assert row.home_score == 2 and row.away_score == 1
    assert row.dataset_key == "epl"
    db.close()


def test_no_completed_schedule_returns_without_writing_rows():
    class EmptyClient(FakeSportradarClient):
        async def fetch_season_schedule(self, season_id, limit=1000):
            return {"generated_at": "2026-12-27T00:00:00Z", "returned_match_count": 0, "matches": []}

    db = make_db()
    result = asyncio.run(collect_and_persist_completed_match_samples(
        db, EmptyClient(), "EPL", "sr:season:140756", max_matches=1, request_gap_seconds=0,
    ))
    row_count = db.scalar(select(func.count()).select_from(HistoricalMatchRecord))
    assert result["summaries_requested"] == 0
    assert result["persistence"]["inserted"] == 0
    assert result["persistence"]["already_present"] == 0
    assert row_count == 0
    db.close()
