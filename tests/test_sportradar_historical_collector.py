import pytest

from app.services.sportradar_historical_collector import collect_completed_match_samples


def summary(event_id, home_score=1, away_score=0):
    return {
        "generated_at": "2026-12-26T22:00:00Z",
        "sport_event": {
            "id": event_id,
            "start_time": "2026-12-20T16:30:00Z",
            "sport_event_context": {
                "competition": {"id": "sr:competition:17"}
            },
            "competitors": [
                {"id": "sr:competitor:1", "name": "Home FC", "qualifier": "home"},
                {"id": "sr:competitor:2", "name": "Away FC", "qualifier": "away"},
            ],
        },
        "sport_event_status": {
            "status": "closed",
            "home_score": home_score,
            "away_score": away_score,
        },
    }


class FakeClient:
    def __init__(self, events, summaries):
        self.events = events
        self.summaries = summaries
        self.requested = []

    async def fetch_season_schedule(self, season_id, limit):
        assert season_id == "sr:season:140756"
        assert limit == 1000
        return {"returned_match_count": len(self.events), "matches": self.events}

    async def _get_json(self, path):
        self.requested.append(path)
        event_id = path.split("/")[1]
        return self.summaries[event_id]


@pytest.mark.asyncio
async def test_collector_reads_completed_matches_and_never_persists():
    ids = ["sr:sport_event:1", "sr:sport_event:2"]
    events = [
        {"sport_event_id": ids[0], "status": "closed", "start_time": "2026-12-20T16:30:00Z"},
        {"sport_event_id": ids[1], "status": "closed", "start_time": "2026-12-21T16:30:00Z"},
        {"sport_event_id": "sr:sport_event:3", "status": "not_started"},
        {"sport_event_id": ids[0], "status": "closed"},
    ]
    client = FakeClient(events, {ids[0]: summary(ids[0]), ids[1]: summary(ids[1])})
    delays = []

    async def fake_sleep(seconds):
        delays.append(seconds)

    result = await collect_completed_match_samples(
        client, "EPL", "sr:season:140756", max_matches=2,
        request_gap_seconds=61, sleep=fake_sleep,
    )
    assert result["accepted_records"] == 2
    assert result["summaries_requested"] == 2
    assert result["persisted"] is False
    assert client.requested == [
        "sport_events/sr:sport_event:1/summary",
        "sport_events/sr:sport_event:2/summary",
    ]
    assert delays == [61]


@pytest.mark.asyncio
async def test_collector_quarantines_summary_event_id_mismatch():
    event_id = "sr:sport_event:10"
    client = FakeClient(
        [{"sport_event_id": event_id, "status": "closed"}],
        {event_id: summary("sr:sport_event:11")},
    )
    result = await collect_completed_match_samples(
        client, "EPL", "sr:season:140756", request_gap_seconds=0,
    )
    item = result["samples"][0]["normalization"]
    assert item["status"] == "quarantined"
    assert "summary_event_id_mismatch" in item["reasons"]


@pytest.mark.asyncio
async def test_collector_returns_empty_when_no_completed_events():
    client = FakeClient(
        [{"sport_event_id": "sr:sport_event:12", "status": "not_started"}],
        {},
    )
    result = await collect_completed_match_samples(
        client, "EPL", "sr:season:140756",
    )
    assert result["status"] == "no_completed_matches_in_schedule_window"
    assert result["summaries_requested"] == 0
    assert result["persisted"] is False
