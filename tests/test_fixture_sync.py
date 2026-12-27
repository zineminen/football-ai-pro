from datetime import datetime, timezone

from app.services.fixture_sync import find_verified_upcoming_fixture


def test_exact_confirmed_future_fixture_is_verified():
    result = find_verified_upcoming_fixture(
        {
            "generated_at": "2026-12-27T00:00:00Z",
            "matches": [{
                "sport_event_id": "sr:sport_event:123",
                "start_time": "2027-01-01T15:00:00Z",
                "start_time_confirmed": True,
                "status": "not_started",
                "competitors": [
                    {"id": "sr:competitor:1", "name": "Manchester United", "qualifier": "home"},
                    {"id": "sr:competitor:2", "name": "Nottingham Forest", "qualifier": "away"},
                ],
                "coverage": None,
            }],
        },
        "Manchester United", "Nottingham Forest",
        now=datetime(2026, 12, 27, tzinfo=timezone.utc),
    )
    assert result["status"] == "verified"
    assert result["fixture"]["sport_event_id"] == "sr:sport_event:123"


def test_unconfirmed_or_started_fixture_is_not_accepted():
    schedule = {"matches": [{
        "sport_event_id": "sr:sport_event:123",
        "start_time": "2027-01-01T15:00:00Z",
        "start_time_confirmed": False,
        "status": "scheduled",
        "competitors": [
            {"id": "sr:competitor:1", "name": "Manchester United", "qualifier": "home"},
            {"id": "sr:competitor:2", "name": "Nottingham Forest", "qualifier": "away"},
        ],
    }]}
    result = find_verified_upcoming_fixture(
        schedule, "Manchester United", "Nottingham Forest",
        now=datetime(2026, 12, 27, tzinfo=timezone.utc),
    )
    assert result["status"] == "blocked"
    assert result["reason"] == "fixture_not_found"


def test_wrong_home_away_order_is_not_accepted():
    schedule = {"matches": [{
        "sport_event_id": "sr:sport_event:123",
        "start_time": "2027-01-01T15:00:00Z",
        "start_time_confirmed": True,
        "status": "scheduled",
        "competitors": [
            {"id": "sr:competitor:1", "name": "Nottingham Forest", "qualifier": "home"},
            {"id": "sr:competitor:2", "name": "Manchester United", "qualifier": "away"},
        ],
    }]}
    result = find_verified_upcoming_fixture(
        schedule, "Manchester United", "Nottingham Forest",
        now=datetime(2026, 12, 27, tzinfo=timezone.utc),
    )
    assert result["status"] == "blocked"
