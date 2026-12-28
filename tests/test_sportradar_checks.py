import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.providers.sportradar import SportradarClient

client = TestClient(app)


def reset_check(monkeypatch):
    import app.providers.sportradar_checks as checks
    monkeypatch.setattr(checks.settings, "sportradar_api_key", "unit-test-only")
    monkeypatch.setattr(checks, "_last_feed_check_at", -1_000_000.0)


def test_teams_check_returns_adult_team_directory(monkeypatch):
    reset_check(monkeypatch)
    calls = []

    async def fake_get_json(self, path, params=None):
        calls.append(path)
        # Official Soccer v4 Season Competitors schema: flat objects
        # inside the "season_competitors" array.
        return {"generated_at": "2026-12-27T00:00:00+00:00", "season_competitors": [
            {"id": "sr:competitor:1", "name": "Team A", "gender": "male"},
            {"id": "sr:competitor:2", "name": "Team B", "gender": "male"},
        ]}

    monkeypatch.setattr(SportradarClient, "_get_json", fake_get_json)
    response = client.get("/v1/providers/sportradar/teams-check/EPL")
    assert response.status_code == 200
    body = response.json()
    assert body["competitor_count"] == 2
    assert body["competitors"][0]["id"] == "sr:competitor:1"
    assert calls == ["seasons/sr:season:140756/competitors"]
    assert "unit-test-only" not in response.text


def test_season_info_check_returns_coverage(monkeypatch):
    reset_check(monkeypatch)

    async def fake_get_json(self, path, params=None):
        assert path == "seasons/sr:season:144174/info"
        return {"season": {"name": "A-League 26/27"}, "coverage": {
            "competition": {"team_squads": True},
            "sport_event": {"lineups": False, "player_statistics": True},
        }}

    monkeypatch.setattr(SportradarClient, "_get_json", fake_get_json)
    response = client.get("/v1/providers/sportradar/season-info-check/A_LEAGUE_MEN")
    assert response.status_code == 200
    body = response.json()
    assert body["coverage_present"] is True
    assert body["coverage"]["sport_event"]["lineups"] is False


def test_team_profile_check_summarizes_roster(monkeypatch):
    reset_check(monkeypatch)

    async def fake_get_json(self, path, params=None):
        assert path == "competitors/sr:competitor:42210/profile"
        return {
            "competitor": {"id": "sr:competitor:42210", "name": "Melbourne City FC", "gender": "male"},
            "manager": {"id": "sr:player:1", "name": "Coach"},
            "venue": {"id": "sr:venue:1", "name": "Stadium"},
            "players": [{"id": "sr:player:2", "name": "Player", "type": "forward"}],
        }

    monkeypatch.setattr(SportradarClient, "_get_json", fake_get_json)
    response = client.get("/v1/providers/sportradar/team-profile-check/sr:competitor:42210")
    assert response.status_code == 200
    assert response.json()["roster_count"] == 1
    assert response.json()["competitor"]["name"] == "Melbourne City FC"


def test_match_summary_check_detects_statistics(monkeypatch):
    reset_check(monkeypatch)

    async def fake_get_json(self, path, params=None):
        assert path == "sport_events/sr:sport_event:72897476/summary"
        return {
            "sport_event": {"id": "sr:sport_event:72897476", "competitors": [
                {"id": "sr:competitor:1", "name": "Home", "qualifier": "home"}
            ]},
            "sport_event_status": {"status": "not_started"},
            "statistics": {"totals": []},
        }

    monkeypatch.setattr(SportradarClient, "_get_json", fake_get_json)
    response = client.get("/v1/providers/sportradar/match-summary-check/sr:sport_event:72897476")
    assert response.status_code == 200
    assert response.json()["statistics_present"] is True


def test_match_lineups_check_handles_empty_unpublished_lineups(monkeypatch):
    reset_check(monkeypatch)

    async def fake_get_json(self, path, params=None):
        assert path == "sport_events/sr:sport_event:72897476/lineups"
        return {"lineups": []}

    monkeypatch.setattr(SportradarClient, "_get_json", fake_get_json)
    response = client.get("/v1/providers/sportradar/match-lineups-check/sr:sport_event:72897476")
    assert response.status_code == 200
    assert response.json()["lineup_team_count"] == 0
    assert "not yet published" in response.json()["validation_scope"]


def test_feed_checks_validate_ids_and_leagues(monkeypatch):
    reset_check(monkeypatch)
    assert client.get("/v1/providers/sportradar/teams-check/UNKNOWN").status_code == 400
    assert client.get("/v1/providers/sportradar/team-profile-check/not-an-id").status_code == 400
    assert client.get("/v1/providers/sportradar/match-summary-check/not-an-id").status_code == 400


pytestmark = pytest.mark.skip(reason="Legacy provider route removed; independent public-source crawler is the collection path.")
