from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["version"] == "3.10.0"

def test_prediction_input_page():
    response = client.get("/")
    assert response.status_code == 200
    assert "Football AI Pro 3.10" in response.text
    assert "比赛输入" in response.text
    assert "/v1/system/status" in response.text

def test_leagues_has_seven_adult_competitions():
    response = client.get("/v1/leagues")
    assert response.status_code == 200
    assert len(response.json()) == 7

def test_prediction_is_not_fabricated():
    match = client.post("/v1/matches", json={"league_key": "EPL", "home_team": "Test Home", "away_team": "Test Away", "is_adult_competition": True})
    assert match.status_code == 200
    response = client.post("/v1/predictions", json={"match_id": match.json()["id"]})
    assert response.status_code == 503
    assert "blocked" in str(response.json()).lower()


def test_sportradar_connection_check_requires_server_side_key(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.settings, "sportradar_api_key", None)
    monkeypatch.setattr(main.settings, "sportradar_test_token", "test-token")
    response = client.post("/v1/providers/sportradar/test-connection", headers={"X-Provider-Test-Token": "test-token"})
    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "not_configured"


def test_sportradar_connection_check_returns_catalog_result(monkeypatch):
    import asyncio
    import app.main as main

    async def fake_test_connection(self):
        return {
            "success": True,
            "provider": "sportradar",
            "access_level": "trial",
            "http_status": 200,
            "competitions_count": 7,
            "observed_at": "2026-12-27T00:00:00+00:00",
            "validation_scope": "Soccer v4 competitions catalog connectivity only",
        }

    monkeypatch.setattr(main.settings, "sportradar_api_key", "unit-test-only")
    monkeypatch.setattr(main.settings, "sportradar_test_token", "test-token")
    monkeypatch.setattr(main.SportradarClient, "test_connection", fake_test_connection)
    monkeypatch.setattr(main, "_last_sportradar_test_at", 0.0)
    response = client.post("/v1/providers/sportradar/test-connection", headers={"X-Provider-Test-Token": "test-token"})
    assert response.status_code == 200
    assert response.json()["status"] == "connected"
    assert response.json()["competitions_count"] == 7
    assert "unit-test-only" not in response.text


def test_sportradar_connection_check_rejects_missing_or_invalid_token(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.settings, "sportradar_test_token", "expected-secret-token")
    missing = client.post("/v1/providers/sportradar/test-connection")
    invalid = client.post("/v1/providers/sportradar/test-connection", headers={"X-Provider-Test-Token": "wrong-token"})
    assert missing.status_code == 401
    assert invalid.status_code == 401
    assert missing.json()["detail"]["status"] == "unauthorized"


def test_sportradar_connection_check_fails_closed_without_test_token_config(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.settings, "sportradar_test_token", None)
    response = client.post("/v1/providers/sportradar/test-connection", headers={"X-Provider-Test-Token": "anything"})
    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "test_auth_not_configured"
