from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_batch_check_requires_server_side_key(monkeypatch):
    import app.providers.sportradar_batch as batch

    monkeypatch.setattr(batch.settings, "sportradar_api_key", None)
    response = client.get("/v1/providers/sportradar/batch-check/run-one/LALIGA/teams")
    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "not_configured"


def test_batch_check_runs_one_allowed_read_only_check(monkeypatch):
    import app.providers.sportradar_batch as batch

    async def fake_teams_check(league_key):
        return {
            "status": "accessible",
            "league_key": league_key,
            "competitor_count": 20,
            "validation_scope": "test only",
        }

    monkeypatch.setattr(batch.settings, "sportradar_api_key", "unit-test-only")
    monkeypatch.setitem(batch.BATCH_CHECKS, "teams", fake_teams_check)

    response = client.get("/v1/providers/sportradar/batch-check/run-one/LALIGA/teams")
    assert response.status_code == 200
    body = response.json()
    assert body["league_key"] == "LALIGA"
    assert body["check"] == "teams"
    assert body["status"] == "accessible"
    assert body["data"]["competitor_count"] == 20


def test_batch_check_rejects_unknown_league_and_check(monkeypatch):
    import app.providers.sportradar_batch as batch

    monkeypatch.setattr(batch.settings, "sportradar_api_key", "unit-test-only")
    bad_league = client.get("/v1/providers/sportradar/batch-check/run-one/U19/teams")
    bad_check = client.get("/v1/providers/sportradar/batch-check/run-one/LALIGA/odds")
    assert bad_league.status_code == 400
    assert bad_check.status_code == 400


def test_batch_validation_page_is_resumable():
    response = client.get("/v1/providers/sportradar/batch-check/page")
    assert response.status_code == 200
    assert "六联赛可恢复自动验证" in response.text
    assert "localStorage" in response.text
    assert "61000" in response.text
    assert "Render重启" in response.text
