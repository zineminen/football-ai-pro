"""Regression tests for server-side automatic Sportradar validation."""

from fastapi.testclient import TestClient

from app.main import app
from app.config import settings

client = TestClient(app)


def test_automatic_validation_status_is_read_only():
    response = client.get("/v1/providers/sportradar/auto-check/status")
    assert response.status_code == 200
    body = response.json()
    assert body["enabled"] is True
    assert body["total"] == 28  # seven catalogs + seven schedules + up to 14 history summaries
    assert isinstance(body["results"], list)


def test_automatic_validation_page_does_not_require_browser_runner():
    response = client.get("/v1/providers/sportradar/batch-check/page")
    assert response.status_code == 200
    assert "服务端自动验证状态" in response.text
    assert "服务器自动检查" in response.text
    assert "localStorage" not in response.text
    assert "开始 / 继续自动验证" not in response.text


def test_automatic_validation_runner_targets_seven_adult_leagues():
    import app.providers.sportradar_batch as automatic

    assert automatic.AUTO_LEAGUES == [
        "EPL",
        "LALIGA",
        "SERIE_A",
        "BUNDESLIGA",
        "LIGUE_1",
        "J_LEAGUE",
        "A_LEAGUE_MEN",
    ]
    assert automatic.CHECKS_PER_LEAGUE == 1
    assert 1.0 <= automatic.REQUEST_GAP_SECONDS < 2.0  # Sportradar trial default is 1 QPS
    assert automatic.MAX_HISTORY_PER_LEAGUE == 1000
    assert automatic.MAX_SUMMARY_FALLBACK_PER_LEAGUE == 2
    assert automatic.CYCLE_GAP_SECONDS >= 24 * 60 * 60



def test_one_shot_collection_endpoint_rejects_invalid_token(monkeypatch):
    monkeypatch.setattr(settings, "sportradar_test_token", "expected-secret")
    monkeypatch.setattr(settings, "sportradar_api_key", "configured-provider-key")
    response = client.post(
        "/v1/providers/sportradar/auto-check/run",
        headers={"X-Collection-Token": "incorrect-secret"},
    )
    assert response.status_code == 401
    assert response.json()["detail"]["status"] == "unauthorized"



def test_one_shot_collection_endpoint_runs_leagues_and_reports_failures(monkeypatch):
    import app.providers.sportradar_batch as automatic

    monkeypatch.setattr(settings, "sportradar_test_token", "expected-secret")
    monkeypatch.setattr(settings, "sportradar_api_key", "configured-provider-key")
    monkeypatch.setattr(automatic, "AUTO_LEAGUES", ["EPL", "LALIGA"])
    processed = []

    async def fake_run_league(league):
        processed.append(league)
        automatic._state["results"].append({
            "league_key": league,
            "check": "schedule_sample",
            "status": "accessible",
        })
        return True

    monkeypatch.setattr(automatic, "_run_league", fake_run_league)
    response = client.post(
        "/v1/providers/sportradar/auto-check/run",
        headers={"X-Collection-Token": "expected-secret"},
    )
    body = response.json()
    assert response.status_code == 200
    assert processed == ["EPL", "LALIGA"]
    assert body["status"] == "completed"
    assert body["leagues_processed"] == 2
    assert body["failed_checks"] == []
