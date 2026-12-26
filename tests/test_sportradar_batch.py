from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_batch_validation_requires_server_side_key(monkeypatch):
    import app.providers.sportradar_batch as batch

    monkeypatch.setattr(batch.settings, "sportradar_api_key", None)
    response = client.get("/v1/providers/sportradar/batch-check/start")
    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "not_configured"


def test_batch_validation_starts_background_job_and_exposes_status(monkeypatch):
    import app.providers.sportradar_batch as batch

    async def fake_run():
        batch._job.update({
            "status": "completed",
            "completed_requests": 12,
            "current": None,
            "results": [{"league_key": "LALIGA", "check": "teams", "status": "accessible"}],
            "message": "test completed",
        })

    monkeypatch.setattr(batch.settings, "sportradar_api_key", "unit-test-only")
    monkeypatch.setattr(batch, "run_batch_validation", fake_run)
    batch._job.update({"status": "idle", "job_id": None, "results": []})

    response = client.get("/v1/providers/sportradar/batch-check/start")
    assert response.status_code == 200
    assert response.json()["status"] == "started"
    assert response.json()["total_requests"] == 12
    assert len(response.json()["leagues"]) == 6

    status = client.get("/v1/providers/sportradar/batch-check/status")
    assert status.status_code == 200
    assert status.json()["status"] == "completed"
    assert status.json()["completed_requests"] == 12


def test_batch_validation_page_is_available():
    response = client.get("/v1/providers/sportradar/batch-check/page")
    assert response.status_code == 200
    assert "六联赛自动批量验证" in response.text
    assert "每分钟最多一次" in response.text
