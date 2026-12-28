from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_api_football_coverage_check_requires_key(monkeypatch):
    import app.services.api_football_checks as checks

    class FakeClient:
        def status(self):
            from app.providers.base import ProviderStatus
            return ProviderStatus("api_football", False, "not configured")

    monkeypatch.setattr(checks, "ApiFootballClient", FakeClient)
    monkeypatch.setattr(checks.settings, "sportradar_test_token", "collection-test-token")
    response = client.post("/v1/providers/api-football/coverage-check", headers={"X-Collection-Token": "collection-test-token"})
    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "not_configured"


def test_api_football_coverage_check_uses_one_exact_probe(monkeypatch):
    import app.services.api_football_checks as checks

    class FakeClient:
        def status(self):
            from app.providers.base import ProviderStatus
            return ProviderStatus("api_football", True, "configured")

        async def fetch_league_coverage(self, league_id, season):
            assert league_id == 39
            assert season == 2026
            return {
                "status": "available",
                "provider": "api_football",
                "league_id": league_id,
                "season": season,
                "coverage": {"fixtures": {"lineups": True}},
            }

    monkeypatch.setattr(checks, "ApiFootballClient", FakeClient)
    monkeypatch.setattr(checks.settings, "sportradar_test_token", "collection-test-token")
    monkeypatch.setattr(checks, "_last_check_at", -1_000_000.0)
    response = client.post("/v1/providers/api-football/coverage-check", headers={"X-Collection-Token": "collection-test-token"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "connected"
    assert body["probe"]["league_id"] == 39
    assert body["all_seven_leagues_verified"] is False
    assert body["fixture_collection_enabled"] is False


def test_api_football_coverage_check_sanitizes_auth_failure(monkeypatch):
    import app.services.api_football_checks as checks
    from app.providers.api_football import ApiFootballAPIError

    class FakeClient:
        def status(self):
            from app.providers.base import ProviderStatus
            return ProviderStatus("api_football", True, "configured")

        async def fetch_league_coverage(self, league_id, season):
            raise ApiFootballAPIError("authentication_or_entitlement", "API-Football rejected the key.", 403)

    monkeypatch.setattr(checks, "ApiFootballClient", FakeClient)
    monkeypatch.setattr(checks.settings, "sportradar_test_token", "collection-test-token")
    monkeypatch.setattr(checks, "_last_check_at", -1_000_000.0)
    response = client.post("/v1/providers/api-football/coverage-check", headers={"X-Collection-Token": "collection-test-token"})
    assert response.status_code == 502
    assert response.json()["detail"]["category"] == "authentication_or_entitlement"
    assert "API_FOOTBALL_API_KEY" not in response.text
