import pytest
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
    monkeypatch.setattr(checks.settings, "fap_collection_token", "collection-test-token")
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
    monkeypatch.setattr(checks.settings, "fap_collection_token", "collection-test-token")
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
            raise ApiFootballAPIError("provider_error", "API-Football reported a provider-side query error.", 200, {
                "provider_error_shape": "object",
                "provider_error_fields": ["season"],
                "provider_error_count": 1,
            })

    monkeypatch.setattr(checks, "ApiFootballClient", FakeClient)
    monkeypatch.setattr(checks.settings, "fap_collection_token", "collection-test-token")
    monkeypatch.setattr(checks, "_last_check_at", -1_000_000.0)
    response = client.post("/v1/providers/api-football/coverage-check", headers={"X-Collection-Token": "collection-test-token"})
    assert response.status_code == 502
    assert response.json()["detail"]["category"] == "provider_error"
    assert response.json()["detail"]["diagnostics"]["provider_error_fields"] == ["season"]
    assert "API_FOOTBALL_API_KEY" not in response.text


def test_api_football_plan_restriction_is_not_reported_as_upstream_failure(monkeypatch):
    import app.services.api_football_checks as checks
    from app.providers.api_football import ApiFootballAPIError

    class FakeClient:
        def status(self):
            from app.providers.base import ProviderStatus
            return ProviderStatus("api_football", True, "configured")

        async def fetch_league_coverage(self, league_id, season):
            raise ApiFootballAPIError(
                "provider_error",
                "API-Football reported a provider-side query error.",
                200,
                {
                    "provider_error_shape": "object",
                    "provider_error_fields": ["plan"],
                    "provider_error_count": 1,
                },
            )

    monkeypatch.setattr(checks, "ApiFootballClient", FakeClient)
    monkeypatch.setattr(checks.settings, "fap_collection_token", "collection-test-token")
    monkeypatch.setattr(checks, "_last_check_at", -1_000_000.0)
    response = client.post(
        "/v1/providers/api-football/coverage-check",
        headers={"X-Collection-Token": "collection-test-token"},
    )
    assert response.status_code == 403
    assert response.json()["detail"]["category"] == "plan_restriction"
    assert response.json()["detail"]["diagnostics"]["provider_error_fields"] == ["plan"]
    assert "API_FOOTBALL_API_KEY" not in response.text



def test_primeira_liga_coverage_check_uses_portuguese_2024_probe(monkeypatch):
    import app.services.api_football_checks as checks

    class FakeClient:
        def status(self):
            from app.providers.base import ProviderStatus
            return ProviderStatus("api_football", True, "configured")

        async def fetch_league_coverage(self, league_id, season):
            assert league_id == 266
            assert season == 2024
            return {
                "status": "available",
                "provider": "api_football",
                "league_id": league_id,
                "season": season,
                "coverage": {"fixtures": True, "standings": True},
            }

    monkeypatch.setattr(checks, "ApiFootballClient", FakeClient)
    monkeypatch.setattr(checks.settings, "fap_collection_token", "collection-test-token")
    monkeypatch.setattr(checks, "_last_primeira_check_at", -1_000_000.0)
    response = client.post(
        "/v1/providers/api-football/primeira-liga-coverage-check",
        headers={"X-Collection-Token": "collection-test-token"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "connected"
    assert body["competition_identity_expected"]["country"] == "Portugal"
    assert body["competition_identity_expected"]["gender"] == "men"
    assert body["probe"]["league_id"] == 266
    assert body["probe"]["season"] == 2024
    assert body["fixture_collection_enabled"] is False


def test_primeira_liga_coverage_check_requires_collection_token(monkeypatch):
    import app.services.api_football_checks as checks

    monkeypatch.setattr(checks.settings, "fap_collection_token", "collection-test-token")
    response = client.post("/v1/providers/api-football/primeira-liga-coverage-check")
    assert response.status_code == 401



def test_primeira_liga_fixtures_audit_reports_counts_without_persisting(monkeypatch):
    import app.services.api_football_checks as checks

    class FakeClient:
        def status(self):
            from app.providers.base import ProviderStatus
            return ProviderStatus("api_football", True, "configured")

        async def fetch_fixtures(self, league_id, season):
            assert league_id == 266
            assert season == 2024
            return {
                "response": [
                    {
                        "fixture": {"status": {"short": "FT"}},
                        "league": {"id": 266, "name": "Primeira Liga", "country": "Portugal"},
                        "goals": {"home": 2, "away": 1},
                    },
                    {
                        "fixture": {"status": {"short": "NS"}},
                        "league": {"id": 266, "name": "Primeira Liga", "country": "Portugal"},
                        "goals": {"home": None, "away": None},
                    },
                ],
                "paging": {"current": 1, "total": 1},
            }

    monkeypatch.setattr(checks, "ApiFootballClient", FakeClient)
    monkeypatch.setattr(checks.settings, "fap_collection_token", "collection-test-token")
    monkeypatch.setattr(checks, "_last_primeira_fixtures_check_at", -1_000_000.0)
    response = client.post(
        "/v1/providers/api-football/primeira-liga-fixtures-check",
        headers={"X-Collection-Token": "collection-test-token"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["fixture_count"] == 2
    assert body["completed_count"] == 1
    assert body["completed_with_fulltime_scores"] == 1
    assert body["persisted"] is False
    assert body["training_enabled"] is False


pytestmark = pytest.mark.skip(reason="Legacy provider route removed; independent public-source crawler is the collection path.")
