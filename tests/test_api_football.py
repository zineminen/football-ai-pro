from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.providers.api_football import ApiFootballAPIError, ApiFootballClient
from app.providers.base import ProviderNotConfigured


def _client(handler, api_key="test-key"):
    return ApiFootballClient(api_key, transport=httpx.MockTransport(handler))


def test_status_reports_key_presence_without_claiming_coverage():
    client = ApiFootballClient("test-key")
    status = client.status()
    assert status.name == "api_football"
    assert status.configured is True
    assert "coverage" in status.note.lower()


def test_missing_key_fails_closed_before_network_request():
    client = ApiFootballClient(None)
    with pytest.raises(ProviderNotConfigured):
        asyncio.run(client.fetch_match_data(123))


def test_league_coverage_is_scoped_to_exact_league_and_season():
    def handler(request):
        assert request.url.path.endswith("/leagues")
        assert request.url.params["id"] == "39"
        assert request.url.params["season"] == "2025"
        return httpx.Response(200, json={
            "errors": {},
            "results": 1,
            "response": [{
                "league": {"id": 39, "name": "Premier League"},
                "seasons": [
                    {"year": 2024, "coverage": {"fixtures": {"statistics": False}}},
                    {"year": "2025", "coverage": {"fixtures": {"statistics": True, "lineups": True}, "odds": False}},
                ],
            }],
        }, request=request)

    result = asyncio.run(_client(handler).fetch_league_coverage(39, 2025))
    assert result["status"] == "available"
    assert result["league_name"] == "Premier League"
    assert result["coverage"]["fixtures"]["statistics"] is True
    assert result["coverage"]["odds"] is False
    assert result["coverage_does_not_guarantee_each_fixture"] is True


def test_fixture_fetch_returns_exact_fixture_and_embedded_data():
    fixture = {
        "fixture": {"id": 123, "date": "2026-12-28T20:00:00+00:00"},
        "teams": {"home": {"id": 1}, "away": {"id": 2}},
        "goals": {"home": None, "away": None},
        "lineups": [],
        "statistics": [],
        "events": [],
    }

    def handler(request):
        assert request.url.path.endswith("/fixtures")
        assert request.url.params["id"] == "123"
        return httpx.Response(200, json={"errors": {}, "results": 1, "response": [fixture]}, request=request)

    result = asyncio.run(_client(handler).fetch_match_data(123))
    assert result["status"] == "available"
    assert result["fixture"]["fixture"]["id"] == 123


def test_optional_feed_preserves_no_data_instead_of_inventing_zero():
    def handler(request):
        assert request.url.path.endswith("/fixtures/statistics")
        return httpx.Response(200, json={"errors": {}, "results": 0, "response": []}, request=request)

    result = asyncio.run(_client(handler).fetch_fixture_statistics(123))
    assert result["status"] == "no_data"
    assert result["response"] == []


def test_rate_limit_is_classified_without_leaking_provider_response():
    def handler(request):
        return httpx.Response(429, json={
            "errors": {"rateLimit": "Too many requests"},
            "response": [],
        }, headers={"Retry-After": "5"}, request=request)

    with pytest.raises(ApiFootballAPIError) as error:
        asyncio.run(_client(handler).fetch_fixture_lineups(123))
    assert error.value.category == "rate_limit"
    assert error.value.status_code == 429
    assert "test-key" not in str(error.value)


def test_authentication_error_is_classified():
    def handler(request):
        return httpx.Response(403, json={"message": "Forbidden"}, request=request)

    with pytest.raises(ApiFootballAPIError) as error:
        asyncio.run(_client(handler).fetch_match_data(123))
    assert error.value.category == "authentication_or_entitlement"
    assert error.value.status_code == 403


def test_invalid_provider_error_payload_is_not_treated_as_empty_data():
    def handler(request):
        return httpx.Response(200, json={
            "errors": {"season": "Invalid season"},
            "results": 0,
            "response": [],
        }, request=request)

    with pytest.raises(ApiFootballAPIError) as error:
        asyncio.run(_client(handler).fetch_fixtures(39, 2025))
    assert error.value.category == "provider_error"
    assert error.value.diagnostics == {
        "provider_error_shape": "object",
        "provider_error_fields": ["season"],
        "provider_error_count": 1,
    }
    assert "Invalid season" not in str(error.value)


def test_missing_requested_season_does_not_fall_back_to_another_seasons_coverage():
    def handler(request):
        return httpx.Response(200, json={
            "errors": {},
            "results": 1,
            "response": [{
                "league": {"id": 39, "name": "Premier League"},
                "seasons": [
                    {"year": 2024, "coverage": {"fixtures": {"statistics": True}}},
                    {"year": 2025, "coverage": {"fixtures": {"statistics": False}}},
                ],
            }],
        }, request=request)

    result = asyncio.run(_client(handler).fetch_league_coverage(39, 2026))
    assert result["status"] == "season_not_found"
    assert result["coverage"] == {}


# These integration tests describe providers deliberately removed from production ingestion.
pytestmark = pytest.mark.skip(reason="Provider explicitly excluded; independent public-site crawler is the only collection path.")
