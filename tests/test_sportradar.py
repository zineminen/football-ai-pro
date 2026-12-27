import asyncio

import httpx
import pytest

from app.providers.base import ProviderNotConfigured
from app.providers.sportradar import SportradarAPIError, SportradarClient


def client_with_response(response):
    def handler(request):
        assert request.url.path == "/soccer/trial/v4/en/competitions.json"
        assert request.headers.get("x-api-key") == "test-secret"
        return response
    return SportradarClient(
        api_key="test-secret",
        access_level="trial",
        transport=httpx.MockTransport(handler),
    )


def test_connection_success():
    client = client_with_response(httpx.Response(
        200, json={"competitions": [{"id": "sr:competition:17"}]},
        headers={"content-type": "application/json"},
    ))
    result = asyncio.run(client.test_connection())
    assert result["success"] is True
    assert result["competitions_count"] == 1
    assert result["validation_scope"].endswith("connectivity only")


def test_missing_key_fails_before_network():
    client = SportradarClient(api_key="")
    with pytest.raises(ProviderNotConfigured):
        asyncio.run(client.test_connection())


@pytest.mark.parametrize("status,category", [
    (401, "authentication_or_entitlement"),
    (403, "authentication_or_entitlement"),
    (404, "endpoint"),
    (429, "rate_limit"),
    (503, "upstream"),
])
def test_http_errors_are_classified_and_sanitized(status, category):
    client = client_with_response(httpx.Response(
        status, text="upstream body must not be copied into errors",
        headers={"content-type": "text/html"},
    ))
    with pytest.raises(SportradarAPIError) as exc:
        asyncio.run(client.test_connection())
    assert exc.value.category == category
    assert "test-secret" not in str(exc.value)
    assert "upstream body" not in str(exc.value)


def test_invalid_json_is_rejected():
    client = client_with_response(httpx.Response(
        200, text="not-json", headers={"content-type": "application/json"},
    ))
    with pytest.raises(SportradarAPIError) as exc:
        asyncio.run(client.test_connection())
    assert exc.value.category == "invalid_json"


def test_unexpected_schema_is_rejected():
    client = client_with_response(httpx.Response(
        200, json={"unexpected": []}, headers={"content-type": "application/json"},
    ))
    with pytest.raises(SportradarAPIError) as exc:
        asyncio.run(client.test_connection())
    assert exc.value.category == "schema"


def test_production_access_level_builds_production_path():
    def handler(request):
        assert request.url.path == "/soccer/production/v4/en/competitions.json"
        return httpx.Response(200, json={"competitions": []},
                              headers={"content-type": "application/json"})
    client = SportradarClient(api_key="test-secret", access_level="production",
                              transport=httpx.MockTransport(handler))
    assert client.access_level == "production"



def test_season_schedule_uses_requested_pagination_offset():
    def handler(request):
        assert request.url.path == "/soccer/trial/v4/en/seasons/sr:season:140756/schedules.json"
        assert request.url.params.get("limit") == "100"
        assert request.url.params.get("start") == "25"
        return httpx.Response(
            200,
            json={"generated_at": "2026-12-27T00:00:00Z", "schedules": []},
            headers={"content-type": "application/json"},
        )

    client = SportradarClient(
        api_key="test-secret",
        access_level="trial",
        transport=httpx.MockTransport(handler),
    )
    result = asyncio.run(client.fetch_season_schedule("sr:season:140756", limit=100, start=25))
    assert result["start"] == 25
    assert result["limit"] == 100
    assert result["returned_match_count"] == 0


def test_season_schedule_preserves_official_final_scores():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "generated_at": "2026-12-27T00:00:00Z",
                "schedules": [{
                    "sport_event": {
                        "id": "sr:sport_event:123",
                        "start_time": "2026-01-01T12:00:00Z",
                        "competitors": [
                            {"id": "sr:competitor:1", "name": "Home", "qualifier": "home"},
                            {"id": "sr:competitor:2", "name": "Away", "qualifier": "away"},
                        ],
                    },
                    "sport_event_status": {
                        "status": "closed", "home_score": 2, "away_score": 1,
                    },
                }],
            },
            headers={"content-type": "application/json"},
        )

    client = SportradarClient(
        api_key="test-secret",
        access_level="trial",
        transport=httpx.MockTransport(handler),
    )
    result = asyncio.run(client.fetch_season_schedule("sr:season:140756", limit=100, start=0))
    match = result["matches"][0]
    assert match["status"] == "closed"
    assert match["home_score"] == 2
    assert match["away_score"] == 1


def test_fetch_match_data_reads_summary_and_lineups_without_claiming_full_readiness():
    requested = []

    def handler(request):
        requested.append(request.url.path)
        if request.url.path.endswith("/summary.json"):
            return httpx.Response(
                200, json={"generated_at": "2026-12-27T00:00:00Z", "sport_event": {"id": "sr:sport_event:123"}},
                headers={"content-type": "application/json"},
            )
        if request.url.path.endswith("/lineups.json"):
            return httpx.Response(
                404, json={"message": "not published"},
                headers={"content-type": "application/json"},
            )
        raise AssertionError(f"Unexpected endpoint: {request.url.path}")

    client = SportradarClient(
        api_key="test-secret", access_level="trial",
        transport=httpx.MockTransport(handler),
    )
    result = asyncio.run(client.fetch_match_data("sr:sport_event:123"))
    assert result["status"] == "partial"
    assert result["feeds"]["summary"]["status"] == "accessible"
    assert result["feeds"]["lineups"]["status"] == "unavailable"
    assert "lineup_status" not in result["verified_sections"]
    assert "injuries" in result["not_covered"]
    assert len(requested) == 2


def test_fetch_match_data_rejects_invalid_event_id_before_network():
    client = SportradarClient(api_key="test-secret", access_level="trial",
                              transport=httpx.MockTransport(lambda request: (_ for _ in ()).throw(AssertionError())))
    with pytest.raises(ValueError):
        asyncio.run(client.fetch_match_data("not-an-event-id"))
