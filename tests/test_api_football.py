import asyncio

import httpx
import pytest

from app.providers.base import ProviderNotConfigured
from app.providers.api_football import ApiFootballAPIError, ApiFootballClient


def make_client(response, seen=None):
    def handler(request):
        if seen is not None:
            seen.append(request)
        assert request.headers.get("x-apisports-key") == "test-secret"
        return response
    return ApiFootballClient(
        api_key="test-secret",
        transport=httpx.MockTransport(handler),
    )


def test_missing_key_fails_before_network():
    client = ApiFootballClient(api_key="")
    with pytest.raises(ProviderNotConfigured):
        asyncio.run(client.fetch_fixtures(date="2026-12-28"))


def test_status_only_reports_key_configuration():
    assert ApiFootballClient(api_key="test-secret").status().configured is True
    assert "not yet verified" in ApiFootballClient(api_key="test-secret").status().note


def test_fixture_request_uses_get_and_api_sports_header():
    seen = []
    client = make_client(httpx.Response(
        200, json={"response": [{"fixture": {"id": 123}}], "results": 1, "errors": []},
        headers={"content-type": "application/json"},
    ), seen)
    result = asyncio.run(client.fetch_fixtures(id=123))
    assert result["response"][0]["fixture"]["id"] == 123
    assert seen[0].method == "GET"
    assert seen[0].url.path == "/fixtures"
    assert seen[0].url.params["id"] == "123"


def test_match_bundle_fetches_only_explicitly_requested_feeds():
    seen = []
    response = httpx.Response(
        200, json={"response": [], "results": 0, "errors": []},
        headers={"content-type": "application/json"},
    )
    client = make_client(response, seen)
    result = asyncio.run(client.fetch_match_data(123, include_lineups=True))
    assert set(result["feeds"]) == {"fixture", "lineups"}
    assert result["model_input"] is False
    assert [request.url.path for request in seen] == ["/fixtures", "/fixtures/lineups"]


@pytest.mark.parametrize("status,category", [
    (401, "authentication_or_entitlement"),
    (403, "authentication_or_entitlement"),
    (429, "rate_limit"),
    (503, "upstream"),
])
def test_http_errors_are_classified_without_leaking_body_or_key(status, category):
    client = make_client(httpx.Response(status, text="private response body"))
    with pytest.raises(ApiFootballAPIError) as exc:
        asyncio.run(client.fetch_status())
    assert exc.value.category == category
    assert "test-secret" not in str(exc.value)
    assert "private response body" not in str(exc.value)


def test_provider_errors_are_sanitized():
    client = make_client(httpx.Response(
        200, json={"response": [], "errors": {"token": "sensitive provider text"}},
        headers={"content-type": "application/json"},
    ))
    with pytest.raises(ApiFootballAPIError) as exc:
        asyncio.run(client.fetch_status())
    assert exc.value.category == "provider_error"
    assert "sensitive provider text" not in str(exc.value)


def test_invalid_endpoint_and_invalid_fixture_id_are_rejected():
    client = ApiFootballClient(api_key="test-secret")
    with pytest.raises(ValueError):
        asyncio.run(client._get_json("../status"))
    with pytest.raises(ValueError):
        asyncio.run(client.fetch_match_data(0))


def test_no_content_is_normalized_to_empty_response():
    client = make_client(httpx.Response(204))
    result = asyncio.run(client.fetch_fixtures(date="2026-12-28"))
    assert result["response"] == []
