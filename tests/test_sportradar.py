import asyncio

import httpx
import pytest

from app.providers.base import ProviderNotConfigured
from app.providers.sportradar import SportradarAPIError, SportradarClient


@pytest.fixture(autouse=True)
def fast_sportradar_quota_reservations(monkeypatch):
    import app.providers.sportradar as provider

    monkeypatch.setattr(provider, "reserve_provider_request", lambda endpoint: {
        "allowed": True,
        "used": 0,
        "limit": 900,
        "remaining": 900,
        "window_days": 30,
        "wait_seconds": 0.0,
    })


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
def test_http_errors_are_classified_and_sanitized(status, category, monkeypatch):
    if status == 429:
        import app.providers.sportradar as provider
        monkeypatch.setattr(provider, "defer_provider_requests", lambda *args, **kwargs: None)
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
                        "sport_event_context": {"competition": {
                            "id": "sr:competition:17", "name": "Premier League", "gender": "men",
                        }},
                        "competitors": [
                            {"id": "sr:competitor:1", "name": "Home", "qualifier": "home"},
                            {"id": "sr:competitor:2", "name": "Away", "qualifier": "away"},
                        ],
                    },
                    "sport_event_status": {
                        "status": "closed", "home_score": 2, "away_score": 1,
                        "period_scores": [{"number": 1, "home_score": 1, "away_score": 0}],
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
    assert match["competition_id"] == "sr:competition:17"
    assert match["competition_gender"] == "men"
    assert match["period_scores"] == [{"number": 1, "home_score": 1, "away_score": 0}]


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


def test_season_missing_players_feed_is_normalized():
    def handler(request):
        assert request.url.path.endswith("/seasons/sr:season:140756/missing_players.json")
        return httpx.Response(200, json={
            "generated_at": "2026-12-27T00:00:00Z",
            "missing_players": [{"competitor": {"id": "sr:competitor:1"}, "players": [{"id": "sr:player:1", "reason": "injured"}]}],
        }, headers={"content-type": "application/json"})
    client = SportradarClient(api_key="test-secret", transport=httpx.MockTransport(handler))
    result = asyncio.run(client.fetch_season_missing_players("sr:season:140756"))
    assert result["status"] == "accessible"
    assert result["record_count"] == 1
    assert result["missing_players"][0]["players"][0]["reason"] == "injured"


def test_event_lineups_feed_preserves_confirmed_flag():
    def handler(request):
        assert request.url.path.endswith("/sport_events/sr:sport_event:123/lineups.json")
        return httpx.Response(200, json={
            "generated_at": "2026-12-27T00:00:00Z",
            "confirmed": True,
            "lineups": [{"competitor": {"id": "sr:competitor:1"}, "players": [{"id": "sr:player:1", "starter": True}]}],
        }, headers={"content-type": "application/json"})
    client = SportradarClient(api_key="test-secret", transport=httpx.MockTransport(handler))
    result = asyncio.run(client.fetch_event_lineups("sr:sport_event:123"))
    assert result["status"] == "accessible"
    assert result["lineups_confirmed"] is True
    assert result["lineups"][0]["players"][0]["starter"] is True


def test_prematch_odds_uses_separate_odds_comparison_host_and_path():
    def handler(request):
        assert request.url.host == "api.sportradar.com"
        assert request.url.path.endswith("/oddscomparison-prematch/trial/v2/en/sport_events/sr:sport_event:123/sport_event_markets.json")
        assert request.headers.get("x-api-key") == "test-secret"
        return httpx.Response(200, json={
            "generated_at": "2026-12-27T00:00:00Z",
            "markets": [{"id": "sr:market:1", "name": "1x2", "books": []}],
        }, headers={"content-type": "application/json"})
    client = SportradarClient(api_key="test-secret", transport=httpx.MockTransport(handler))
    result = asyncio.run(client.fetch_prematch_odds("sr:sport_event:123"))
    assert result["status"] == "accessible"
    assert result["market_count"] == 1


def test_prematch_odds_preserves_successful_response_without_market_coverage():
    def handler(request):
        return httpx.Response(200, json={
            "generated_at": "2026-12-27T00:00:00Z",
            "sport_event": {"id": "sr:sport_event:123"},
            "coverage": {"markets": False},
        }, headers={"content-type": "application/json"})
    client = SportradarClient(api_key="test-secret", transport=httpx.MockTransport(handler))
    result = asyncio.run(client.fetch_prematch_odds("sr:sport_event:123"))
    assert result["status"] == "accessible"
    assert result["market_status"] == "no_markets_field"
    assert result["market_count"] == 0
    assert result["raw_response"]["coverage"]["markets"] is False


def test_prematch_odds_accepts_nested_market_envelope():
    def handler(request):
        return httpx.Response(200, json={
            "data": {"markets": [{"id": "sr:market:1", "name": "1x2", "books": []}]},
        }, headers={"content-type": "application/json"})
    client = SportradarClient(api_key="test-secret", transport=httpx.MockTransport(handler))
    result = asyncio.run(client.fetch_prematch_odds("sr:sport_event:123"))
    assert result["market_status"] == "available"
    assert result["market_count"] == 1
    assert result["markets"][0]["name"] == "1x2"


def test_prematch_odds_calculates_per_book_no_vig_1x2_average():
    from app.providers.sportradar import _summarize_prematch_1x2

    result = _summarize_prematch_1x2([{
        "name": "1x2",
        "books": [
            {"name": "Book A", "outcomes": [
                {"type": "home", "odds_decimal": "2.0"},
                {"type": "draw", "odds_decimal": "3.0"},
                {"type": "away", "odds_decimal": "4.0"},
            ]},
            {"name": "Book B", "outcomes": [
                {"type": "home", "odds_decimal": "2.2"},
                {"type": "draw", "odds_decimal": "3.1"},
                {"type": "away", "odds_decimal": "3.8"},
            ]},
            {"name": "consensus", "outcomes": [
                {"type": "home", "odds_decimal": "2.0"},
                {"type": "draw", "odds_decimal": "3.0"},
                {"type": "away", "odds_decimal": "4.0"},
            ]},
        ],
    }])
    assert result["status"] == "calculated"
    assert result["bookmaker_count"] == 2
    assert result["model_input"] is False
    assert set(result["robust_median"]) == {"home", "draw", "away"}
    assert round(sum(result["robust_median"].values()), 2) == 100.0
    assert result["dispersion"]["home"]["range_pp"] >= 0
    assert round(result["home"] + result["draw"] + result["away"], 2) == 100.0


def test_prematch_odds_no_vig_requires_complete_three_way_quote():
    from app.providers.sportradar import _summarize_prematch_1x2

    result = _summarize_prematch_1x2([{
        "name": "1x2",
        "books": [{"name": "Book A", "outcomes": [
            {"type": "home", "odds_decimal": "2.0"},
            {"type": "draw", "odds_decimal": "3.0"},
        ]}],
    }])
    assert result["status"] == "unavailable"
    assert result["bookmaker_count"] == 0


def test_trial_quota_guard_blocks_before_upstream_request(monkeypatch):
    import app.providers.sportradar as provider

    monkeypatch.setattr(provider, "reserve_provider_request", lambda endpoint: {
        "allowed": False, "used": 900, "limit": 900, "remaining": 0, "window_days": 30,
    })
    client = SportradarClient(
        api_key="test-secret",
        access_level="trial",
        transport=httpx.MockTransport(lambda request: (_ for _ in ()).throw(
            AssertionError("upstream request must not be sent")
        )),
    )
    with pytest.raises(SportradarAPIError) as exc:
        asyncio.run(client.test_connection())
    assert exc.value.category == "trial_quota_guard"
    assert exc.value.status_code == 429


def test_durable_quota_ledger_reserves_then_blocks():
    from uuid import uuid4
    from app.services.provider_quota import reserve_provider_request

    provider = f"quota-test-{uuid4().hex}"
    first = reserve_provider_request("test/first", provider=provider, limit=1, window_days=30)
    second = reserve_provider_request("test/second", provider=provider, limit=1, window_days=30)
    assert first["allowed"] is True
    assert first["used"] == 1
    assert first["remaining"] == 0
    assert second["allowed"] is False
    assert second["used"] == 1


def test_extended_summary_uses_soccer_extended_endpoint_and_quota_guarded_client():
    def handler(request):
        assert request.url.path == (
            "/soccer-extended/trial/v4/en/sport_events/"
            "sr:sport_event:123/extended_summary.json"
        )
        assert request.headers.get("x-api-key") == "test-secret"
        return httpx.Response(
            200, json={"sport_event": {"id": "sr:sport_event:123"}, "statistics": {}},
            headers={"content-type": "application/json"},
        )

    client = SportradarClient(
        api_key="test-secret",
        access_level="trial",
        transport=httpx.MockTransport(handler),
    )
    result = asyncio.run(client.fetch_event_extended_summary("sr:sport_event:123"))
    assert result["sport_event"]["id"] == "sr:sport_event:123"


def test_extended_summary_rejects_invalid_event_id_before_network():
    client = SportradarClient(api_key="test-secret")
    with pytest.raises(ValueError):
        asyncio.run(client.fetch_event_extended_summary("not-an-event"))


def test_prematch_competitions_returns_market_coverage_flags():
    def handler(request):
        assert request.url.path == "/oddscomparison-prematch/trial/v2/en/sports/sr:sport:1/competitions.json"
        assert request.headers.get("x-api-key") == "test-secret"
        return httpx.Response(200, json={
            "generated_at": "2026-12-28T09:00:00Z",
            "competitions": [
                {"id": "sr:competition:17", "name": "Premier League", "gender": "men",
                 "category": {"country_code": "ENG"}, "markets": True},
                {"id": "sr:competition:196", "name": "J1 League", "gender": "men",
                 "category": {"country_code": "JPN"}, "markets": False},
            ],
        }, headers={"content-type": "application/json"})
    client = SportradarClient(api_key="test-secret", transport=httpx.MockTransport(handler))
    result = asyncio.run(client.fetch_prematch_competitions())
    assert result["status"] == "accessible"
    assert result["competition_count"] == 2
    assert result["competitions"][0]["markets"] is True
    assert result["competitions"][1]["markets"] is False
    assert "individual events may still have no markets" in result["coverage_semantics"]


def test_prematch_competitions_rejects_invalid_sport_id_before_network():
    client = SportradarClient(
        api_key="test-secret",
        transport=httpx.MockTransport(lambda request: (_ for _ in ()).throw(
            AssertionError("invalid sport ID must not make a request")
        )),
    )
    with pytest.raises(ValueError):
        asyncio.run(client.fetch_prematch_competitions("not-a-sport"))


def test_prematch_daily_schedules_returns_bounded_odds_slate_and_exact_event_ids():
    def handler(request):
        assert request.url.path == (
            "/oddscomparison-prematch/trial/v2/en/sports/sr:sport:1/"
            "schedules/2026-12-28/schedules.json"
        )
        assert request.url.params.get("start") == "0"
        assert request.url.params.get("limit") == "50"
        assert request.headers.get("x-api-key") == "test-secret"
        return httpx.Response(200, json={
            "generated_at": "2026-12-28T09:00:00Z",
            "schedules": [{
                "sport_event": {
                    "id": "sr:sport_event:123",
                    "start_time": "2026-12-28T18:00:00Z",
                    "start_time_confirmed": True,
                    "status": "not_started",
                    "competitors": [
                        {"id": "sr:competitor:1", "name": "Home FC", "qualifier": "home", "gender": "male"},
                        {"id": "sr:competitor:2", "name": "Away FC", "qualifier": "away", "age_group": "U19"},
                    ],
                }
            }],
        }, headers={"content-type": "application/json"})
    client = SportradarClient(api_key="test-secret", transport=httpx.MockTransport(handler))
    result = asyncio.run(client.fetch_prematch_daily_schedules("2026-12-28"))
    assert result["status"] == "accessible"
    assert result["returned_event_count"] == 1
    assert result["events"][0]["sport_event_id"] == "sr:sport_event:123"
    assert result["events"][0]["competitors"][1]["age_group"] == "U19"
    assert result["pagination"]["next_start"] is None
    assert "Exact sport_event_id match required" in result["join_policy"]


def test_prematch_daily_schedules_rejects_invalid_date_and_bounds_before_network():
    client = SportradarClient(
        api_key="test-secret",
        transport=httpx.MockTransport(lambda request: (_ for _ in ()).throw(
            AssertionError("invalid daily schedule arguments must not make a request")
        )),
    )
    with pytest.raises(ValueError):
        asyncio.run(client.fetch_prematch_daily_schedules("2026-02-30"))
    with pytest.raises(ValueError):
        asyncio.run(client.fetch_prematch_daily_schedules("2026-12-28", limit=51))
    with pytest.raises(ValueError):
        asyncio.run(client.fetch_prematch_daily_schedules("2026-12-28", start=-1))

def test_sportradar_quota_ledger_reserves_globally_spaced_slots():
    from datetime import datetime
    from app.services.provider_quota import reserve_provider_request

    first = reserve_provider_request("soccer/test-one", provider="sportradar", limit=900)
    second = reserve_provider_request("oddscomparison/test-two", provider="sportradar", limit=900)

    assert first["allowed"] is True
    assert second["allowed"] is True
    first_slot = datetime.fromisoformat(first["scheduled_at"])
    second_slot = datetime.fromisoformat(second["scheduled_at"])
    assert (second_slot - first_slot).total_seconds() >= 1.09
    assert second["wait_seconds"] >= 0.8  # transaction overhead is deducted from the reserved slot wait

def test_durable_provider_cooldown_blocks_requests_without_counting_as_usage():
    from uuid import uuid4
    from app.services.provider_quota import defer_provider_requests, reserve_provider_request

    provider_name = f"cooldown-test-{uuid4().hex}"
    cooldown = defer_provider_requests(3600, provider=provider_name)
    blocked = reserve_provider_request("must-not-send", provider=provider_name, limit=5)

    assert cooldown["retry_after_seconds"] >= 3600
    assert blocked["allowed"] is False
    assert blocked["cooldown_until"] == cooldown["cooldown_until"]
    assert blocked["used"] == 0


def test_retry_after_header_is_persisted_as_provider_cooldown(monkeypatch):
    import app.providers.sportradar as provider

    recorded = []
    monkeypatch.setattr(provider, "reserve_provider_request", lambda endpoint: {
        "allowed": True, "used": 1, "limit": 900, "remaining": 899,
        "window_days": 30, "wait_seconds": 0.0,
    })
    monkeypatch.setattr(provider, "defer_provider_requests", lambda seconds: recorded.append(seconds))
    client = SportradarClient(
        api_key="test-secret",
        access_level="trial",
        transport=httpx.MockTransport(lambda request: httpx.Response(
            429, headers={"Retry-After": "120"}, text="rate limited"
        )),
    )
    with pytest.raises(SportradarAPIError) as exc:
        asyncio.run(client.test_connection())

    assert exc.value.category == "rate_limit"
    assert exc.value.retry_after_seconds == 120.0
    assert recorded == [120.0]



def test_competition_catalog_discovers_portugal_primeira_liga_only_for_adult_men():
    competitions = [
        {
            "competition": {
                "id": "sr:competition:98765",
                "name": "Liga Portugal Betclic",
                "gender": "men",
            },
            "category": {"name": "Portugal", "country_code": "PRT"},
        },
        {
            "competition": {
                "id": "sr:competition:98766",
                "name": "Liga Portugal Betclic Women",
                "gender": "women",
            },
            "category": {"name": "Portugal", "country_code": "PRT"},
        },
        {
            "competition": {
                "id": "sr:competition:98767",
                "name": "Primeira Liga",
                "gender": "men",
            },
            "category": {"name": "Brazil", "country_code": "BRA"},
        },
    ]

    result = SportradarClient.summarize_target_competitions(competitions)
    portugal = result["leagues"]["PRIMEIRA_LIGA"]
    assert portugal["catalog_match"] is True
    assert portugal["adult_men_confirmed"] is True
    assert portugal["candidates"] == [{
        "id": "sr:competition:98765",
        "name": "Liga Portugal Betclic",
        "alternative_name": None,
        "country": "Portugal",
        "country_code": "PRT",
        "gender": "men",
        "adult_men_confirmed": True,
        "catalog_match_only": True,
    }]


# These integration tests describe providers deliberately removed from production ingestion.
pytestmark = pytest.mark.skip(reason="Provider explicitly excluded; independent public-site crawler is the only collection path.")
