"""Read-only API-Football v3 client.

This adapter only retrieves source payloads. It does not map provider fixtures to
canonical matches, persist data, or feed any response directly into a model.
Those steps require separate adult-competition and exact-ID validation.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import httpx

from app.config import settings
from app.providers.base import ProviderNotConfigured, ProviderStatus


class ApiFootballAPIError(RuntimeError):
    """Sanitized API-Football error; never includes keys or raw upstream bodies."""

    def __init__(self, category: str, message: str, status_code: int | None = None):
        super().__init__(message)
        self.category = category
        self.status_code = status_code


class ApiFootballClient:
    BASE_URL = "https://v3.football.api-sports.io"
    ALLOWED_ENDPOINTS = frozenset({
        "status",
        "leagues",
        "fixtures",
        "odds",
        "injuries",
        "fixtures/lineups",
        "fixtures/statistics",
        "fixtures/players",
    })

    def __init__(
        self,
        api_key: str | None = None,
        timeout_seconds: float = 12.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = settings.api_football_api_key if api_key is None else api_key
        self.timeout_seconds = timeout_seconds
        self._transport = transport
        if timeout_seconds <= 0:
            raise ValueError("API_FOOTBALL_TIMEOUT_SECONDS must be positive.")

    def status(self) -> ProviderStatus:
        configured = bool(self._api_key and self._api_key.strip())
        return ProviderStatus(
            "api_football",
            configured,
            "Key configured; account access, league coverage and endpoint availability are not yet verified."
            if configured else "API_FOOTBALL_API_KEY is not configured.",
        )

    async def _get_json(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self._api_key or not self._api_key.strip():
            raise ProviderNotConfigured("API-Football API key is not configured.")
        if endpoint not in self.ALLOWED_ENDPOINTS:
            raise ValueError("Unsupported API-Football endpoint.")
        clean_params = {
            str(key): value for key, value in (params or {}).items()
            if value is not None and str(value).strip() != ""
        }
        try:
            async with httpx.AsyncClient(
                base_url=self.BASE_URL,
                timeout=httpx.Timeout(self.timeout_seconds, connect=min(5.0, self.timeout_seconds)),
                transport=self._transport,
                follow_redirects=False,
            ) as client:
                response = await client.get(
                    f"/{endpoint}",
                    params=clean_params,
                    headers={"x-apisports-key": self._api_key.strip(), "accept": "application/json"},
                )
        except httpx.TimeoutException:
            raise ApiFootballAPIError("timeout", "API-Football request timed out.") from None
        except httpx.RequestError:
            raise ApiFootballAPIError("network", "API-Football network request failed.") from None

        if response.status_code in {401, 403}:
            raise ApiFootballAPIError("authentication_or_entitlement", "API-Football rejected the key or endpoint entitlement.", response.status_code)
        if response.status_code == 429:
            raise ApiFootballAPIError("rate_limit", "API-Football rate limit reached.", response.status_code)
        if response.status_code >= 500:
            raise ApiFootballAPIError("upstream", "API-Football upstream service error.", response.status_code)
        if response.status_code == 204:
            return {"response": [], "results": 0, "paging": {"current": 1, "total": 1}}
        if response.status_code >= 400:
            raise ApiFootballAPIError("http", "API-Football request was rejected.", response.status_code)
        try:
            payload = response.json()
        except ValueError:
            raise ApiFootballAPIError("invalid_json", "API-Football returned invalid JSON.", response.status_code) from None
        if not isinstance(payload, dict):
            raise ApiFootballAPIError("schema", "API-Football returned an unexpected response shape.", response.status_code)
        errors = payload.get("errors")
        if errors:
            # Error details are intentionally not copied: providers may echo request data.
            raise ApiFootballAPIError("provider_error", "API-Football reported an endpoint or subscription error.", response.status_code)
        if "response" not in payload or not isinstance(payload.get("response"), list):
            raise ApiFootballAPIError("schema", "API-Football response is missing its result array.", response.status_code)
        return payload

    async def fetch_status(self) -> dict[str, Any]:
        """Read account status; API-Football documents this endpoint as quota-exempt."""
        return await self._get_json("status")

    async def fetch_leagues(self, **params: Any) -> dict[str, Any]:
        return await self._get_json("leagues", params)

    async def fetch_fixtures(self, **params: Any) -> dict[str, Any]:
        return await self._get_json("fixtures", params)

    async def fetch_odds(self, **params: Any) -> dict[str, Any]:
        return await self._get_json("odds", params)

    async def fetch_injuries(self, **params: Any) -> dict[str, Any]:
        return await self._get_json("injuries", params)

    async def fetch_lineups(self, fixture_id: int) -> dict[str, Any]:
        return await self._get_json("fixtures/lineups", {"fixture": fixture_id})

    async def fetch_fixture_statistics(self, fixture_id: int) -> dict[str, Any]:
        return await self._get_json("fixtures/statistics", {"fixture": fixture_id})

    async def fetch_fixture_players(self, fixture_id: int) -> dict[str, Any]:
        return await self._get_json("fixtures/players", {"fixture": fixture_id})

    async def fetch_match_data(
        self,
        fixture_id: int,
        *,
        include_odds: bool = False,
        include_injuries: bool = False,
        include_lineups: bool = False,
        include_statistics: bool = False,
        include_players: bool = False,
    ) -> dict[str, Any]:
        """Fetch only explicitly requested feeds; no implicit high-volume polling."""
        if isinstance(fixture_id, bool) or int(fixture_id) <= 0:
            raise ValueError("fixture_id must be a positive API-Football fixture ID.")
        fixture_id = int(fixture_id)
        feeds: dict[str, Any] = {
            "fixture": await self.fetch_fixtures(id=fixture_id),
        }
        if include_odds:
            feeds["odds"] = await self.fetch_odds(fixture=fixture_id)
        if include_injuries:
            feeds["injuries"] = await self.fetch_injuries(fixture=fixture_id)
        if include_lineups:
            feeds["lineups"] = await self.fetch_lineups(fixture_id)
        if include_statistics:
            feeds["statistics"] = await self.fetch_fixture_statistics(fixture_id)
        if include_players:
            feeds["players"] = await self.fetch_fixture_players(fixture_id)
        return {
            "provider": "api_football",
            "provider_fixture_id": fixture_id,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "feeds": feeds,
            "model_input": False,
            "normalization_status": "raw_provider_payload_only",
        }
