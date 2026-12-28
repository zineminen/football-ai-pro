"""API-Football v3 client used as a secondary source.

This client only retrieves and labels provider data. It does not silently merge
records into the training set: callers must verify league/season coverage,
crosswalk the fixture identity, and persist timestamped source snapshots.
"""
from __future__ import annotations

from typing import Any

import httpx

from app.config import settings
from app.providers.base import ProviderNotConfigured, ProviderStatus


class ApiFootballAPIError(RuntimeError):
    """Sanitized API-Football error; never includes keys or raw response bodies."""

    def __init__(
        self,
        category: str,
        message: str,
        status_code: int | None = None,
        diagnostics: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.category = category
        self.status_code = status_code
        self.diagnostics = diagnostics or {}


def _provider_error_diagnostics(errors: Any) -> dict[str, Any]:
    """Expose only error shape and field names, never provider-supplied values."""
    if isinstance(errors, dict):
        fields = sorted(
            "".join(char for char in str(key) if char.isalnum() or char in "_-")[:40]
            for key in errors
        )[:12]
        return {
            "provider_error_shape": "object",
            "provider_error_fields": fields,
            "provider_error_count": len(errors),
        }
    if isinstance(errors, list):
        return {
            "provider_error_shape": "array",
            "provider_error_fields": [],
            "provider_error_count": len(errors),
        }
    return {
        "provider_error_shape": type(errors).__name__,
        "provider_error_fields": [],
        "provider_error_count": 1,
    }


class ApiFootballClient:
    BASE_URL = "https://v3.football.api-sports.io"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_seconds: float = 15.0,
    ):
        self._api_key = api_key if api_key is not None else settings.api_football_api_key
        self._transport = transport
        self._timeout_seconds = timeout_seconds

    def status(self) -> ProviderStatus:
        return ProviderStatus(
            "api_football", False,
            "Provider explicitly excluded by Football AI Pro source policy; no requests are permitted.",
        )

    async def _get_json(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        raise ApiFootballAPIError(
            "provider_excluded",
            "API-Football is explicitly excluded by Football AI Pro source policy; request blocked before network access.",
        )
        if not self._api_key or not self._api_key.strip():
            raise ProviderNotConfigured("API-Football API key is missing.")
        if not endpoint or endpoint.startswith("/") or ".." in endpoint:
            raise ValueError("Invalid API-Football endpoint.")

        try:
            async with httpx.AsyncClient(
                base_url=self.BASE_URL,
                timeout=httpx.Timeout(self._timeout_seconds, connect=min(5.0, self._timeout_seconds)),
                transport=self._transport,
                follow_redirects=False,
            ) as client:
                response = await client.get(
                    f"/{endpoint}",
                    params=params,
                    headers={"x-apisports-key": self._api_key.strip(), "accept": "application/json"},
                )
        except httpx.TimeoutException:
            raise ApiFootballAPIError("timeout", "API-Football request timed out.") from None
        except httpx.RequestError:
            raise ApiFootballAPIError("network", "Could not reach API-Football.") from None

        status = response.status_code
        if status in {401, 403}:
            raise ApiFootballAPIError("authentication_or_entitlement", "API-Football rejected the key or endpoint entitlement.", status)
        if status == 404:
            raise ApiFootballAPIError("endpoint", "API-Football endpoint was not found.", status)
        if status == 429:
            retry_after = response.headers.get("Retry-After")
            suffix = f" Retry-After: {retry_after}." if retry_after else ""
            raise ApiFootballAPIError("rate_limit", "API-Football rate limit reached." + suffix, status)
        if status >= 500:
            raise ApiFootballAPIError("upstream", "API-Football returned a server error.", status)
        if status < 200 or status >= 300:
            raise ApiFootballAPIError("http", f"API-Football returned HTTP {status}.", status)

        try:
            payload = response.json()
        except ValueError:
            raise ApiFootballAPIError("invalid_json", "API-Football returned invalid JSON.", status) from None
        if not isinstance(payload, dict) or not isinstance(payload.get("response"), list):
            raise ApiFootballAPIError("schema", "API-Football response has an unexpected shape.", status)
        errors = payload.get("errors")
        if errors not in (None, {}, [], ""):
            raise ApiFootballAPIError(
                "provider_error",
                "API-Football reported a provider-side query error.",
                status,
                diagnostics=_provider_error_diagnostics(errors),
            )
        return payload

    @staticmethod
    def _result(payload: dict[str, Any], endpoint: str) -> dict[str, Any]:
        return {
            "status": "available" if payload.get("response") else "no_data",
            "provider": "api_football",
            "endpoint": endpoint,
            "results": int(payload.get("results") or len(payload.get("response") or [])),
            "response": payload.get("response") or [],
            "paging": payload.get("paging") or {},
            "provider_time": payload.get("timezone"),
        }

    async def fetch_league_coverage(self, league_id: int, season: int) -> dict[str, Any]:
        """Check the exact league-season coverage before requesting optional feeds."""
        payload = await self._get_json("leagues", {"id": league_id, "season": season})
        rows = payload.get("response") or []
        if not rows:
            return {"status": "no_data", "provider": "api_football", "league_id": league_id, "season": season}
        league = rows[0].get("league") if isinstance(rows[0], dict) else {}
        seasons = rows[0].get("seasons") if isinstance(rows[0], dict) else []
        selected = next(
            (
                row for row in seasons or []
                if isinstance(row, dict) and str(row.get("year")) == str(season)
            ),
            None,
        )
        if selected is None:
            return {
                "status": "season_not_found",
                "provider": "api_football",
                "league_id": league_id,
                "league_name": league.get("name") if isinstance(league, dict) else None,
                "season": season,
                "coverage": {},
            }
        coverage = selected.get("coverage") if isinstance(selected.get("coverage"), dict) else {}
        return {
            "status": "available",
            "provider": "api_football",
            "league_id": league_id,
            "league_name": league.get("name") if isinstance(league, dict) else None,
            "season": season,
            "coverage": coverage if isinstance(coverage, dict) else {},
            "coverage_is_per_league_season": True,
            "coverage_does_not_guarantee_each_fixture": True,
        }

    async def fetch_fixtures(self, league_id: int, season: int, date_from: str | None = None, date_to: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"league": league_id, "season": season}
        if date_from:
            params["from"] = date_from
        if date_to:
            params["to"] = date_to
        return self._result(await self._get_json("fixtures", params), "fixtures")

    async def fetch_match_data(self, fixture_id: int) -> dict[str, Any]:
        """Fetch one fixture; API-Football may embed events, lineups and statistics."""
        payload = await self._get_json("fixtures", {"id": fixture_id})
        result = self._result(payload, "fixtures")
        if len(result["response"]) == 1:
            result["fixture"] = result["response"][0]
        elif len(result["response"]) > 1:
            raise ApiFootballAPIError("schema", "Fixture ID query returned more than one fixture.")
        return result

    async def fetch_fixture_lineups(self, fixture_id: int) -> dict[str, Any]:
        return self._result(await self._get_json("fixtures/lineups", {"fixture": fixture_id}), "fixtures/lineups")

    async def fetch_fixture_statistics(self, fixture_id: int) -> dict[str, Any]:
        return self._result(await self._get_json("fixtures/statistics", {"fixture": fixture_id}), "fixtures/statistics")

    async def fetch_fixture_players(self, fixture_id: int) -> dict[str, Any]:
        return self._result(await self._get_json("fixtures/players", {"fixture": fixture_id}), "fixtures/players")

    async def fetch_fixture_injuries(self, fixture_id: int) -> dict[str, Any]:
        return self._result(await self._get_json("injuries", {"fixture": fixture_id}), "injuries")

    async def fetch_fixture_odds(self, fixture_id: int) -> dict[str, Any]:
        return self._result(await self._get_json("odds", {"fixture": fixture_id}), "odds")
