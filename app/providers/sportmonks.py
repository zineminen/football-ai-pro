"""Minimal read-only Sportmonks v3 client; never persists provider data."""
from __future__ import annotations
from typing import Any
import httpx
from app.config import settings
from app.providers.base import ProviderNotConfigured

class SportmonksAPIError(RuntimeError):
    def __init__(self, category: str, message: str, status_code: int | None = None):
        super().__init__(message)
        self.category = category
        self.status_code = status_code

class SportmonksClient:
    BASE_URL = "https://api.sportmonks.com/v3/football"
    def __init__(self, token: str | None = None, *, transport: httpx.AsyncBaseTransport | None = None, timeout_seconds: float = 15.0):
        self._token = token if token is not None else settings.sportmonks_api_token
        self._transport = transport
        self._timeout_seconds = timeout_seconds

    @property
    def configured(self) -> bool:
        return bool(self._token and self._token.strip())

    async def _get(self, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.configured:
            raise ProviderNotConfigured("Sportmonks API token is missing.")
        if endpoint.startswith("/") or ".." in endpoint:
            raise ValueError("Invalid Sportmonks endpoint.")
        query = dict(params or {})
        query["api_token"] = self._token.strip()
        try:
            async with httpx.AsyncClient(base_url=self.BASE_URL, timeout=httpx.Timeout(self._timeout_seconds, connect=min(5.0, self._timeout_seconds)), transport=self._transport, follow_redirects=False) as client:
                response = await client.get("/" + endpoint, params=query, headers={"accept":"application/json"})
        except httpx.TimeoutException:
            raise SportmonksAPIError("timeout", "Sportmonks request timed out.") from None
        except httpx.RequestError:
            raise SportmonksAPIError("network", "Could not reach Sportmonks.") from None
        if response.status_code in {401, 403}:
            raise SportmonksAPIError("authentication_or_entitlement", "Sportmonks rejected the token or requested data entitlement.", response.status_code)
        if response.status_code == 429:
            raise SportmonksAPIError("rate_limit", "Sportmonks rate limit reached.", 429)
        if response.status_code >= 500:
            raise SportmonksAPIError("upstream", "Sportmonks returned a server error.", response.status_code)
        if response.status_code < 200 or response.status_code >= 300:
            raise SportmonksAPIError("http", f"Sportmonks returned HTTP {response.status_code}.", response.status_code)
        try:
            payload = response.json()
        except ValueError:
            raise SportmonksAPIError("invalid_json", "Sportmonks returned invalid JSON.", response.status_code) from None
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), (dict, list)):
            raise SportmonksAPIError("schema", "Sportmonks response has an unexpected shape.", response.status_code)
        return payload

    async def find_primeira_liga(self) -> dict[str, Any]:
        # Search by exact competition name; country + seasons are expanded for identity and coverage checks.
        payload = await self._get("leagues/search/Liga%20Portugal", {"include":"country;seasons", "per_page":50, "page":1})
        rows = payload.get("data") or []
        if isinstance(rows, dict):
            rows = [rows]
        matches = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            country = row.get("country") if isinstance(row.get("country"), dict) else {}
            name = str(row.get("name") or "").strip().casefold()
            country_name = str(country.get("name") or "").strip().casefold()
            league_type = str(row.get("type") or "").strip().casefold()
            sub_type = str(row.get("sub_type") or "").strip().casefold()
            # Deliberately reject youth, women's, cups, and similarly named competitions.
            if name in {"primeira liga", "liga portugal", "liga portugal betclic", "liga portugal bwin"} and country_name == "portugal" and league_type == "league" and sub_type in {"", "domestic"} and row.get("sport_id") == 1:
                matches.append(row)
        if len(matches) != 1:
            return {"status":"identity_ambiguous" if matches else "competition_not_found", "candidate_count":len(matches), "search_result_count":len(rows)}
        league = matches[0]
        seasons = league.get("seasons") if isinstance(league.get("seasons"), list) else []
        desired = {"2023/2024":"2023/24", "2024/2025":"2024/25", "2025/2026":"2025/26"}
        season_summary = []
        for season in seasons:
            if not isinstance(season, dict):
                continue
            name = str(season.get("name") or "")
            normalized = name.replace(" ", "")
            label = next((v for k,v in desired.items() if normalized == k.replace(" ", "")), None)
            if label:
                season_summary.append({"label":label,"season_id":season.get("id"),"name":name,"finished":season.get("finished"),"starting_at":season.get("starting_at"),"ending_at":season.get("ending_at")})
        season_summary.sort(key=lambda x:x["label"])
        return {
            "status":"identified",
            "competition":{"id":league.get("id"),"name":league.get("name"),"country":country_name,"type":league.get("type"),"sub_type":league.get("sub_type"),"sport_id":league.get("sport_id")},
            "target_seasons":season_summary,
            "target_season_count":len(season_summary),
            "all_three_target_seasons_available":len(season_summary)==3,
            "raw_fixture_data_requested":False,
            "persisted":False,
            "training_enabled":False,
        }
