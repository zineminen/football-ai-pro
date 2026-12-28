"""Small, safe Sportradar Soccer v4 client.

The catalog smoke test validates API connectivity only. It does not imply that
all requested leagues/feeds are licensed or that match collection is complete.
"""
from __future__ import annotations

import asyncio
import math
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from statistics import median, pstdev
from typing import Any

import httpx

from app.config import settings
from app.providers.base import ProviderNotConfigured, ProviderStatus
from app.services.provider_quota import (
    DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS,
    defer_provider_requests,
    reserve_provider_request,
)


class SportradarAPIError(RuntimeError):
    """Sanitized upstream error; never includes request headers or response body."""

    def __init__(
        self,
        category: str,
        message: str,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
    ):
        super().__init__(message)
        self.category = category
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds


def _parse_retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value.strip()))
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0.0, (retry_at.astimezone(timezone.utc) - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def _summarize_prematch_1x2(markets: list[dict[str, Any]]) -> dict[str, Any]:
    """Calculate auditable bookmaker no-vig mean and robust median; never feed the model directly."""
    bookmaker_probabilities: list[dict[str, float]] = []
    for market in markets:
        if str(market.get("name", "")).strip().lower() not in {"1x2", "three way"}:
            continue
        for book in market.get("books") or []:
            if book.get("removed") or str(book.get("name", "")).strip().lower() == "consensus":
                continue
            implied: dict[str, float] = {}
            for outcome in book.get("outcomes") or []:
                if outcome.get("removed"):
                    continue
                kind = str(outcome.get("type", "")).strip().lower()
                try:
                    price = float(outcome.get("odds_decimal"))
                except (TypeError, ValueError):
                    continue
                if kind in {"home", "draw", "away"} and price > 1:
                    implied[kind] = 1.0 / price
            if set(implied) == {"home", "draw", "away"}:
                total = sum(implied.values())
                if total > 0:
                    bookmaker_probabilities.append({key: value / total for key, value in implied.items()})
    if not bookmaker_probabilities:
        return {"status": "unavailable", "reason": "no_complete_1x2_bookmaker_quotes", "bookmaker_count": 0}

    count = len(bookmaker_probabilities)
    mean_prob = {
        key: sum(row[key] for row in bookmaker_probabilities) / count
        for key in ("home", "draw", "away")
    }
    raw_median = {
        key: median(row[key] for row in bookmaker_probabilities)
        for key in ("home", "draw", "away")
    }
    median_total = sum(raw_median.values())
    robust_median = {
        key: raw_median[key] / median_total
        for key in ("home", "draw", "away")
    } if median_total > 0 else mean_prob
    dispersion = {
        key: {
            "std_pp": round(pstdev(row[key] for row in bookmaker_probabilities) * 100, 3) if count > 1 else 0.0,
            "range_pp": round((max(row[key] for row in bookmaker_probabilities) - min(row[key] for row in bookmaker_probabilities)) * 100, 3),
        }
        for key in ("home", "draw", "away")
    }
    return {
        "status": "calculated",
        "method": "per_book_overround_removed_then_equal_weight_average",
        "bookmaker_count": count,
        "home": round(mean_prob["home"] * 100, 2),
        "draw": round(mean_prob["draw"] * 100, 2),
        "away": round(mean_prob["away"] * 100, 2),
        "robust_median": {key: round(value * 100, 2) for key, value in robust_median.items()},
        "dispersion": dispersion,
        "model_input": False,
    }


def _market_specifier_key(value: Any) -> str:
    """Stable key for a market line; preserves handicap/total specifiers verbatim."""
    if isinstance(value, dict):
        return "&".join(f"{key}={value[key]}" for key in sorted(value))
    return str(value or "")


def _summarize_prematch_markets(markets: list[dict[str, Any]]) -> dict[str, Any]:
    """Create per-book no-vig probabilities for every complete, same-line market.

    Deliberately has no league allowlist: this is a provider-level odds normalizer
    and can process any competition returned for the exact event. Model training
    and prediction league isolation are enforced elsewhere.
    """
    grouped: dict[tuple[str, str, str], dict[str, list[dict[str, float]]]] = {}
    for market in markets:
        if not isinstance(market, dict):
            continue
        market_name = str(market.get("name") or market.get("market_name") or "unknown").strip()
        market_specifier = _market_specifier_key(
            market.get("specifiers") if market.get("specifiers") is not None
            else market.get("specifier")
        )
        books = market.get("books") if isinstance(market.get("books"), list) else []
        for book in books:
            if not isinstance(book, dict) or book.get("removed"):
                continue
            book_name = str(book.get("name") or "").strip()
            if not book_name or book_name.lower() == "consensus":
                continue
            implied: dict[str, float] = {}
            duplicate_outcome = False
            line_values: set[str] = set()
            outcomes = book.get("outcomes") if isinstance(book.get("outcomes"), list) else []
            for outcome in outcomes:
                if not isinstance(outcome, dict) or outcome.get("removed"):
                    continue
                outcome_type = str(outcome.get("type") or outcome.get("name") or "").strip().lower()
                outcome_specifier = _market_specifier_key(
                    outcome.get("specifiers") if outcome.get("specifiers") is not None
                    else outcome.get("specifier")
                )
                outcome_line_parts = []
                for field in ("handicap", "total"):
                    if outcome.get(field) is not None:
                        outcome_line_parts.append(f"{field}={outcome[field]}")
                        line_values.add(f"{field}={outcome[field]}")
                if outcome_specifier:
                    outcome_line_parts.append(outcome_specifier)
                label = outcome_type + (f"|{'&'.join(outcome_line_parts)}" if outcome_line_parts else "")
                try:
                    price = float(outcome.get("odds_decimal"))
                except (TypeError, ValueError):
                    continue
                if outcome_type and math.isfinite(price) and price > 1:
                    if label in implied:
                        duplicate_outcome = True
                        break
                    implied[label] = 1.0 / price
            # Duplicate selections make the quote ambiguous; never let the last
            # occurrence silently overwrite an earlier price.
            if duplicate_outcome:
                continue
            # Enforce known market cardinalities; generic two-way markets remain
            # supported without hard-coding a competition or league list.
            market_name_key = market_name.lower().replace("_", " ").strip()
            if market_name_key in {"1x2", "three way", "3 way", "3way", "handicap", "handicap 3 way", "european handicap"}:
                expected_outcomes = 3
            elif market_name_key in {"2way", "2 way"} or "asian handicap" in market_name_key or "total" in market_name_key or "over under" in market_name_key:
                expected_outcomes = 2
            else:
                expected_outcomes = None
            if (
                (expected_outcomes is not None and len(implied) != expected_outcomes)
                or (expected_outcomes is None and len(implied) not in {2, 3})
            ):
                continue
            total = sum(implied.values())
            if total <= 0:
                continue
            normalized = {key: value / total for key, value in implied.items()}
            outcome_line_key = "|".join(sorted(line_values))
            group_key = (market_name, market_specifier, outcome_line_key)
            grouped.setdefault(group_key, {}).setdefault(book_name, []).append(normalized)

    reports: list[dict[str, Any]] = []
    for (market_name, market_specifier, outcome_line_key), books in sorted(grouped.items()):
        # Compare only books quoting the exact same outcome set.
        signatures: dict[tuple[str, ...], list[dict[str, float]]] = {}
        for quote_rows in books.values():
            for probabilities in quote_rows:
                signature = tuple(sorted(probabilities))
                signatures.setdefault(signature, []).append(probabilities)
        if not signatures:
            continue
        signature, rows = max(signatures.items(), key=lambda item: len(item[1]))
        if len(rows) < 1:
            continue
        medians = {label: median(row[label] for row in rows) for label in signature}
        median_total = sum(medians.values())
        consensus = {label: round(value / median_total * 100, 3) for label, value in medians.items()}
        reports.append({
            "market_name": market_name,
            "market_specifier": market_specifier,
            "outcome_line_key": outcome_line_key,
            "status": "calculated",
            "bookmaker_count": len(rows),
            "outcome_keys": list(signature),
            "no_vig_median": consensus,
            "method": "per_book_overround_removed_then_same_line_equal_bookmaker_median",
        })
    return {
        "status": "calculated" if reports else "unavailable",
        "market_count": len(reports),
        "markets": reports,
        "scope": "all returned competitions; no league-specific filter at odds normalization layer",
    }

class SportradarClient:
    BASE_URL = "https://api.sportradar.com"

    def __init__(
        self,
        api_key: str | None = None,
        access_level: str | None = None,
        language: str | None = None,
        timeout_seconds: float | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = settings.sportradar_api_key if api_key is None else api_key
        self.access_level = access_level or settings.sportradar_access_level
        self.language = language or settings.sportradar_language
        self.timeout_seconds = timeout_seconds or settings.sportradar_timeout_seconds
        self._transport = transport

        if self.access_level not in {"trial", "production"}:
            raise ValueError("SPORTRADAR_ACCESS_LEVEL must be trial or production.")
        if not self.language or not self.language.isalpha() or len(self.language) not in {2, 3}:
            raise ValueError("SPORTRADAR_LANGUAGE must be a supported language code.")
        if self.timeout_seconds <= 0:
            raise ValueError("SPORTRADAR_TIMEOUT_SECONDS must be positive.")

    @staticmethod
    async def _reserve_quota(endpoint: str) -> None:
        try:
            quota = await asyncio.to_thread(reserve_provider_request, endpoint)
        except Exception:
            raise SportradarAPIError(
                "quota_ledger_unavailable",
                "Sportradar request blocked because the durable quota ledger is unavailable.",
            ) from None
        if not quota["allowed"]:
            if quota.get("cooldown_until"):
                raise SportradarAPIError(
                    "rate_limit_cooldown",
                    f"Sportradar requests paused until {quota['cooldown_until']}; no upstream request was sent.",
                    429,
                    float(quota.get("retry_after_seconds") or 0.0),
                )
            raise SportradarAPIError(
                "trial_quota_guard",
                f"Sportradar trial safety limit reached: {quota['used']}/{quota['limit']} requests "
                f"in the rolling {quota['window_days']}-day window; upstream request was not sent.",
                429,
            )
        wait_seconds = max(0.0, float(quota.get("wait_seconds") or 0.0))
        if wait_seconds:
            await asyncio.sleep(wait_seconds)

    def status(self) -> ProviderStatus:
        configured = bool(self._api_key and self._api_key.strip())
        return ProviderStatus(
            "sportradar",
            configured,
            "Key configured; live connectivity and product entitlements are not yet verified."
            if configured else "SPORTRADAR_API_KEY is not configured.",
        )

    async def _get_json(
        self,
        feed_path: str,
        params: dict[str, Any] | None = None,
        *,
        api_family: str = "soccer",
        api_key: str | None = None,
    ) -> dict[str, Any]:
        request_key = api_key or self._api_key
        if not request_key or not request_key.strip():
            raise ProviderNotConfigured("Sportradar API key is not configured.")

        await self._reserve_quota(f"{api_family}/{feed_path}")
        url = f"{self.BASE_URL}/{api_family}/{self.access_level}/v4/{self.language}/{feed_path}.json"
        headers = {
            "accept": "application/json",
            "x-api-key": request_key.strip(),
        }
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_seconds, connect=min(5.0, self.timeout_seconds)),
                transport=self._transport,
                follow_redirects=False,
            ) as client:
                response = await client.get(url, headers=headers, params=params)
        except httpx.TimeoutException:
            raise SportradarAPIError("timeout", "Sportradar request timed out.") from None
        except httpx.RequestError:
            raise SportradarAPIError("network", "Could not reach Sportradar API.") from None

        status = response.status_code
        if status in {401, 403}:
            raise SportradarAPIError(
                "authentication_or_entitlement",
                "Sportradar rejected the key or this product/access level is not enabled.",
                status,
            )
        if status == 404:
            raise SportradarAPIError("endpoint", "Sportradar endpoint was not found.", status)
        if status == 429:
            retry_after_seconds = _parse_retry_after_seconds(response.headers.get("Retry-After"))
            cooldown_seconds = (
                retry_after_seconds
                if retry_after_seconds and retry_after_seconds > 0
                else float(DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS)
            )
            try:
                await asyncio.to_thread(defer_provider_requests, cooldown_seconds)
            except Exception:
                raise SportradarAPIError(
                    "rate_limit",
                    "Sportradar rate limit reached; durable cooldown could not be recorded.",
                    status,
                    cooldown_seconds,
                ) from None
            raise SportradarAPIError(
                "rate_limit",
                "Sportradar rate limit reached; all provider requests are paused during the cooldown.",
                status,
                cooldown_seconds,
            )
        if 500 <= status <= 599:
            raise SportradarAPIError("upstream", "Sportradar service returned a server error.", status)
        if status < 200 or status >= 300:
            raise SportradarAPIError("http", f"Sportradar returned HTTP {status}.", status)

        content_type = response.headers.get("content-type", "").lower()
        if "json" not in content_type:
            raise SportradarAPIError("content_type", "Sportradar response was not JSON.", status)
        try:
            payload = response.json()
        except ValueError:
            raise SportradarAPIError("invalid_json", "Sportradar returned invalid JSON.", status) from None
        if not isinstance(payload, dict):
            raise SportradarAPIError("schema", "Sportradar JSON response had an unexpected shape.", status)
        return payload

    async def test_connection(self) -> dict[str, Any]:
        """One-request, read-only connectivity check against the competitions catalog."""
        payload = await self._get_json("competitions")
        competitions = payload.get("competitions")
        if not isinstance(competitions, list):
            raise SportradarAPIError(
                "schema", "Sportradar competitions response did not contain a competitions list.", 200
            )
        return {
            "success": True,
            "provider": "sportradar",
            "access_level": self.access_level,
            "http_status": 200,
            "competitions_count": len(competitions),
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "validation_scope": "Soccer v4 competitions catalog connectivity only",
        }

    async def fetch_competitions(self) -> list[dict[str, Any]]:
        payload = await self._get_json("competitions")
        competitions = payload.get("competitions")
        if not isinstance(competitions, list) or any(not isinstance(item, dict) for item in competitions):
            raise SportradarAPIError("schema", "Sportradar competitions payload is malformed.", 200)
        return competitions

    @staticmethod
    def summarize_target_competitions(competitions: list[dict[str, Any]]) -> dict[str, Any]:
        """Match requested adult leagues against catalog metadata without guessing IDs."""
        targets = {
            "EPL": {"country": "ENG", "aliases": {"premier league", "english premier league"}},
            "LALIGA": {"country": "ESP", "aliases": {"la liga", "laliga", "primera division"}},
            "SERIE_A": {"country": "ITA", "aliases": {"serie a", "italian serie a"}},
            "BUNDESLIGA": {"country": "DEU", "aliases": {"bundesliga", "german bundesliga"}},
            "LIGUE_1": {"country": "FRA", "aliases": {"ligue 1", "league 1"}},
            "J_LEAGUE": {"country": "JPN", "aliases": {"j1 league", "j league", "j.league", "j1"}},
            "A_LEAGUE_MEN": {"country": "AUS", "aliases": {"a league", "a-league", "a league men"}},
            "EFL_CHAMPIONSHIP": {"country": "ENG", "aliases": {"championship", "efl championship", "english football league championship"}},
            "PRIMEIRA_LIGA": {
                "country": "PRT",
                "aliases": {"primeira liga", "liga portugal", "liga portugal betclic", "liga portugal bwin"},
            },
        }

        def norm(value: Any) -> str:
            return "".join(ch.lower() for ch in str(value or "") if ch.isalnum())

        result: dict[str, Any] = {}
        for key, target in targets.items():
            found = []
            for item in competitions:
                comp = item.get("competition") if isinstance(item.get("competition"), dict) else item
                category = item.get("category") if isinstance(item.get("category"), dict) else {}
                name = comp.get("name")
                alt = comp.get("alternative_name")
                names = {norm(name), norm(alt)}
                aliases = {norm(x) for x in target["aliases"]}
                country = str(category.get("country_code") or "").upper()
                gender = str(comp.get("gender") or "").lower()
                name_match = bool(names & aliases)
                country_match = country == target["country"]
                if name_match and country_match:
                    found.append({
                        "id": comp.get("id"),
                        "name": name,
                        "alternative_name": alt,
                        "country": category.get("name"),
                        "country_code": country or None,
                        "gender": gender or None,
                        "adult_men_confirmed": gender == "men",
                        "catalog_match_only": True,
                    })
            result[key] = {
                "catalog_match": bool(found),
                "adult_men_confirmed": any(x["adult_men_confirmed"] for x in found),
                "candidates": found,
            }
        return {
            "catalog_count": len(competitions),
            "leagues": result,
            "validation_scope": "competition catalog matching only; season and match-feed access not yet tested",
        }

    async def fetch_competition_seasons(self, competition_id: str) -> dict[str, Any]:
        """Read the season catalog for one known competition ID; return sanitized fields only."""
        if not competition_id.startswith("sr:competition:") or not competition_id.removeprefix("sr:competition:").isdigit():
            raise ValueError("Invalid Sportradar competition ID.")
        payload = await self._get_json(f"competitions/{competition_id}/seasons")
        seasons = payload.get("seasons")
        if not isinstance(seasons, list) or any(not isinstance(item, dict) for item in seasons):
            raise SportradarAPIError("schema", "Sportradar seasons response was malformed.", 200)
        safe_seasons = []
        for season in seasons:
            safe_seasons.append({
                "id": season.get("id"),
                "name": season.get("name"),
                "year": season.get("year"),
                "start_date": season.get("start_date"),
                "end_date": season.get("end_date"),
                "is_current": season.get("current_season"),
            })
        return {"competition_id": competition_id, "season_count": len(safe_seasons), "seasons": safe_seasons}

    async def fetch_season_schedule(self, season_id: str, limit: int = 10, start: int = 0) -> dict[str, Any]:
        """Read a bounded sample of one season's schedule; never fetch an unbounded feed."""
        if not season_id.startswith("sr:season:") or not season_id.removeprefix("sr:season:").isdigit():
            raise ValueError("Invalid Sportradar season ID.")
        if not 1 <= limit <= 1000:
            raise ValueError("Schedule limit must be between 1 and 1000.")
        if start < 0:
            raise ValueError("Schedule start offset cannot be negative.")
        payload = await self._get_json(f"seasons/{season_id}/schedules", params={"limit": limit, "start": start})
        schedules = payload.get("schedules")
        if not isinstance(schedules, list) or any(not isinstance(item, dict) for item in schedules):
            raise SportradarAPIError("schema", "Sportradar season schedule response was malformed.", 200)
        safe_matches = []
        for item in schedules:
            event = item.get("sport_event") if isinstance(item.get("sport_event"), dict) else {}
            context = event.get("sport_event_context") if isinstance(event.get("sport_event_context"), dict) else {}
            competition = context.get("competition") if isinstance(context.get("competition"), dict) else {}
            competitors = event.get("competitors") if isinstance(event.get("competitors"), list) else []
            safe_competitors = []
            for competitor in competitors:
                if isinstance(competitor, dict):
                    safe_competitors.append({
                        "id": competitor.get("id"),
                        "name": competitor.get("name"),
                        "qualifier": competitor.get("qualifier"),
                    })
            event_status = item.get("sport_event_status") if isinstance(item.get("sport_event_status"), dict) else {}
            period_scores = event_status.get("period_scores") if isinstance(event_status.get("period_scores"), list) else []
            safe_matches.append({
                "sport_event_id": event.get("id"),
                "start_time": event.get("start_time"),
                "start_time_confirmed": event.get("start_time_confirmed"),
                "status": event_status.get("status"),
                "home_score": event_status.get("home_score"),
                "away_score": event_status.get("away_score"),
                "period_scores": period_scores,
                "competitors": safe_competitors,
                "coverage": item.get("coverage"),
                "competition": competition.get("name"),
                # Preserve provider competition identity for downstream adult-league
                # verification; dropping this field makes every schedule import fail
                # the exact competition-ID quality gate.
                "competition_id": competition.get("id"),
                "competition_gender": competition.get("gender"),
            })
        return {
            "season_id": season_id,
            "start": start,
            "limit": limit,
            "generated_at": payload.get("generated_at"),
            "returned_match_count": len(safe_matches),
            "matches": safe_matches,
        }

    async def fetch_season_missing_players(self, season_id: str) -> dict[str, Any]:
        """Retrieve season-level unavailable players; absence is not inferred from errors."""
        if not season_id.startswith("sr:season:") or not season_id.removeprefix("sr:season:").isdigit():
            raise ValueError("Invalid Sportradar season ID.")
        payload = await self._get_json(f"seasons/{season_id}/missing_players")
        rows = payload.get("missing_players")
        if rows is None:
            rows = payload.get("competitors")
        if not isinstance(rows, list):
            raise SportradarAPIError("schema", "Missing players response did not contain a recognized list.", 200)
        return {
            "status": "accessible",
            "provider": "sportradar",
            "season_id": season_id,
            "generated_at": payload.get("generated_at"),
            "missing_players": rows,
            "record_count": len(rows),
        }

    async def fetch_event_lineups(self, sport_event_id: str) -> dict[str, Any]:
        """Retrieve event lineup data without assuming that an accessible feed is confirmed."""
        if not isinstance(sport_event_id, str) or not sport_event_id.startswith("sr:sport_event:") or not sport_event_id.removeprefix("sr:sport_event:").isdigit():
            raise ValueError("Invalid Sportradar sport event ID.")
        payload = await self._get_json(f"sport_events/{sport_event_id}/lineups")
        return {
            "status": "accessible",
            "provider": "sportradar",
            "sport_event_id": sport_event_id,
            "generated_at": payload.get("generated_at"),
            "lineups": payload.get("lineups", payload),
            "lineups_confirmed": payload.get("confirmed", payload.get("lineups_confirmed")),
            "data": payload,
        }

    async def fetch_prematch_competitions(self, sport_id: str = "sr:sport:1") -> dict[str, Any]:
        """Read Odds Comparison competition coverage flags before event-market polling.

        The provider's markets flag is the authoritative package-level indicator
        for whether a competition is offered by this key. It does not guarantee
        that every individual event has a market board.
        """
        if (
            not isinstance(sport_id, str)
            or not sport_id.startswith("sr:sport:")
            or not sport_id.removeprefix("sr:sport:").isdigit()
        ):
            raise ValueError("Invalid Sportradar sport ID.")
        api_key = getattr(settings, "sportradar_odds_api_key", None) or self._api_key
        if not api_key or not api_key.strip():
            raise ProviderNotConfigured("SPORTRADAR_ODDS_API_KEY or SPORTRADAR_API_KEY is not configured.")
        endpoint = f"sports/{sport_id}/competitions"
        await self._reserve_quota(f"oddscomparison-prematch/{endpoint}")
        url = f"https://api.sportradar.com/oddscomparison-prematch/{self.access_level}/v2/en/{endpoint}.json"
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_seconds, connect=min(5.0, self.timeout_seconds)),
                transport=self._transport,
                follow_redirects=False,
            ) as client:
                response = await client.get(url, headers={"accept": "application/json", "x-api-key": api_key.strip()})
        except httpx.TimeoutException:
            raise SportradarAPIError("timeout", "Sportradar Odds Comparison coverage request timed out.") from None
        except httpx.RequestError:
            raise SportradarAPIError("network", "Could not reach Sportradar Odds Comparison coverage API.") from None
        status = response.status_code
        if status in {401, 403}:
            raise SportradarAPIError("authentication_or_entitlement", "Odds Comparison rejected the key or this product is not enabled.", status)
        if status == 404:
            raise SportradarAPIError("endpoint", "Odds Comparison competition coverage endpoint was not found.", status)
        if status == 429:
            raise SportradarAPIError("rate_limit", "Odds Comparison request quota/rate limit reached.", status)
        if status >= 500:
            raise SportradarAPIError("upstream", "Odds Comparison service returned a server error.", status)
        if status < 200 or status >= 300:
            raise SportradarAPIError("http", f"Odds Comparison returned HTTP {status}.", status)
        try:
            payload = response.json()
        except ValueError:
            raise SportradarAPIError("invalid_json", "Odds Comparison coverage feed returned invalid JSON.", status) from None
        if not isinstance(payload, dict) or not isinstance(payload.get("competitions"), list):
            raise SportradarAPIError("schema", "Odds Comparison coverage response did not contain a competitions list.", status)
        competitions = []
        for item in payload["competitions"]:
            if not isinstance(item, dict):
                continue
            category = item.get("category") if isinstance(item.get("category"), dict) else {}
            competitions.append({
                "id": item.get("id"),
                "name": item.get("name"),
                "gender": item.get("gender"),
                "country_code": category.get("country_code"),
                "markets": item.get("markets"),
            })
        return {
            "status": "accessible",
            "provider": "sportradar_odds_comparison",
            "sport_id": sport_id,
            "generated_at": payload.get("generated_at"),
            "competition_count": len(competitions),
            "competitions": competitions,
            "coverage_semantics": "markets=true means competition-level prematch package coverage; individual events may still have no markets",
        }

    async def fetch_prematch_daily_schedules(
        self,
        date: str,
        sport_id: str = "sr:sport:1",
        limit: int = 50,
        start: int = 0,
    ) -> dict[str, Any]:
        """Read a bounded UTC daily slate of events that actually have prematch odds.

        This discovery feed is deliberately separate from the Soccer v4 fixture
        catalog. Its event IDs must be matched exactly before requesting a market
        board; team-name similarity alone is not sufficient for an odds join.
        """
        if (
            not isinstance(sport_id, str)
            or not sport_id.startswith("sr:sport:")
            or not sport_id.removeprefix("sr:sport:").isdigit()
        ):
            raise ValueError("Invalid Sportradar sport ID.")
        if not isinstance(date, str):
            raise ValueError("Date must use YYYY-MM-DD format.")
        try:
            parsed_date = datetime.strptime(date, "%Y-%m-%d").date()
        except ValueError:
            raise ValueError("Date must use YYYY-MM-DD format.") from None
        if parsed_date.isoformat() != date:
            raise ValueError("Date must use YYYY-MM-DD format.")
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 50:
            raise ValueError("Daily schedule limit must be between 1 and 50.")
        if not isinstance(start, int) or isinstance(start, bool) or start < 0:
            raise ValueError("Daily schedule start offset cannot be negative.")

        api_key = getattr(settings, "sportradar_odds_api_key", None) or self._api_key
        if not api_key or not api_key.strip():
            raise ProviderNotConfigured("SPORTRADAR_ODDS_API_KEY or SPORTRADAR_API_KEY is not configured.")
        endpoint = f"sports/{sport_id}/schedules/{date}/schedules"
        await self._reserve_quota(f"oddscomparison-prematch/{endpoint}")
        url = f"https://api.sportradar.com/oddscomparison-prematch/{self.access_level}/v2/en/{endpoint}.json"
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_seconds, connect=min(5.0, self.timeout_seconds)),
                transport=self._transport,
                follow_redirects=False,
            ) as client:
                response = await client.get(
                    url,
                    headers={"accept": "application/json", "x-api-key": api_key.strip()},
                    params={"start": start, "limit": limit},
                )
        except httpx.TimeoutException:
            raise SportradarAPIError("timeout", "Sportradar Odds Comparison daily schedule request timed out.") from None
        except httpx.RequestError:
            raise SportradarAPIError("network", "Could not reach Sportradar Odds Comparison daily schedule API.") from None

        status = response.status_code
        if status in {401, 403}:
            raise SportradarAPIError("authentication_or_entitlement", "Odds Comparison rejected the key or this product is not enabled.", status)
        if status == 404:
            raise SportradarAPIError("endpoint", "Odds Comparison daily schedules endpoint was not found.", status)
        if status == 429:
            raise SportradarAPIError("rate_limit", "Odds Comparison request quota/rate limit reached.", status)
        if status >= 500:
            raise SportradarAPIError("upstream", "Odds Comparison service returned a server error.", status)
        if status < 200 or status >= 300:
            raise SportradarAPIError("http", f"Odds Comparison returned HTTP {status}.", status)
        try:
            payload = response.json()
        except ValueError:
            raise SportradarAPIError("invalid_json", "Odds Comparison daily schedules feed returned invalid JSON.", status) from None
        if not isinstance(payload, dict) or not isinstance(payload.get("schedules"), list):
            raise SportradarAPIError("schema", "Odds Comparison daily schedules response did not contain a schedules list.", status)

        events = []
        for item in payload["schedules"]:
            if not isinstance(item, dict):
                continue
            event = item.get("sport_event") if isinstance(item.get("sport_event"), dict) else {}
            event_id = event.get("id")
            if not isinstance(event_id, str) or not event_id.startswith("sr:sport_event:") or not event_id.removeprefix("sr:sport_event:").isdigit():
                continue
            competitors = event.get("competitors") if isinstance(event.get("competitors"), list) else []
            teams = []
            for competitor in competitors:
                if not isinstance(competitor, dict):
                    continue
                teams.append({
                    "id": competitor.get("id"),
                    "name": competitor.get("name"),
                    "qualifier": competitor.get("qualifier"),
                    "country_code": competitor.get("country_code"),
                    "gender": competitor.get("gender"),
                    "age_group": competitor.get("age_group"),
                })
            context = event.get("sport_event_context") if isinstance(event.get("sport_event_context"), dict) else {}
            competition = context.get("competition") if isinstance(context.get("competition"), dict) else {}
            events.append({
                "sport_event_id": event_id,
                "start_time": event.get("start_time"),
                "start_time_confirmed": event.get("start_time_confirmed"),
                "status": event.get("status"),
                "competition_id": competition.get("id"),
                "competition_name": competition.get("name"),
                "competitors": teams,
            })

        return {
            "status": "accessible",
            "provider": "sportradar_odds_comparison",
            "sport_id": sport_id,
            "date_utc": date,
            "date_window_note": "The feed may include events on the queried UTC date and the following date.",
            "start": start,
            "limit": limit,
            "generated_at": payload.get("generated_at"),
            "returned_event_count": len(events),
            "events": events,
            "pagination": {"next_start": start + len(payload["schedules"]) if len(payload["schedules"]) == limit else None},
            "join_policy": "Exact sport_event_id match required; team-name-only matching is not accepted.",
        }

    async def fetch_prematch_odds(self, sport_event_id: str) -> dict[str, Any]:
        """Read Odds Comparison Prematch v2; this product may be unlicensed on a Soccer key."""
        if not isinstance(sport_event_id, str) or not sport_event_id.startswith("sr:sport_event:") or not sport_event_id.removeprefix("sr:sport_event:").isdigit():
            raise ValueError("Invalid Sportradar sport event ID.")
        api_key = getattr(settings, "sportradar_odds_api_key", None) or self._api_key
        if not api_key or not api_key.strip():
            raise ProviderNotConfigured("SPORTRADAR_ODDS_API_KEY or SPORTRADAR_API_KEY is not configured.")
        await self._reserve_quota(f"oddscomparison-prematch/{sport_event_id}/sport_event_markets")
        url = f"https://api.sportradar.com/oddscomparison-prematch/{self.access_level}/v2/en/sport_events/{sport_event_id}/sport_event_markets.json"
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_seconds, connect=min(5.0, self.timeout_seconds)),
                transport=self._transport,
                follow_redirects=False,
            ) as client:
                response = await client.get(url, headers={"accept": "application/json", "x-api-key": api_key.strip()})
        except httpx.TimeoutException:
            raise SportradarAPIError("timeout", "Sportradar Odds Comparison request timed out.") from None
        except httpx.RequestError:
            raise SportradarAPIError("network", "Could not reach Sportradar Odds Comparison API.") from None
        status = response.status_code
        if status in {401, 403}:
            raise SportradarAPIError("authentication_or_entitlement", "Odds Comparison rejected the key or this product is not enabled.", status)
        if status == 404:
            raise SportradarAPIError("endpoint", "Odds Comparison event markets endpoint was not found.", status)
        if status == 429:
            raise SportradarAPIError("rate_limit", "Odds Comparison request quota/rate limit reached.", status)
        if status >= 500:
            raise SportradarAPIError("upstream", "Odds Comparison service returned a server error.", status)
        if status < 200 or status >= 300:
            raise SportradarAPIError("http", f"Odds Comparison returned HTTP {status}.", status)
        try:
            payload = response.json()
        except ValueError:
            raise SportradarAPIError("invalid_json", "Odds Comparison returned invalid JSON.", status) from None
        if not isinstance(payload, dict):
            raise SportradarAPIError("schema", "Odds Comparison response was not a JSON object.", status)
        # Providers may return a successful event response without market coverage,
        # or place market arrays under a different envelope. Preserve the complete
        # response so a no-market event is not misreported as an auth/schema failure.
        markets = payload.get("markets")
        if not isinstance(markets, list):
            markets = payload.get("sport_event_markets")
        if not isinstance(markets, list) and isinstance(payload.get("data"), dict):
            markets = payload["data"].get("markets")
        market_list = markets if isinstance(markets, list) else []
        return {
            "status": "accessible",
            "provider": "sportradar_odds_comparison",
            "sport_event_id": sport_event_id,
            "generated_at": payload.get("generated_at"),
            "market_status": "available" if isinstance(markets, list) else "no_markets_field",
            "market_count": len(market_list),
            "markets": market_list,
            "odds_consensus_1x2": _summarize_prematch_1x2(market_list),
            "odds_consensus_markets": _summarize_prematch_markets(market_list),
            "sport_event": payload.get("sport_event"),
            "response_keys": sorted(payload.keys()),
            "raw_response": payload,
        }

    async def fetch_event_extended_summary(self, sport_event_id: str) -> dict[str, Any]:
        """Retrieve extended match/team/player statistics when the event is covered."""
        if not isinstance(sport_event_id, str) or not sport_event_id.startswith("sr:sport_event:") or not sport_event_id.removeprefix("sr:sport_event:").isdigit():
            raise ValueError("Invalid Sportradar sport event ID.")
        api_key = getattr(settings, "sportradar_extended_api_key", None) or self._api_key
        return await self._get_json(
            f"sport_events/{sport_event_id}/extended_summary",
            api_family="soccer-extended",
            api_key=api_key,
        )

    async def fetch_match_data(self, sport_event_id: str) -> dict[str, Any]:
        """Fetch event summary and lineup feeds independently.

        Missing or restricted feeds remain unavailable, never verified empty data.
        This does not claim to provide injuries, odds, or confirmed lineups.
        """
        if (
            not isinstance(sport_event_id, str)
            or not sport_event_id.startswith("sr:sport_event:")
            or not sport_event_id.removeprefix("sr:sport_event:").isdigit()
        ):
            raise ValueError("Invalid Sportradar sport event ID.")

        observed_at = datetime.now(timezone.utc).isoformat()
        feeds: dict[str, Any] = {}
        for name, endpoint in (
            ("summary", f"sport_events/{sport_event_id}/summary"),
            ("lineups", f"sport_events/{sport_event_id}/lineups"),
        ):
            try:
                payload = await self._get_json(endpoint)
                feeds[name] = {
                    "status": "accessible",
                    "generated_at": payload.get("generated_at"),
                    "data": payload,
                }
            except SportradarAPIError as exc:
                feeds[name] = {
                    "status": "unavailable",
                    "category": exc.category,
                    "upstream_status": exc.status_code,
                    "message": str(exc),
                }

        accessible = [name for name, value in feeds.items() if value["status"] == "accessible"]
        status = "complete" if len(accessible) == len(feeds) else "partial" if accessible else "unavailable"
        return {
            "status": status,
            "provider": "sportradar",
            "sport_event_id": sport_event_id,
            "observed_at": observed_at,
            "feeds": feeds,
            "verified_sections": ["fixture"] + accessible,
            "not_covered": ["recent_form", "team_statistics", "injuries", "odds"],
            "warning": "Feed accessibility alone does not establish full pre-match prediction readiness.",
        }
