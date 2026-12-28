"""Read-only Sportradar feed entitlement checks for teams and match detail."""
import re
import time
from typing import Any

from fastapi import APIRouter, HTTPException

from app.config import settings
from app.providers.base import ProviderNotConfigured
from app.providers.sportradar import SportradarAPIError, SportradarClient

router = APIRouter()
_last_feed_check_at = -1_000_000.0
FEED_CHECK_COOLDOWN_SECONDS = 60

TARGETS = {
    "EPL": {"name": "Premier League", "competition_id": "sr:competition:17", "season_id": "sr:season:140756"},
    "LALIGA": {"name": "LaLiga", "competition_id": "sr:competition:8", "season_id": "sr:season:142176"},
    "SERIE_A": {"name": "Serie A", "competition_id": "sr:competition:23", "season_id": "sr:season:140782"},
    "BUNDESLIGA": {"name": "Bundesliga", "competition_id": "sr:competition:35", "season_id": "sr:season:140768"},
    "LIGUE_1": {"name": "Ligue 1", "competition_id": "sr:competition:34", "season_id": "sr:season:140780"},
    "J_LEAGUE": {"name": "J1 League", "competition_id": "sr:competition:196", "season_id": "sr:season:142740"},
    "A_LEAGUE_MEN": {"name": "A-League Men", "competition_id": "sr:competition:136", "season_id": "sr:season:144174"},
    # Championship competition ID is stable; season catalog is refreshed dynamically.
    "EFL_CHAMPIONSHIP": {"name": "EFL Championship", "competition_id": "sr:competition:18", "season_id": "sr:season:118699"},
}


def _check_access() -> None:
    if not settings.sportradar_api_key:
        raise HTTPException(status_code=503, detail={
            "status": "not_configured",
            "message": "SPORTRADAR_API_KEY is not configured in Render.",
        })


def _take_cooldown() -> None:
    global _last_feed_check_at
    now = time.monotonic()
    remaining = FEED_CHECK_COOLDOWN_SECONDS - (now - _last_feed_check_at)
    if remaining > 0:
        raise HTTPException(status_code=429, detail={
            "status": "cooldown",
            "retry_after_seconds": int(remaining) + 1,
            "message": "Sportradar feed checks are limited to one upstream request per minute.",
        })
    _last_feed_check_at = now


def _raise_provider_error(exc: SportradarAPIError) -> None:
    code = 504 if exc.category == "timeout" else 429 if exc.category == "rate_limit" else 502
    raise HTTPException(status_code=code, detail={
        "status": "failed",
        "category": exc.category,
        "upstream_status": exc.status_code,
        "message": str(exc),
    }) from None


def _league_target(league_key: str) -> tuple[str, dict[str, str]]:
    key = league_key.upper()
    target = TARGETS.get(key)
    if target is None:
        raise HTTPException(status_code=400, detail={
            "status": "unsupported_league",
            "allowed_leagues": list(TARGETS),
        })
    return key, target


def _valid_urn(value: str, prefix: str) -> bool:
    return bool(re.fullmatch(re.escape(prefix) + r":\d+", value))


@router.get("/v1/providers/sportradar/teams-check/{league_key}")
async def teams_check(league_key: str):
    """Read the team directory for one of the seven configured adult leagues."""
    _check_access()
    key, target = _league_target(league_key)
    _take_cooldown()
    client = SportradarClient()
    try:
        payload = await client._get_json(f"seasons/{target['season_id']}/competitors")
        # Soccer v4 documents the response array as "season_competitors";
        # accept "competitors" as a compatibility fallback for older wrappers.
        rows = payload.get("season_competitors")
        if rows is None:
            rows = payload.get("competitors")
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise SportradarAPIError("schema", "Season competitors response was malformed.", 200)
        competitors = []
        for row in rows:
            item = row.get("competitor") if isinstance(row.get("competitor"), dict) else row
            competitors.append({
                "id": item.get("id"),
                "name": item.get("name"),
                "short_name": item.get("short_name"),
                "long_name": item.get("long_name"),
                "abbreviation": item.get("abbreviation"),
                "gender": item.get("gender"),
                "age_group": item.get("age_group"),
                "virtual": item.get("virtual"),
            })
        return {
            "status": "accessible",
            "provider": "sportradar",
            "access_level": client.access_level,
            "league_key": key,
            "season_id": target["season_id"],
            "competitor_count": len(competitors),
            "competitors": competitors,
            "generated_at": payload.get("generated_at"),
            "validation_scope": "season competitors feed only; this does not validate player rosters, injuries, lineups or match statistics",
        }
    except ProviderNotConfigured:
        raise HTTPException(status_code=503, detail={"status": "not_configured"}) from None
    except SportradarAPIError as exc:
        _raise_provider_error(exc)


@router.get("/v1/providers/sportradar/season-info-check/{league_key}")
async def season_info_check(league_key: str):
    """Read official season coverage flags before requesting optional detail feeds."""
    _check_access()
    key, target = _league_target(league_key)
    _take_cooldown()
    client = SportradarClient()
    try:
        payload = await client._get_json(f"seasons/{target['season_id']}/info")
        season = payload.get("season") if isinstance(payload.get("season"), dict) else {}
        coverage = payload.get("coverage")
        if coverage is None:
            coverage = season.get("coverage")
        return {
            "status": "accessible",
            "provider": "sportradar",
            "access_level": client.access_level,
            "league_key": key,
            "season_id": target["season_id"],
            "season_name": season.get("name"),
            "coverage": coverage,
            "top_level_fields": sorted(payload.keys()),
            "coverage_present": coverage is not None,
            "validation_scope": "season info and declared coverage only; coverage flags do not guarantee every event has every data point",
        }
    except ProviderNotConfigured:
        raise HTTPException(status_code=503, detail={"status": "not_configured"}) from None
    except SportradarAPIError as exc:
        _raise_provider_error(exc)


@router.get("/v1/providers/sportradar/team-profile-check/{competitor_id}")
async def team_profile_check(competitor_id: str):
    """Read one team's profile and roster using an exact Sportradar competitor URN."""
    _check_access()
    if not _valid_urn(competitor_id, "sr:competitor"):
        raise HTTPException(status_code=400, detail={"status": "invalid_competitor_id"})
    _take_cooldown()
    client = SportradarClient()
    try:
        payload = await client._get_json(f"competitors/{competitor_id}/profile")
        competitor = payload.get("competitor") if isinstance(payload.get("competitor"), dict) else {}
        players = payload.get("players")
        if not isinstance(players, list):
            players = competitor.get("players") if isinstance(competitor.get("players"), list) else []
        manager = payload.get("manager") if isinstance(payload.get("manager"), dict) else {}
        venue = payload.get("venue") if isinstance(payload.get("venue"), dict) else {}
        return {
            "status": "accessible",
            "provider": "sportradar",
            "access_level": client.access_level,
            "competitor_id": competitor_id,
            "competitor": {
                "id": competitor.get("id"),
                "name": competitor.get("name"),
                "gender": competitor.get("gender"),
                "country": competitor.get("country"),
            },
            "manager": {"id": manager.get("id"), "name": manager.get("name")},
            "venue": {"id": venue.get("id"), "name": venue.get("name")},
            "roster_count": len(players),
            "roster_sample": [
                {"id": p.get("id"), "name": p.get("name"), "type": p.get("type"),
                 "jersey_number": p.get("jersey_number")}
                for p in players[:8] if isinstance(p, dict)
            ],
            "generated_at": payload.get("generated_at"),
            "validation_scope": "one competitor profile; roster completeness and freshness depend on competition coverage",
        }
    except ProviderNotConfigured:
        raise HTTPException(status_code=503, detail={"status": "not_configured"}) from None
    except SportradarAPIError as exc:
        _raise_provider_error(exc)


@router.get("/v1/providers/sportradar/match-summary-check/{sport_event_id}")
async def match_summary_check(sport_event_id: str):
    """Read one match summary to verify match-level statistics entitlement."""
    _check_access()
    if not _valid_urn(sport_event_id, "sr:sport_event"):
        raise HTTPException(status_code=400, detail={"status": "invalid_sport_event_id"})
    _take_cooldown()
    client = SportradarClient()
    try:
        payload = await client._get_json(f"sport_events/{sport_event_id}/summary")
        event = payload.get("sport_event") if isinstance(payload.get("sport_event"), dict) else {}
        status = payload.get("sport_event_status") if isinstance(payload.get("sport_event_status"), dict) else {}
        statistics = payload.get("statistics")
        competitors = event.get("competitors") if isinstance(event.get("competitors"), list) else []
        return {
            "status": "accessible",
            "provider": "sportradar",
            "access_level": client.access_level,
            "sport_event_id": sport_event_id,
            "event": {
                "id": event.get("id"),
                "start_time": event.get("start_time"),
                "competitors": [
                    {"id": c.get("id"), "name": c.get("name"), "qualifier": c.get("qualifier")}
                    for c in competitors if isinstance(c, dict)
                ],
            },
            "match_status": status.get("status"),
            "statistics_present": statistics is not None,
            "statistics_top_level_fields": sorted(statistics.keys()) if isinstance(statistics, dict) else [],
            "top_level_fields": sorted(payload.keys()),
            "generated_at": payload.get("generated_at"),
            "validation_scope": "one sport event summary only; actual statistics depth depends on the event coverage level",
        }
    except ProviderNotConfigured:
        raise HTTPException(status_code=503, detail={"status": "not_configured"}) from None
    except SportradarAPIError as exc:
        _raise_provider_error(exc)


@router.get("/v1/providers/sportradar/match-lineups-check/{sport_event_id}")
async def match_lineups_check(sport_event_id: str):
    """Read one match lineup feed to verify lineup entitlement and returned structure."""
    _check_access()
    if not _valid_urn(sport_event_id, "sr:sport_event"):
        raise HTTPException(status_code=400, detail={"status": "invalid_sport_event_id"})
    _take_cooldown()
    client = SportradarClient()
    try:
        payload = await client._get_json(f"sport_events/{sport_event_id}/lineups")
        lineups = payload.get("lineups")
        if not isinstance(lineups, list):
            lineups = []
        team_rows = []
        player_count = 0
        for row in lineups:
            if not isinstance(row, dict):
                continue
            competitor = row.get("competitor") if isinstance(row.get("competitor"), dict) else {}
            players = row.get("players") if isinstance(row.get("players"), list) else []
            player_count += len(players)
            team_rows.append({
                "competitor_id": competitor.get("id"),
                "competitor_name": competitor.get("name"),
                "formation": row.get("formation"),
                "player_count": len(players),
                "starting_players": sum(1 for p in players if isinstance(p, dict) and p.get("starter") is True),
            })
        return {
            "status": "accessible",
            "provider": "sportradar",
            "access_level": client.access_level,
            "sport_event_id": sport_event_id,
            "lineup_team_count": len(team_rows),
            "player_count": player_count,
            "lineups": team_rows,
            "top_level_fields": sorted(payload.keys()),
            "generated_at": payload.get("generated_at"),
            "validation_scope": "one sport event lineup feed; an accessible empty lineup may mean lineups are not yet published or not included in event coverage",
        }
    except ProviderNotConfigured:
        raise HTTPException(status_code=503, detail={"status": "not_configured"}) from None
    except SportradarAPIError as exc:
        _raise_provider_error(exc)


@router.get("/v1/providers/sportradar/competition-catalog-audit")
async def competition_catalog_audit():
    """Discover exact adult men's competition IDs for all nine target leagues; never guess IDs."""
    _check_access()
    _take_cooldown()
    client = SportradarClient()
    try:
        competitions = await client.fetch_competitions()
        return {
            "status": "accessible",
            "provider": "sportradar",
            "access_level": client.access_level,
            **client.summarize_target_competitions(competitions),
            "catalog_generated_at": None,
            "next_step": "Use exact returned competition IDs with the season coverage audit; no ID is inferred from a league name.",
        }
    except ProviderNotConfigured:
        raise HTTPException(status_code=503, detail={"status": "not_configured"}) from None
    except SportradarAPIError as exc:
        _raise_provider_error(exc)


@router.get("/v1/providers/sportradar/competition-season-coverage/{competition_id}")
async def competition_season_coverage(competition_id: str):
    """Inspect latest available season and its declared coverage for an exact catalog ID."""
    _check_access()
    if not _valid_urn(competition_id, "sr:competition"):
        raise HTTPException(status_code=400, detail={"status": "invalid_competition_id"})
    _take_cooldown()
    client = SportradarClient()
    try:
        seasons_payload = await client.fetch_competition_seasons(competition_id)
        seasons = seasons_payload.get("seasons") or []
        if not seasons:
            return {
                "status": "no_seasons",
                "provider": "sportradar",
                "competition_id": competition_id,
                "season_count": 0,
                "coverage": None,
            }
        latest = sorted(
            seasons,
            key=lambda row: str(row.get("start_date") or row.get("year") or ""),
            reverse=True,
        )[0]
        season_id = latest.get("id")
        if not _valid_urn(season_id or "", "sr:season"):
            raise SportradarAPIError("schema", "Latest season did not contain a valid season ID.", 200)
        info = await client._get_json(f"seasons/{season_id}/info")
        season = info.get("season") if isinstance(info.get("season"), dict) else {}
        coverage = info.get("coverage") or season.get("coverage")
        return {
            "status": "accessible",
            "provider": "sportradar",
            "access_level": client.access_level,
            "competition_id": competition_id,
            "season_count": len(seasons),
            "latest_season": latest,
            "season_info_generated_at": info.get("generated_at"),
            "coverage": coverage,
            "coverage_present": coverage is not None,
            "coverage_interpretation": "Season-level declared coverage only. Event-level summary, lineups and timelines must still be checked per match.",
        }
    except ProviderNotConfigured:
        raise HTTPException(status_code=503, detail={"status": "not_configured"}) from None
    except SportradarAPIError as exc:
        _raise_provider_error(exc)


@router.get("/v1/providers/sportradar/odds-competition-catalog-audit")
async def odds_competition_catalog_audit():
    """Check Odds Comparison Prematch competition flags without assuming Soccer-key entitlement."""
    _check_access()
    _take_cooldown()
    client = SportradarClient()
    try:
        result = await client.fetch_prematch_competitions("sr:sport:1")
        return {
            **result,
            "validation_scope": "Odds Comparison Prematch competition catalog only; markets=true does not guarantee opening odds for every event.",
            "opening_odds_policy": "Capture the earliest timestamped quote observed before kickoff and retain all subsequent snapshots; do not label a first-seen quote as bookmaker opening price unless provider metadata confirms it.",
        }
    except ProviderNotConfigured:
        raise HTTPException(status_code=503, detail={"status": "not_configured"}) from None
    except SportradarAPIError as exc:
        _raise_provider_error(exc)
