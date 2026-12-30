"""Public ESPN availability fallback for target adult men's leagues.

ESPN observations remain third-party evidence; this module never upgrades them to
official/confirmed lineups or injury status. Missing fields remain missing.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone, timedelta
from typing import Any

import httpx
from sqlalchemy import select

from app.database import SessionLocal
from app.models import Match, DataSnapshot

ESPN_SLUGS = {
    "EPL": "eng.1", "EFL_CHAMPIONSHIP": "eng.2", "LALIGA": "esp.1",
    "SERIE_A": "ita.1", "BUNDESLIGA": "ger.1", "LIGUE_1": "fra.1",
    "J_LEAGUE": "jpn.1", "A_LEAGUE_MEN": "aus.1",
}


def _norm(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").casefold())


def _contains_lineup_data(value: Any) -> bool:
    lineup_keys = {"lineups", "startingxi", "starting_xi", "starters", "startingplayers"}
    if isinstance(value, dict):
        for key, item in value.items():
            if re.sub(r"[^a-z0-9]", "", str(key).casefold()) in lineup_keys and item:
                return True
            if _contains_lineup_data(item):
                return True
    elif isinstance(value, list):
        return any(_contains_lineup_data(item) for item in value)
    return False


def _events_by_match(scoreboard: dict, fixtures: list[Match]) -> dict[int, dict]:
    events = scoreboard.get("events") if isinstance(scoreboard.get("events"), list) else []
    result = {}
    for fixture in fixtures:
        home_key, away_key = _norm(fixture.home_team), _norm(fixture.away_team)
        for event in events:
            competitors = (event.get("competitions") or [{}])[0].get("competitors") or []
            home = next((x for x in competitors if x.get("homeAway") == "home"), None)
            away = next((x for x in competitors if x.get("homeAway") == "away"), None)
            if not home or not away:
                continue
            home_name = (home.get("team") or {}).get("displayName") or (home.get("team") or {}).get("name")
            away_name = (away.get("team") or {}).get("displayName") or (away.get("team") or {}).get("name")
            if _norm(home_name) != home_key or _norm(away_name) != away_key:
                continue
            try:
                event_time = datetime.fromisoformat(str(event.get("date")).replace("Z", "+00:00"))
                kickoff = fixture.kickoff_utc
                if kickoff.tzinfo is None:
                    kickoff = kickoff.replace(tzinfo=timezone.utc)
                if abs((event_time - kickoff).total_seconds()) > 6 * 60 * 60:
                    continue
            except (TypeError, ValueError):
                continue
            result[fixture.id] = {
                "event_id": str(event.get("id")),
                "event_time": event_time.astimezone(timezone.utc).isoformat(),
                "home_team_id": str((home.get("team") or {}).get("id") or ""),
                "away_team_id": str((away.get("team") or {}).get("id") or ""),
                "home_team_name": home_name, "away_team_name": away_name,
            }
            break
    return result


async def collect_espn_availability(league_key: str) -> dict:
    key = league_key.upper()
    slug = ESPN_SLUGS.get(key)
    if not slug:
        return {"status": "unsupported_league", "league_key": key, "matches_checked": 0}
    now = datetime.now(timezone.utc)
    with SessionLocal() as db:
        fixtures = db.scalars(select(Match).where(
            Match.league_key == key,
            Match.is_adult_competition.is_(True),
            Match.status.in_(["scheduled", "not_started"]),
            Match.kickoff_utc > now,
            Match.kickoff_utc <= now + timedelta(days=10),
        ).order_by(Match.kickoff_utc).limit(40)).all()
        fixture_ids = [m.id for m in fixtures]
        fresh_ids = set()
        if fixture_ids:
            previous = db.scalars(select(DataSnapshot).where(
                DataSnapshot.match_id.in_(fixture_ids),
                DataSnapshot.source == "ESPN public availability crawler",
            ).order_by(DataSnapshot.captured_at.desc())).all()
            for snap in previous:
                if snap.match_id in fresh_ids:
                    continue
                age = (now - (snap.captured_at.replace(tzinfo=timezone.utc)
                              if snap.captured_at.tzinfo is None else snap.captured_at)).total_seconds()
                if 0 <= age < 30 * 60:
                    fresh_ids.add(snap.match_id)
        fixtures = [m for m in fixtures if m.id not in fresh_ids]
        if not fixtures:
            return {"status": "fresh_or_no_upcoming_fixtures", "league_key": key,
                    "matches_checked": 0, "snapshots_stored": 0}

        day_groups: dict[str, list[Match]] = {}
        for fixture in fixtures:
            kickoff = fixture.kickoff_utc
            if kickoff.tzinfo is None:
                kickoff = kickoff.replace(tzinfo=timezone.utc)
            day_groups.setdefault(kickoff.strftime("%Y%m%d"), []).append(fixture)

        stored = matched_count = failures = 0
        async with httpx.AsyncClient(timeout=18, follow_redirects=False,
                                     headers={"User-Agent": "FootballAIPro-PublicAvailability/1.0",
                                              "Accept": "application/json"}) as client:
            for date_key, date_fixtures in day_groups.items():
                scoreboard_url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={date_key}"
                try:
                    response = await client.get(scoreboard_url)
                    response.raise_for_status()
                    scoreboard = response.json()
                    matches = _events_by_match(scoreboard if isinstance(scoreboard, dict) else {}, date_fixtures)
                except (httpx.HTTPError, ValueError):
                    failures += 1
                    continue

                for fixture in date_fixtures:
                    event = matches.get(fixture.id)
                    if not event or not event["event_id"] or not event["home_team_id"] or not event["away_team_id"]:
                        continue
                    matched_count += 1
                    injuries: dict[str, dict] = {}
                    for side in ("home", "away"):
                        team_id = event[f"{side}_team_id"]
                        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/teams/{team_id}/injuries"
                        try:
                            injury_response = await client.get(url)
                            if injury_response.status_code == 200:
                                body = injury_response.json()
                                injury_rows = body.get("injuries") if isinstance(body, dict) else None
                                injuries[side] = {
                                    "status": "third_party_reported",
                                    "team_id": team_id,
                                    "record_count": len(injury_rows) if isinstance(injury_rows, list) else None,
                                    "records": injury_rows if isinstance(injury_rows, list) else None,
                                    "source_url": url,
                                    "source_status": "http_200",
                                }
                            else:
                                injuries[side] = {"status": "unavailable", "team_id": team_id,
                                                  "http_status": injury_response.status_code, "source_url": url}
                        except httpx.HTTPError as exc:
                            injuries[side] = {"status": "unavailable", "team_id": team_id,
                                              "error": type(exc).__name__, "source_url": url}

                    summary_url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary?event={event['event_id']}"
                    summary_payload = None
                    summary_state = "unavailable"
                    try:
                        summary_response = await client.get(summary_url)
                        if summary_response.status_code == 200:
                            body = summary_response.json()
                            if isinstance(body, dict):
                                summary_payload = body
                                summary_state = "accessible"
                    except (httpx.HTTPError, ValueError):
                        pass

                    payload = {
                        "source": "ESPN public soccer API",
                        "source_type": "third_party_public",
                        "observed_at": now.isoformat(),
                        "fixture_match": event,
                        "injuries": injuries,
                        "lineup_status": {
                            "status": "third_party_reported" if _contains_lineup_data(summary_payload) else "not_confirmed",
                            "official_confirmation": False,
                            "detail": "ESPN third-party lineup fields are retained when present; this crawler does not label them official or confirmed.",
                            "summary_endpoint_status": summary_state,
                        },
                        "summary": summary_payload,
                        "limitations": ["third_party_source", "injury_report_may_be_incomplete",
                                         "no_official_lineup_confirmation_without_explicit_source_flag"],
                    }
                    # A successful injury response or summary is stored as accessible evidence,
                    # never promoted to verified/official status.
                    has_accessible = any(x.get("source_status") == "http_200" for x in injuries.values()) or summary_state == "accessible"
                    if not has_accessible:
                        failures += 1
                        continue
                    # Persist third-party injury/suspension observations on the
                    # canonical crawler fixture as well as the audit snapshot, so
                    # pre-match feature derivation can actually consume them.
                    injury_rows = []
                    for side in ("home", "away"):
                        side_report = injuries.get(side) or {}
                        for injury in side_report.get("records") or []:
                            if not isinstance(injury, dict):
                                continue
                            athlete = injury.get("athlete") or injury.get("player") or {}
                            athlete = athlete if isinstance(athlete, dict) else {}
                            injury_rows.append({
                                "side": side,
                                "player_id": str(athlete.get("id")) if athlete.get("id") is not None else None,
                                "player": athlete.get("displayName") or athlete.get("fullName") or injury.get("name"),
                                "status": injury.get("status") or injury.get("type") or injury.get("details"),
                                "source_status": "third_party_reported",
                                "source_url": side_report.get("source_url"),
                                "observed_at": now.isoformat(),
                            })
                    availability_report = {
                        "source_status": (
                            "third_party_reported"
                            if all((injuries.get(side) or {}).get("status") == "third_party_reported"
                                   for side in ("home", "away"))
                            else "partial_or_unavailable"
                        ),
                        "observed_at": now.isoformat(),
                        "teams": {
                            side: {
                                "status": (injuries.get(side) or {}).get("status", "unavailable"),
                                "record_count": (injuries.get(side) or {}).get("record_count"),
                                "records": [
                                    item for item in injury_rows if item.get("side") == side
                                ],
                                "source_url": (injuries.get(side) or {}).get("source_url"),
                            }
                            for side in ("home", "away")
                        },
                    }
                    if availability_report["source_status"] == "third_party_reported":
                        try:
                            from app.services.web_crawler import CrawlerRecord, canonical_match_key
                            identity_payload = {
                                "home_team": fixture.home_team,
                                "away_team": fixture.away_team,
                                "kickoff_utc": fixture.kickoff_utc.isoformat() if fixture.kickoff_utc else None,
                                "match_date": fixture.kickoff_utc.date().isoformat() if fixture.kickoff_utc else None,
                            }
                            canonical = canonical_match_key(key, identity_payload)
                            crawler_row = db.scalar(select(CrawlerRecord).where(
                                CrawlerRecord.league_key == key,
                                CrawlerRecord.canonical_match_key == canonical,
                            )) if canonical else None
                            if crawler_row is not None:
                                merged_payload = dict(crawler_row.payload or {})
                                merged_payload["injury_suspension_list"] = injury_rows
                                merged_payload["absent_players"] = injury_rows
                                merged_payload["availability_observed_at"] = now.isoformat()
                                merged_payload["availability_report"] = availability_report
                                observations = list(merged_payload.get("_source_observations") or [])
                                observations = [
                                    item for item in observations
                                    if not (isinstance(item, dict) and item.get("source") == "ESPN public availability crawler")
                                ]
                                observations.append({
                                    "source": "ESPN public availability crawler",
                                    "source_url": "https://site.api.espn.com/apis/site/v2/sports/soccer",
                                    "source_record_id": str(event["event_id"]),
                                    "observed_at": now.isoformat(),
                                    "data_categories": ["10_lineup"],
                                    "provided_fields": {"10_lineup": ["injury_suspension_list", "absent_players"]},
                                    "field_values": {
                                        "home_team": fixture.home_team, "away_team": fixture.away_team,
                                        "kickoff_utc": identity_payload["kickoff_utc"],
                                        "match_date": identity_payload["match_date"],
                                    },
                                    "data_values": {
                                        "injury_suspension_list": injury_rows,
                                        "availability_report": availability_report,
                                    },
                                    "provider": "espn", "domain": "site.api.espn.com",
                                })
                                merged_payload["_source_observations"] = observations
                                crawler_row.payload = merged_payload
                        except Exception:
                            # Keep the independently stored availability snapshot even
                            # if the optional crawler-record enrichment cannot be mapped.
                            pass
                    snapshot = DataSnapshot(
                        match_id=fixture.id,
                        source="ESPN public availability crawler",
                        source_status="accessible",
                        captured_at=now,
                        payload=payload,
                        notes="Public ESPN third-party availability and event summary. Not official confirmation; missing fields remain unconfirmed.",
                    )
                    db.add(snapshot)
                    stored += 1
            db.commit()
        return {"status": "completed", "league_key": key, "matches_checked": len(fixtures),
                "fixtures_matched": matched_count, "snapshots_stored": stored,
                "source_failures": failures, "source": "ESPN public soccer API"}
