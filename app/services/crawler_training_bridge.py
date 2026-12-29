"""Strict bridge from enriched crawler quarantine into league-local training history.

Only completed adult men's fixtures with independently corroborated identity and
scores, timezone-aware kickoff, and at least two usable pre-match/technical
feature families are promoted. Post-match observations are retained as lagged
history inputs, never as same-match pre-match features.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select

from app.database import SessionLocal
from app.leagues import get_league
from app.models_history import HistoricalMatchRecord


COMPLETED = {"finished", "closed", "ended"}


def _present(value: Any) -> bool:
    return value not in (None, "", [], {})


def _aware(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def _score_pair(value: Any) -> tuple[int, int] | None:
    if not isinstance(value, dict):
        return None
    home = value.get("home_score", value.get("home"))
    away = value.get("away_score", value.get("away"))
    if (isinstance(home, bool) or isinstance(away, bool)
            or not isinstance(home, (int, float)) or not isinstance(away, (int, float))
            or int(home) != home or int(away) != away or home < 0 or away < 0):
        return None
    return int(home), int(away)


def _stats_family(stats: Any) -> bool:
    if not isinstance(stats, dict):
        return False
    # Public adapters normalize team statistics as metric -> {home, away}.
    # Accept the alternate side -> metric shape as well, but require both sides.
    for metric, aliases in (("xg", ("xg", "expected_goals")), ("shots", ("shots", "total_shots"))):
        values = next((stats.get(name) for name in aliases if isinstance(stats.get(name), dict)), None)
        if isinstance(values, dict) and _present(values.get("home")) and _present(values.get("away")):
            continue
        home = stats.get("home") or stats.get("home_team") or {}
        away = stats.get("away") or stats.get("away_team") or {}
        if not (isinstance(home, dict) and isinstance(away, dict)
                and any(_present(home.get(name)) for name in aliases)
                and any(_present(away.get(name)) for name in aliases)):
            return False
    return True


def _verified_odds_family(payload: dict[str, Any], kickoff: datetime) -> bool:
    quotes = payload.get("_odds_quotes") or []
    for quote in quotes:
        if not isinstance(quote, dict):
            continue
        raw = quote.get("raw") if isinstance(quote.get("raw"), dict) else {}
        timestamp = _aware(
            quote.get("source_quote_timestamp")
            or raw.get("source_quote_timestamp")
            or raw.get("source_opening_timestamp")
        )
        if timestamp is not None and timestamp < kickoff and isinstance(quote.get("decimal_odds"), dict):
            return True
    return False


def promote_completed_crawler_history(league_key: str) -> dict[str, int]:
    """Promote only complete, cross-checked historical fixtures; preserve all evidence."""
    key = league_key.upper()
    league = get_league(key)
    if not league or not league.get("dataset"):
        return {"history_promoted": 0, "history_skipped_quality": 0, "history_skipped_identity": 0}
    from app.services.web_crawler import CrawlerRecord, _identity_team, YOUTH_MARKERS

    promoted = skipped_quality = skipped_identity = 0
    now = datetime.now(timezone.utc)
    with SessionLocal() as db:
        rows = db.scalars(
            select(CrawlerRecord).where(
                CrawlerRecord.league_key == key,
                CrawlerRecord.status == "quarantined",
                CrawlerRecord.canonical_match_key.is_not(None),
            ).order_by(CrawlerRecord.id.asc())
        ).all()
        for crawler in rows:
            payload = dict(crawler.payload or {})
            if payload.get("historical_only") is True or payload.get("is_adult_competition") is not True:
                continue
            if str(payload.get("match_status") or "").lower() not in COMPLETED:
                continue
            if YOUTH_MARKERS.search(" ".join(str(payload.get(k) or "") for k in ("competition", "home_team", "away_team"))):
                continue
            home, away = str(payload.get("home_team") or "").strip(), str(payload.get("away_team") or "").strip()
            home_id, away_id = _identity_team(home, key), _identity_team(away, key)
            kickoff = _aware(payload.get("kickoff_utc"))
            label = payload.get("result_label") if isinstance(payload.get("result_label"), dict) else {}
            score = _score_pair(label)
            if not (home_id and away_id and home_id != away_id and kickoff and score):
                skipped_identity += 1
                continue

            observations = [
                item for item in (payload.get("_source_observations") or [])
                if isinstance(item, dict) and item.get("source")
            ]
            independent = {}
            for observation in observations:
                source = str(observation.get("source"))
                values = observation.get("data_values") or {}
                source_score = _score_pair(values.get("result_label")) if isinstance(values, dict) else None
                if source_score is not None:
                    independent[source] = source_score
            if len(independent) < 2 or len(set(independent.values())) != 1 or next(iter(independent.values())) != score:
                skipped_identity += 1
                continue
            conflicts = payload.get("_field_conflicts") or []
            if any(isinstance(item, dict) and item.get("field") in {
                "home_team", "away_team", "kickoff_utc", "result_label"
            } for item in conflicts):
                skipped_identity += 1
                continue

            stats = payload.get("postmatch_team_stats")
            player_stats = payload.get("postmatch_player_stats")
            feature_families = {
                "team_xg_and_shots": _stats_family(stats),
                "verified_pre_match_odds": _verified_odds_family(payload, kickoff),
                "player_match_stats": isinstance(player_stats, list) and len(player_stats) >= 10,
            }
            if sum(feature_families.values()) < 2 or not feature_families["team_xg_and_shots"]:
                skipped_quality += 1
                continue

            canonical = str(crawler.canonical_match_key or "")
            provider_id = "crawler:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:56]
            existing = db.scalar(select(HistoricalMatchRecord).where(
                HistoricalMatchRecord.league_key == key,
                HistoricalMatchRecord.provider_match_id == provider_id,
            ))
            source_names = sorted(independent)
            raw = {
                "canonical_match_key": canonical,
                "crawler_record_id": crawler.id,
                "source_names": source_names,
                "source_observations": observations,
                "source_urls": sorted({str(item.get("source_url")) for item in observations if item.get("source_url")}),
                "postmatch_team_stats": stats,
                "postmatch_player_stats": player_stats,
                "event_timeline": payload.get("event_timeline") or payload.get("goal_events"),
                "shot_map": payload.get("shot_map"),
                "pre_match_odds_quotes": [
                    quote for quote in (payload.get("_odds_quotes") or [])
                    if isinstance(quote, dict) and _verified_odds_family({"_odds_quotes": [quote]}, kickoff)
                ],
                "pre_match_lineup": {
                    field: payload.get(field) for field in (
                        "lineup_confirmed", "lineup_published_at", "formation",
                        "starting_xi", "substitutes", "absent_players",
                        "injury_suspension_list", "expected_starting_xi",
                    ) if _present(payload.get(field))
                },
                "feature_quality": feature_families,
                "feature_timing_policy": "postmatch_stats_are_lagged_until_a_later_fixture; never same_match_pre_match_inputs",
            }
            record_values = {
                "dataset_key": league["dataset"],
                "kickoff_utc": kickoff,
                "home_team_id": home_id,
                "home_team": home,
                "away_team_id": away_id,
                "away_team": away,
                "home_score": score[0],
                "away_score": score[1],
                "match_status": str(payload.get("match_status")).lower(),
                "source": "public_crawler_multi_source",
                "evidence_status": "independently_cross_checked",
                "validation_status": "accepted",
                "quarantine_reasons": [],
                "record_fingerprint": hashlib.sha256(
                    (canonical + "|" + str(score[0]) + "|" + str(score[1])).encode("utf-8")
                ).hexdigest(),
                "raw_record": raw,
                "observed_at": now,
            }
            if existing is None:
                db.add(HistoricalMatchRecord(
                    league_key=key, provider_match_id=provider_id, **record_values
                ))
            else:
                # Enrichment is monotonic: merge new source evidence without
                # overwriting an already accepted result or replacing richer data.
                existing.raw_record = {**(existing.raw_record or {}), **raw}
                existing.evidence_status = "independently_cross_checked"
                existing.validation_status = "accepted"
                existing.quarantine_reasons = []
                existing.observed_at = now
            crawler.status = "training_promoted"
            crawler.reviewed_at = now
            crawler.review_note = "Promoted after multi-source score verification and match-level feature quality gate."
            promoted += 1
        db.commit()
    return {
        "history_promoted": promoted,
        "history_skipped_quality": skipped_quality,
        "history_skipped_identity": skipped_identity,
    }
