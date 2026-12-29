"""Build a transparent limited-1X2 snapshot from verified fixture and history evidence."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from sqlalchemy import select
from app.database import SessionLocal
from app.models import Match, DataSnapshot
from app.models_history import HistoricalMatchRecord

ACCEPTED_EVIDENCE = {"official_confirmed", "user_screenshot_confirmed", "independently_cross_checked"}


def _team_key(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (value or "").casefold())


def build_recent_baseline_snapshots(league_key: str) -> dict:
    now = datetime.now(timezone.utc)
    created = 0
    skipped = 0
    with SessionLocal() as db:
        fixtures = db.scalars(select(Match).where(
            Match.league_key == league_key,
            Match.is_adult_competition.is_(True),
            Match.status.in_(["scheduled", "not_started"]),
            Match.kickoff_utc > now,
        )).all()
        # Project only the columns needed for form; loading raw provider JSON
        # for the full Championship archive needlessly bloats worker/API memory.
        history = db.execute(select(
            HistoricalMatchRecord.kickoff_utc,
            HistoricalMatchRecord.home_team,
            HistoricalMatchRecord.away_team,
            HistoricalMatchRecord.home_score,
            HistoricalMatchRecord.away_score,
            HistoricalMatchRecord.source,
            HistoricalMatchRecord.evidence_status,
            HistoricalMatchRecord.provider_match_id,
        ).where(
            HistoricalMatchRecord.league_key == league_key,
            HistoricalMatchRecord.validation_status == "accepted",
            HistoricalMatchRecord.evidence_status.in_(ACCEPTED_EVIDENCE),
            HistoricalMatchRecord.match_status.in_(["closed", "ended", "finished"]),
            HistoricalMatchRecord.home_score.is_not(None),
            HistoricalMatchRecord.away_score.is_not(None),
        ).order_by(HistoricalMatchRecord.kickoff_utc.desc())).all()

        for fixture in fixtures:
            home_key, away_key = _team_key(fixture.home_team), _team_key(fixture.away_team)
            if not home_key or not away_key or home_key == away_key:
                skipped += 1
                continue
            kickoff = fixture.kickoff_utc
            if kickoff.tzinfo is None:
                kickoff = kickoff.replace(tzinfo=timezone.utc)
            fixture_evidence = db.scalars(select(DataSnapshot).where(
                DataSnapshot.match_id == fixture.id,
                DataSnapshot.source == "public_multi_source_crawler",
                DataSnapshot.source_status == "cross_checked",
            ).order_by(DataSnapshot.captured_at.desc()).limit(3)).all()
            fixture_snapshot = next((s for s in fixture_evidence
                if (s.payload or {}).get("kickoff_verification") in {
                    "multi_source", "multi_source_within_5m_tolerance"
                }), None)
            if fixture_snapshot is None:
                skipped += 1
                continue

            def recent_for(team_key: str) -> list:
                rows = []
                for row in history:
                    row_kickoff, home_name, away_name, home_score, away_score, source, evidence_status, provider_match_id = row
                    if row_kickoff is None:
                        continue
                    if row_kickoff.tzinfo is None:
                        row_kickoff = row_kickoff.replace(tzinfo=timezone.utc)
                    if row_kickoff >= kickoff:
                        continue
                    h, a = _team_key(home_name), _team_key(away_name)
                    if h == team_key or a == team_key:
                        rows.append(({
                            "kickoff_utc": row_kickoff, "home_score": home_score, "away_score": away_score,
                            "source": source, "evidence_status": evidence_status,
                            "provider_match_id": provider_match_id,
                        }, h == team_key))
                        if len(rows) == 5:
                            break
                return rows

            home_rows, away_rows = recent_for(home_key), recent_for(away_key)
            if len(home_rows) < 3 or len(away_rows) < 3:
                skipped += 1
                continue

            def summarize(rows):
                form, gf, ga, evidence = [], 0, 0, []
                for row, is_home in rows:
                    scored = row["home_score"] if is_home else row["away_score"]
                    conceded = row["away_score"] if is_home else row["home_score"]
                    gf += scored
                    ga += conceded
                    outcome = "W" if scored > conceded else "D" if scored == conceded else "L"
                    form.append({"result": outcome, "goals_for": scored, "goals_against": conceded,
                                 "kickoff_utc": row["kickoff_utc"].isoformat(), "source": row["source"],
                                 "evidence_status": row["evidence_status"]})
                    evidence.append(row["provider_match_id"])
                n = len(rows)
                return {"matches": n, "form": form, "goals_for_avg": round(gf/n, 3),
                        "goals_against_avg": round(ga/n, 3), "record_ids": evidence}

            availability = db.scalar(select(DataSnapshot).where(
                DataSnapshot.match_id == fixture.id,
                DataSnapshot.source == "ESPN public availability crawler",
            ).order_by(DataSnapshot.captured_at.desc()).limit(1))
            availability_payload = availability.payload if availability and isinstance(availability.payload, dict) else {}
            injury_sources = availability_payload.get("injuries") if isinstance(availability_payload.get("injuries"), dict) else {}
            injury_reported = any(item.get("status") == "third_party_reported" for item in injury_sources.values() if isinstance(item, dict))
            espn_lineup = availability_payload.get("lineup_status") if isinstance(availability_payload.get("lineup_status"), dict) else {}
            squad_state = {
                "status": "third_party_reported" if injury_reported else "not_covered",
                "confirmed": False,
                "source": "ESPN public soccer API" if availability else None,
                "detail": "Third-party injury report observed; not an official club/league confirmation." if injury_reported else "No accessible third-party injury report for this fixture.",
            }
            lineup_state = {
                "status": espn_lineup.get("status", "not_confirmed"),
                "confirmed": False,
                "source": "ESPN public soccer API" if availability else None,
                "detail": espn_lineup.get("detail", "Official starting lineup not confirmed."),
            }
            payload = {
                "snapshot_scope": "pre_match_baseline",
                "prediction_scope": "limited_1x2_historical_baseline",
                "observed_at": now.isoformat(),
                "verified_sections": ["fixture", "recent_form", "team_statistics"],
                "fixture": {
                    "match_id": fixture.id, "provider_match_id": fixture.provider_match_id,
                    "home_team": fixture.home_team, "away_team": fixture.away_team,
                    "kickoff_utc": kickoff.isoformat(),
                    "kickoff_verification": (fixture_snapshot.payload or {}).get("kickoff_verification"),
                    "corroborating_sources": (fixture_snapshot.payload or {}).get("corroborating_sources", []),
                    "kickoff_sources": (fixture_snapshot.payload or {}).get("kickoff_sources", []),
                },
                "recent_form": {"home": summarize(home_rows), "away": summarize(away_rows)},
                "team_statistics": {
                    "home": summarize(home_rows), "away": summarize(away_rows),
                    "calculation": "same-league accepted historical results only; last five available, minimum three",
                },
                # These are explicit availability states, never fabricated confirmations.
                "squad_status": squad_state,
                "lineup_status": lineup_state,
                "availability_snapshot_id": availability.id if availability else None,
                "data_limitations": ["injuries_and_suspensions_not_verified", "official_lineups_not_confirmed",
                                     "no_claim_of_full_squad_adjusted_prediction"],
                "historical_evidence_policy": "accepted same-league adult men's records only",
            }
            existing = db.scalar(select(DataSnapshot).where(
                DataSnapshot.match_id == fixture.id,
                DataSnapshot.source == "derived_verified_pre_match_baseline",
            ).order_by(DataSnapshot.captured_at.desc()).limit(1))
            if existing is None:
                existing = DataSnapshot(match_id=fixture.id, source="derived_verified_pre_match_baseline")
                db.add(existing)
            existing.source_status = "verified"
            existing.captured_at = now
            existing.payload = payload
            existing.notes = ("Limited 1X2 baseline derived from independently cross-checked fixture identity "
                              "and accepted same-league historical results. Squad/lineup availability is explicitly unconfirmed.")
            created += 1
        db.commit()
    return {"league_key": league_key, "baseline_snapshots_created": created, "baseline_snapshots_skipped": skipped}
