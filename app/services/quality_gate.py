from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.models import Match, DataSnapshot


class QualityGateError(Exception):
    pass


REQUIRED_BASELINE_SECTIONS = {"fixture", "recent_form", "team_statistics"}


def validate_prediction_prerequisites(db: Session, match: Match) -> None:
    if not match.is_adult_competition:
        raise QualityGateError("Youth competitions are excluded from the adult model.")
    if match.status.lower() not in {"scheduled", "not_started"}:
        raise QualityGateError("Prediction is blocked because the match is not upcoming.")

    snapshots = (
        db.query(DataSnapshot)
        .filter(
            DataSnapshot.match_id == match.id,
            DataSnapshot.source_status == "verified",
        )
        .order_by(DataSnapshot.captured_at.desc())
        .all()
    )
    if not snapshots:
        raise QualityGateError("No verified pre-match data snapshot exists.")

    # The current model is a limited historical 1X2 baseline. It may run
    # only when recent form and team statistics are derived from verified
    # same-league results. Missing squad/lineup data must be explicit, not
    # silently represented as confirmed.
    for snapshot in snapshots:
        payload = snapshot.payload if isinstance(snapshot.payload, dict) else {}
        if payload.get("snapshot_scope") != "pre_match_baseline":
            continue
        sections = set(payload.get("verified_sections") or [])
        if not REQUIRED_BASELINE_SECTIONS.issubset(sections):
            continue
        if payload.get("prediction_scope") != "limited_1x2_historical_baseline":
            continue
        squad = payload.get("squad_status")
        lineup = payload.get("lineup_status")
        if not isinstance(squad, dict) or not squad.get("status"):
            continue
        if not isinstance(lineup, dict) or not lineup.get("status"):
            continue
        observed = payload.get("observed_at")
        try:
            observed_at = datetime.fromisoformat(str(observed).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            continue
        if observed_at.tzinfo is None or observed_at.utcoffset() is None:
            continue
        age_seconds = (datetime.now(timezone.utc) - observed_at.astimezone(timezone.utc)).total_seconds()
        if age_seconds < 0 or age_seconds > 6 * 60 * 60:
            continue
        return

    raise QualityGateError(
        "Prediction blocked: a fresh limited 1X2 baseline with verified fixture, recent_form "
        "and team_statistics plus explicit squad/lineup availability states is required. "
        "This baseline does not provide confirmed injuries, lineups or odds."
    )
