from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.models import Match, DataSnapshot


class QualityGateError(Exception):
    pass


REQUIRED_VERIFIED_SECTIONS = {
    "fixture",
    "recent_form",
    "team_statistics",
    "squad_status",
    "lineup_status",
}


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

    # A verified fixture row proves only event identity and kickoff. It is not
    # sufficient evidence for a match forecast. Require an explicitly enriched
    # pre-match snapshot before allowing inference.
    for snapshot in snapshots:
        payload = snapshot.payload if isinstance(snapshot.payload, dict) else {}
        if payload.get("snapshot_scope") != "full_pre_match_data":
            continue
        sections = set(payload.get("verified_sections") or [])
        if not REQUIRED_VERIFIED_SECTIONS.issubset(sections):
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
        "Prediction blocked: the available verified snapshot confirms fixture identity only. "
        "A fresh full_pre_match_data snapshot with verified fixture, recent_form, "
        "team_statistics, squad_status and lineup_status sections is required."
    )
