from sqlalchemy.orm import Session
from app.models import Match, DataSnapshot

class QualityGateError(Exception):
    pass

def validate_prediction_prerequisites(db: Session, match: Match) -> None:
    if not match.is_adult_competition:
        raise QualityGateError("Youth competitions are excluded from the adult model.")
    if match.status.lower() not in {"scheduled", "not_started"}:
        raise QualityGateError("Prediction is blocked because the match is not upcoming.")
    snapshots = db.query(DataSnapshot).filter(DataSnapshot.match_id == match.id, DataSnapshot.source_status == "verified").count()
    if snapshots < 1:
        raise QualityGateError("No verified pre-match data snapshot exists.")
    raise QualityGateError("No validated league-specific model is registered.")
