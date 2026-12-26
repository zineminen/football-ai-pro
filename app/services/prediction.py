from sqlalchemy.orm import Session
from app.models import Match, ModelRun, utcnow
from app.services.quality_gate import validate_prediction_prerequisites, QualityGateError

def run_prediction(db: Session, match: Match) -> dict:
    run = ModelRun(match_id=match.id, status="blocked", reason="Prediction not executed.")
    db.add(run)
    db.flush()
    try:
        validate_prediction_prerequisites(db, match)
        raise QualityGateError("No real inference engine is installed.")
    except QualityGateError as exc:
        run.status = "blocked"
        run.reason = str(exc)
        run.completed_at = utcnow()
        db.commit()
        return {"run_id": run.id, "status": "blocked", "reason": run.reason}
