from sqlalchemy.orm import Session

from app.models import Match, ModelRun, utcnow
from app.services.quality_gate import validate_prediction_prerequisites, QualityGateError
from app.services.league_model import predict_from_league_model, resolve_team_ids


def run_prediction(db: Session, match: Match) -> dict:
    run = ModelRun(
        match_id=match.id,
        status="blocked",
        reason="Prediction not executed.",
        model_version=None,
    )
    db.add(run)
    db.flush()
    try:
        validate_prediction_prerequisites(db, match)
        home_id, away_id = resolve_team_ids(db, match.league_key, match.home_team, match.away_team)
        if not home_id or not away_id:
            raise QualityGateError(
                "Team identity could not be resolved uniquely against verified historical provider records."
            )
        if home_id == away_id:
            raise QualityGateError("Home and away team IDs resolve to the same provider team.")
        result = predict_from_league_model(db, match.league_key, home_id, away_id, kickoff_utc=match.kickoff_utc)
        result_status = result.get("status")
        if result_status not in {"completed", "partial"}:
            raise QualityGateError(result.get("reason", "A trained league-specific model is unavailable."))
        if result_status == "partial":
            # Preserve actual model probabilities as research-only output while
            # keeping the draw-validation gate closed for formal recommendations.
            run.status = "partial"
            run.reason = (result.get("draw_validation") or {}).get(
                "reason", "Draw-specific chronological validation has not passed."
            )
        else:
            run.status = "completed"
            run.reason = "Completed using the trained league-isolated model and verified pre-match snapshot."
        run.model_version = result.get("model_version")
        run.result = result
        run.completed_at = utcnow()
        db.commit()
        return {"run_id": run.id, "league_key": match.league_key,
                "model_version": result.get("model_version"), **result}
    except QualityGateError as exc:
        run.status = "blocked"
        run.reason = str(exc)
        run.completed_at = utcnow()
        db.commit()
        return {"run_id": run.id, "status": "blocked", "reason": run.reason}
