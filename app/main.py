from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.orm import Session
from app.config import settings
from app.database import Base, engine, get_db
from app.models import Match
from app.schemas import MatchCreate, MatchOut, PredictionRequest
from app.leagues import LEAGUES
from app.providers.sportradar import SportradarClient
from app.providers.api_football import ApiFootballClient
from app.services.prediction import run_prediction

Base.metadata.create_all(bind=engine)
app = FastAPI(title="Football AI Pro", version="3.10.0")

@app.get("/health")
def health():
    return {"status": "ok", "service": "football-ai-pro", "version": "3.10.0"}

@app.get("/v1/system/status")
def system_status():
    sr = SportradarClient().status()
    af = ApiFootballClient().status()
    return {
        "version": "3.10.0",
        "environment": settings.app_env,
        "database_configured": bool(settings.database_url),
        "providers": {
            "sportradar": {"configured": sr.configured, "note": sr.note},
            "api_football": {"configured": af.configured, "note": af.note},
        },
        "prediction_engine": {"ready": False, "note": "Validated league models are not registered."},
        "prediction_allowed": False,
    }

@app.get("/v1/leagues")
def leagues():
    return LEAGUES

@app.post("/v1/matches", response_model=MatchOut)
def create_match(payload: MatchCreate, db: Session = Depends(get_db)):
    key = payload.league_key.upper()
    if key not in LEAGUES:
        raise HTTPException(status_code=400, detail="Unsupported league. Use one of /v1/leagues.")
    match = Match(
        league_key=key, home_team=payload.home_team, away_team=payload.away_team,
        kickoff_utc=payload.kickoff_utc, provider_match_id=payload.provider_match_id,
        is_adult_competition=payload.is_adult_competition
    )
    db.add(match)
    db.commit()
    db.refresh(match)
    return match

@app.post("/v1/predictions")
def predict(payload: PredictionRequest, db: Session = Depends(get_db)):
    match = db.get(Match, payload.match_id)
    if not match:
        raise HTTPException(status_code=404, detail="Match not found.")
    result = run_prediction(db, match)
    if result["status"] != "completed":
        raise HTTPException(status_code=503, detail=result)
    return result
