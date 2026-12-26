from datetime import datetime
from pydantic import BaseModel, Field

class MatchCreate(BaseModel):
    league_key: str
    home_team: str = Field(min_length=1, max_length=160)
    away_team: str = Field(min_length=1, max_length=160)
    kickoff_utc: datetime | None = None
    provider_match_id: str | None = None
    is_adult_competition: bool = True

class MatchOut(BaseModel):
    id: int
    league_key: str
    home_team: str
    away_team: str
    status: str
    model_config = {"from_attributes": True}

class PredictionRequest(BaseModel):
    match_id: int
