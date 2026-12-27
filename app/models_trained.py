from datetime import datetime, timezone
from sqlalchemy import DateTime, Integer, JSON, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column
from app.database import Base


class LeagueModelArtifact(Base):
    """Latest independently trained and evaluated artifact for one league."""
    __tablename__ = "league_model_artifacts"
    __table_args__ = (UniqueConstraint("league_key", name="uq_league_model_artifact"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    league_key: Mapped[str] = mapped_column(String(32), index=True)
    model_version: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(24), default="unavailable")
    sample_count: Mapped[int] = mapped_column(Integer, default=0)
    team_count: Mapped[int] = mapped_column(Integer, default=0)
    artifact: Mapped[dict] = mapped_column(JSON, default=dict)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    last_training_match_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
