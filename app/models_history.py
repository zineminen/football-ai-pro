from datetime import datetime, timezone
from sqlalchemy import String, DateTime, Boolean, Integer, JSON, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column
from app.database import Base


class HistoricalMatchRecord(Base):
    """Append-only audit row for every accepted or quarantined history import."""
    __tablename__ = "historical_match_records"
    __table_args__ = (
        UniqueConstraint("league_key", "provider_match_id", "record_fingerprint",
                         name="uq_history_league_event_fingerprint"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    league_key: Mapped[str] = mapped_column(String(32), index=True)
    dataset_key: Mapped[str | None] = mapped_column(String(40), index=True, nullable=True)
    provider_match_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    kickoff_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    home_team_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    home_team: Mapped[str | None] = mapped_column(String(160), nullable=True)
    away_team_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    away_team: Mapped[str | None] = mapped_column(String(160), nullable=True)
    home_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    away_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    match_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    source: Mapped[str] = mapped_column(String(96))
    evidence_status: Mapped[str] = mapped_column(String(48))
    validation_status: Mapped[str] = mapped_column(String(24), index=True)
    quarantine_reasons: Mapped[list] = mapped_column(JSON, default=list)
    record_fingerprint: Mapped[str] = mapped_column(String(64))
    raw_record: Mapped[dict] = mapped_column(JSON, default=dict)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    imported_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
