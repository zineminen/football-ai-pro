from datetime import datetime, timezone
from sqlalchemy import String, DateTime, Boolean, ForeignKey, Text, JSON, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column
from app.database import Base

def utcnow():
    return datetime.now(timezone.utc)

class Match(Base):
    __tablename__ = "matches"
    id: Mapped[int] = mapped_column(primary_key=True)
    provider_match_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    league_key: Mapped[str] = mapped_column(String(32), index=True)
    home_team: Mapped[str] = mapped_column(String(160))
    away_team: Mapped[str] = mapped_column(String(160))
    kickoff_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="scheduled")
    is_adult_competition: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

class DataSnapshot(Base):
    __tablename__ = "data_snapshots"
    id: Mapped[int] = mapped_column(primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"), index=True)
    source: Mapped[str] = mapped_column(String(64))
    source_status: Mapped[str] = mapped_column(String(32), default="unverified")
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

class ModelRun(Base):
    __tablename__ = "model_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"), index=True)
    model_version: Mapped[str | None] = mapped_column(String(80), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="blocked")
    reason: Mapped[str] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class ProviderRequestUsage(Base):
    """Durable rolling-window ledger for upstream API quota protection."""
    __tablename__ = "provider_api_usage"
    id: Mapped[int] = mapped_column(primary_key=True)
    provider: Mapped[str] = mapped_column(String(48), index=True)
    endpoint: Mapped[str] = mapped_column(String(240))
    requested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class SportradarSeasonCatalog(Base):
    """Durable cached season directory and rotation metadata per adult league."""
    __tablename__ = "sportradar_season_catalogs"
    league_key: Mapped[str] = mapped_column(String(32), primary_key=True)
    competition_id: Mapped[str] = mapped_column(String(64))
    seasons: Mapped[list] = mapped_column(JSON, default=list)
    schedule_offsets: Mapped[dict] = mapped_column(JSON, default=dict)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)



class OddsMarketSnapshot(Base):
    """Immutable-by-stage public bookmaker odds observation for one canonical fixture."""
    __tablename__ = "odds_market_snapshots"
    __table_args__ = (UniqueConstraint(
        "league_key", "canonical_match_key", "source_name", "bookmaker",
        "market_type", "handicap_line", "snapshot_stage",
        name="uq_odds_snapshot_fixture_source_market_stage",
    ),)
    id: Mapped[int] = mapped_column(primary_key=True)
    league_key: Mapped[str] = mapped_column(String(32), index=True)
    canonical_match_key: Mapped[str] = mapped_column(String(320), index=True)
    source_name: Mapped[str] = mapped_column(String(80), index=True)
    bookmaker: Mapped[str] = mapped_column(String(80), index=True)
    market_type: Mapped[str] = mapped_column(String(32), index=True)
    handicap_line: Mapped[str | None] = mapped_column(String(24), nullable=True)
    snapshot_stage: Mapped[str] = mapped_column(String(16), index=True)
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    kickoff_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    decimal_odds: Mapped[dict] = mapped_column(JSON, default=dict)
    no_vig_probabilities: Mapped[dict] = mapped_column(JSON, default=dict)
    overround: Mapped[float | None] = mapped_column(nullable=True)
    is_pre_kickoff: Mapped[bool] = mapped_column(Boolean, default=True)
    quality_status: Mapped[str] = mapped_column(String(24), default="unverified")
    raw_payload: Mapped[dict] = mapped_column(JSON, default=dict)


class TrainingJob(Base):
    """Durable queue row; execution is owned by the independent Render worker."""
    __tablename__ = "training_jobs"
    id: Mapped[int] = mapped_column(primary_key=True)
    league_key: Mapped[str] = mapped_column(String(32), index=True)
    status: Mapped[str] = mapped_column(String(24), default="queued", index=True)
    attempts: Mapped[int] = mapped_column(default=0)
    max_attempts: Mapped[int] = mapped_column(default=4)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    lease_owner: Mapped[str | None] = mapped_column(String(120), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)



class WorkerHeartbeat(Base):
    """Presence record for a long-running independent worker process."""
    __tablename__ = "worker_heartbeats"
    worker_id: Mapped[str] = mapped_column(String(120), primary_key=True)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
