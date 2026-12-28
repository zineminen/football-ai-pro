from sqlalchemy import create_engine, select, func
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models_history import HistoricalMatchRecord
from app.services.historical_repository import persist_historical_import


def make_result(home_score=2, away_score=1, status="accepted", reasons=None):
    return {
        "status": status,
        "reasons": reasons or [],
        "record": {
            "league_key": "EPL",
            "dataset_key": "epl",
            "provider_match_id": "test:event:987",
            "kickoff_utc": "2026-12-20T16:30:00+00:00",
            "home_team_id": "test:competitor:1",
            "home_team": "Home FC",
            "away_team_id": "test:competitor:2",
            "away_team": "Away FC",
            "home_score": home_score,
            "away_score": away_score,
            "match_status": "closed",
            "source": "public_test_source",
            "evidence_status": "official_confirmed",
            "observed_at": "2026-12-27T00:00:00+00:00",
        },
    }


def make_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)()


def test_historical_import_is_idempotent_and_preserves_audit_status():
    db = make_session()
    result = make_result()
    first = persist_historical_import(db, [result])
    second = persist_historical_import(db, [result])
    count = db.scalar(select(func.count()).select_from(HistoricalMatchRecord))
    row = db.scalar(select(HistoricalMatchRecord))
    assert first["inserted"] == 1
    assert first["already_present"] == 0
    assert first["deduplication"]["duplicate_rows_removed"] == 0
    assert second["inserted"] == 0
    assert second["already_present"] == 1
    assert count == 1
    assert row.validation_status == "accepted"
    assert row.dataset_key == "epl"
    db.close()


def test_changed_score_conflict_quarantines_same_canonical_match():
    db = make_session()
    first = make_result()
    corrected = make_result(home_score=0, away_score=0, status="quarantined",
                             reasons=["conflicting_source_result"])
    outcome = persist_historical_import(db, [first, corrected])
    rows = list(db.scalars(select(HistoricalMatchRecord).order_by(HistoricalMatchRecord.id)))
    assert outcome["inserted"] == 1
    assert outcome["already_present"] == 1
    assert len(rows) == 1
    assert rows[0].validation_status == "quarantined"
    assert "duplicate_identity_conflict" in rows[0].quarantine_reasons
    assert len(rows[0].raw_record["source_observations"]) == 2
    db.close()


def test_new_source_evidence_merges_into_existing_match():
    db = make_session()
    first = make_result()
    first["record"]["source"] = "public_source_a"
    first["record"]["raw_record"] = {"source_urls": {"primary": "https://example.org/a"}}
    second = make_result()
    second["record"]["source"] = "public_source_b"
    second["record"]["raw_record"] = {"source_urls": {"secondary": "https://example.org/b"}}
    first_result = persist_historical_import(db, [first])
    second_result = persist_historical_import(db, [second])
    assert first_result["inserted"] == 1 and first_result["already_present"] == 0
    assert second_result["inserted"] == 0 and second_result["already_present"] == 1
    row = db.scalar(select(HistoricalMatchRecord))
    assert db.scalar(select(func.count()).select_from(HistoricalMatchRecord)) == 1
    assert row.source == "multi_source_merged"
    assert row.raw_record["source_urls"] == {
        "primary": "https://example.org/a",
        "secondary": "https://example.org/b",
    }
    assert len(row.raw_record["source_observations"]) == 2
    db.close()


def test_schedule_refresh_timestamp_does_not_create_duplicate_history_rows():
    db = make_session()
    first = make_result()
    first["record"]["raw_record"] = {
        "sport_event_id": "sr:sport_event:987",
        "provider_generated_at": "2026-12-27T00:00:00+00:00",
        "competition_id": "sr:competition:17",
    }
    refreshed = make_result()
    refreshed["record"]["raw_record"] = {
        "sport_event_id": "sr:sport_event:987",
        "provider_generated_at": "2026-12-28T00:00:00+00:00",
        "competition_id": "sr:competition:17",
    }
    first_result = persist_historical_import(db, [first])
    refreshed_result = persist_historical_import(db, [refreshed])
    assert first_result["inserted"] == 1 and first_result["already_present"] == 0
    assert refreshed_result["inserted"] == 0 and refreshed_result["already_present"] == 1
    assert db.scalar(select(func.count()).select_from(HistoricalMatchRecord)) == 1
    db.close()


def test_missing_provider_id_uses_canonical_match_identity():
    db = make_session()
    first = make_result()
    first["record"]["provider_match_id"] = None
    first["record"]["home_team_id"] = None
    first["record"]["away_team_id"] = None
    second = make_result()
    second["record"]["provider_match_id"] = None
    second["record"]["home_team_id"] = None
    second["record"]["away_team_id"] = None
    second["record"]["source"] = "second_public_source"
    first_result = persist_historical_import(db, [first])
    second_result = persist_historical_import(db, [second])
    assert first_result["inserted"] == 1 and first_result["already_present"] == 0
    assert second_result["inserted"] == 0 and second_result["already_present"] == 1
    row = db.scalar(select(HistoricalMatchRecord))
    assert row.provider_match_id == "epl:2026-12-20:homefc:awayfc"
    assert db.scalar(select(func.count()).select_from(HistoricalMatchRecord)) == 1
    db.close()
