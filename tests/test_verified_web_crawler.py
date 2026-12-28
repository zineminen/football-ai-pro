from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.services.verified_web_crawler import normalize_dataset, verify_and_release


def sample_payload():
    return {
        "name": "Premier League",
        "matches": [
            {"date": "2026-08-15", "team1": "Alpha FC", "team2": "Beta FC", "score": {"ft": [2, 1]}},
            {"date": "2026-08-22", "team1": "Gamma FC", "team2": "Delta FC"},
            {"date": "2026-08-15", "team1": "Alpha FC", "team2": "Beta FC", "score": {"ft": [2, 1]}},
        ],
    }


def test_normalizer_accepts_only_completed_deduplicated_results():
    rows = normalize_dataset(sample_payload(), "EPL", "2026-27")
    assert len(rows) == 1
    assert rows[0]["home_score"] == 2
    assert rows[0]["away_score"] == 1
    assert rows[0]["match_status"] == "finished_unverified"


def test_normalizer_rejects_wrong_competition():
    with pytest.raises(ValueError, match="competition title"):
        normalize_dataset({"name": "Women's Premier League", "matches": []}, "EPL", "2026-27")


def test_normalizer_rejects_non_target_leagues_and_bad_season():
    with pytest.raises(ValueError, match="adult men's allowlist"):
        normalize_dataset(sample_payload(), "U19", "2026-27")
    with pytest.raises(ValueError, match="YYYY-YY"):
        normalize_dataset(sample_payload(), "EPL", "2026")


def test_verification_gate_releases_only_exact_independent_match():
    record = SimpleNamespace(
        id=7,
        validation_status="quarantined",
        kickoff_utc=datetime(2026, 8, 15, tzinfo=timezone.utc),
        home_team="Alpha FC",
        away_team="Beta FC",
        home_score=2,
        away_score=1,
        source="openfootball_cc0_crawler",
        evidence_status="third_party_pending_independent_verification",
        quarantine_reasons=["awaiting_independent_source_match_identity_and_score"],
        raw_record={},
    )

    class FakeDB:
        def get(self, model, record_id):
            return record if record_id == 7 else None

        def commit(self):
            self.committed = True

    db = FakeDB()
    evidence = {
        "source": "official-league-site",
        "source_url": "https://league.example/results/123",
        "verified_at": "2026-08-16T10:00:00Z",
        "home_team": "Alpha FC",
        "away_team": "Beta FC",
        "kickoff_date": "2026-08-15",
        "home_score": 2,
        "away_score": 1,
    }
    result = verify_and_release(db, 7, evidence)
    assert result == {"status": "verified", "record_id": 7, "released_to_training": True}
    assert record.validation_status == "verified"
    assert record.quarantine_reasons == []
    assert db.committed is True


def test_verification_gate_rejects_score_conflict():
    record = SimpleNamespace(
        id=8,
        validation_status="quarantined",
        kickoff_utc=datetime(2026, 8, 15, tzinfo=timezone.utc),
        home_team="Alpha FC",
        away_team="Beta FC",
        home_score=2,
        away_score=1,
        raw_record={},
    )

    class FakeDB:
        def get(self, model, record_id):
            return record

        def commit(self):
            self.committed = True

    db = FakeDB()
    evidence = {
        "source": "independent-results-provider",
        "source_url": "https://results.example/match/8",
        "verified_at": "2026-08-16T10:00:00Z",
        "home_team": "Alpha FC",
        "away_team": "Beta FC",
        "kickoff_date": "2026-08-15",
        "home_score": 0,
        "away_score": 1,
    }
    result = verify_and_release(db, 8, evidence)
    assert result["status"] == "rejected"
    assert result["released_to_training"] is False
    assert record.validation_status == "rejected"
