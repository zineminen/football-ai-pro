from datetime import datetime, timezone

from app.services.result_reconciliation import extract_official_results


NOW = datetime(2026, 12, 28, tzinfo=timezone.utc)


def event(**overrides):
    row = {
        "sport_event_id": "sr:sport_event:123",
        "start_time": "2026-12-20T15:00:00Z",
        "status": "closed",
        "competition_id": "sr:competition:99",
        "competition_gender": "men",
        "home_score": 2,
        "away_score": 1,
        "competitors": [
            {"id": "sr:competitor:1", "name": "Team A", "qualifier": "home"},
            {"id": "sr:competitor:2", "name": "Team B", "qualifier": "away"},
        ],
    }
    row.update(overrides)
    return row


def test_extracts_only_official_final_score_with_home_away_identity():
    result = extract_official_results(
        "EPL", "sr:season:123", {"season_id": "sr:season:123", "generated_at": "2026-12-28T00:00:00Z", "matches": [event()]},
        expected_competition_id="sr:competition:99", observed_at=NOW,
    )
    assert result["accepted_candidate_count"] == 1
    record = result["accepted_candidates"][0]
    assert record["evidence_status"] == "official_confirmed"
    assert record["validation_status"] == "accepted"
    assert record["home_team_id"] == "sr:competitor:1"
    assert record["away_team_id"] == "sr:competitor:2"
    assert record["home_score"] == 2 and record["away_score"] == 1
    assert len(record["record_fingerprint"]) == 64


def test_rejects_nonfinal_or_incomplete_score_rows():
    rows = [
        event(status="live"),
        event(sport_event_id="sr:sport_event:124", home_score=None),
        event(sport_event_id="sr:sport_event:125", start_time="not-a-date"),
        event(sport_event_id="sr:sport_event:126", competitors=[]),
    ]
    result = extract_official_results("EPL", "sr:season:123", {"matches": rows}, expected_competition_id="sr:competition:99", observed_at=NOW)
    assert result["accepted_candidate_count"] == 0
    assert result["excluded"]["not_final"] == 1
    assert result["excluded"]["score_missing_or_invalid"] == 1
    assert result["excluded"]["invalid_kickoff"] == 1
    assert result["excluded"]["home_away_identity_missing"] == 1


def test_duplicate_event_conflicting_scores_is_quarantined_as_conflict():
    result = extract_official_results(
        "EPL", "sr:season:123",
        {"matches": [event(), event(home_score=3)]},
        expected_competition_id="sr:competition:99", observed_at=NOW,
    )
    assert result["accepted_candidate_count"] == 0
    assert result["excluded"]["event_conflicting_duplicate_quarantined"] == 1
    assert result["conflicts"][0]["reason"] == "duplicate_event_conflicting_scores_in_same_schedule"


def test_rejects_youth_or_unknown_competition_key():
    try:
        extract_official_results("EPL_U19", "sr:season:123", {"matches": []}, observed_at=NOW)
    except ValueError as exc:
        assert "Unsupported adult league" in str(exc)
    else:
        raise AssertionError("Youth competition must be rejected")


def test_rejects_missing_or_mismatched_competition_identity():
    rows = [
        event(sport_event_id="sr:sport_event:201", competition_id=None),
        event(sport_event_id="sr:sport_event:202", competition_id="sr:competition:100"),
        event(sport_event_id="sr:sport_event:203", competition_gender="women"),
        event(sport_event_id="sr:sport_event:204", competition_gender=None),
    ]
    result = extract_official_results(
        "EPL", "sr:season:123", {"season_id": "sr:season:123", "matches": rows},
        expected_competition_id="sr:competition:99", observed_at=NOW,
    )
    assert result["accepted_candidate_count"] == 0
    assert result["excluded"]["competition_id_mismatch_or_missing"] == 2
    assert result["excluded"]["competition_not_verified_adult_men"] == 2


def test_fails_closed_without_verified_competition_id():
    result = extract_official_results(
        "EFL_CHAMPIONSHIP", "sr:season:123", {"matches": [event()]}, observed_at=NOW,
    )
    assert result["accepted_candidate_count"] == 0
    assert result["excluded"]["competition_identity_unverified"] == 1


def test_rejects_schedule_for_another_season():
    try:
        extract_official_results(
            "EPL", "sr:season:123", {"season_id": "sr:season:456", "matches": []},
            expected_competition_id="sr:competition:99", observed_at=NOW,
        )
    except ValueError as exc:
        assert "season ID" in str(exc)
    else:
        raise AssertionError("Mismatched season must be rejected")
