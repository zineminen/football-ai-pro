from app.services.crawler_training_bridge import _has_material_identity_conflict


def test_identity_only_date_and_team_aliases_do_not_block_accepted_match():
    conflicts = [
        {
            "field": "home_team",
            "existing_value": "Wolverhampton Wanderers",
            "incoming_value": "Wolverhampton Wanderers FC",
            "incoming_source": "openfootball",
        },
        {
            "field": "kickoff_utc",
            "existing_value": "2026-12-26T16:00:00+00:00",
            "incoming_value": "2026-12-26T15:00:00+00:00",
            "incoming_source": "openfootball",
        },
        {
            "field": "result_label",
            "existing_value": {"home_score": 2, "away_score": 2},
            "incoming_value": {"home_score": None, "away_score": None},
            "incoming_source": "openfootball",
        },
    ]
    observations = [{
        "source": "openfootball",
        "field_values": {
            "identity_only_date": True,
            "source_timezone_status": "unknown_not_used_for_kickoff",
        },
    }]
    assert _has_material_identity_conflict(
        conflicts, observations, "EFL_CHAMPIONSHIP", True
    ) is False


def test_conflicting_complete_result_is_rejected_even_with_existing_match():
    conflicts = [{
        "field": "result_label",
        "existing_value": {"home_score": 2, "away_score": 2},
        "incoming_value": {"home_score": 1, "away_score": 2},
        "incoming_source": "independent_score_feed",
    }]
    observations = [{"source": "independent_score_feed", "field_values": {}}]
    assert _has_material_identity_conflict(
        conflicts, observations, "EFL_CHAMPIONSHIP", True
    ) is True


def test_unmatched_team_identity_is_rejected():
    conflicts = [{
        "field": "home_team",
        "existing_value": "Wolverhampton Wanderers",
        "incoming_value": "West Bromwich Albion",
        "incoming_source": "independent_score_feed",
    }]
    observations = [{"source": "independent_score_feed", "field_values": {}}]
    assert _has_material_identity_conflict(
        conflicts, observations, "EFL_CHAMPIONSHIP", False
    ) is True
