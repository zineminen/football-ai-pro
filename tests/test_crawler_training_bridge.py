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


def test_derived_pre_match_snapshot_reads_root_dates_and_stamps_snapshot():
    from datetime import datetime, timezone
    from app.services.crawler_training_bridge import _validated_pre_match_derived

    payload = {
        "derived_as_of_match_date": "2026-12-20",
        "derived_max_input_match_date": "2026-12-18",
        "derived_team_technical_trends": {
            "xg": {"home": 1.42, "away": 0.91},
            "shots": {"home": 14.0, "away": 10.0},
        },
    }
    result = _validated_pre_match_derived(
        payload, "derived_team_technical_trends", "07_team_technical_trends",
        datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc),
    )
    assert result["xg"]["home"] == 1.42
    assert result["_derived_max_input_match_date"] == "2026-12-18"
    assert result["_derived_as_of_match_date"] == "2026-12-20"


def test_derived_pre_match_snapshot_rejects_same_day_or_future_inputs():
    from datetime import datetime, timezone
    from app.services.crawler_training_bridge import _validated_pre_match_derived

    payload = {
        "derived_as_of_match_date": "2026-12-21",
        "derived_max_input_match_date": "2026-12-21",
        "derived_team_technical_trends": {"xg": {"home": 1.42, "away": 0.91}},
    }
    assert _validated_pre_match_derived(
        payload, "derived_team_technical_trends", "07_team_technical_trends",
        datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc),
    ) == {}
