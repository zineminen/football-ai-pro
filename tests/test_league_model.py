from datetime import datetime, timedelta, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models_history import HistoricalMatchRecord
from app.services.league_model import (
    _build_rows,
    _draw_validation_gate,
    _walk_forward_validation,
    get_league_model_status,
    predict_from_league_model,
    train_league_model,
)
from app.services.model_challenger import (
    build_challenger_rows,
    compare_challenger_walk_forward,
    _fit_nonlinear,
    _nonlinear_probabilities,
    FEATURE_ORDER as CHALLENGER_FEATURE_ORDER,
)


def make_db():
    engine = create_engine("sqlite://", poolclass=StaticPool)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)()


def add_history(db, count=120, include_half_time=False, league_key="EPL", evidence_status="official_confirmed"):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i in range(count):
        home = f"team-{i % 12}"
        away = f"team-{(i * 5 + 3) % 12}"
        if home == away:
            away = f"team-{(i + 1) % 12}"
        hs = (i * 7 + i // 4) % 4
        aws = (i * 3 + i // 7) % 3
        db.add(HistoricalMatchRecord(
            league_key=league_key, dataset_key=("efl_championship" if league_key == "EFL_CHAMPIONSHIP" else "epl"),
            provider_match_id=f"sr:sport_event:{i+1}",
            kickoff_utc=start + timedelta(days=i),
            home_team_id=home, home_team=home,
            away_team_id=away, away_team=away,
            home_score=hs, away_score=aws, match_status="closed",
            source="cross-checked public history", evidence_status=evidence_status,
            validation_status="accepted", training_eligible=True, quarantine_reasons=[],
            record_fingerprint=f"{i:064x}", raw_record={
                **({"half_time_home_score": max(0, hs - 1), "half_time_away_score": min(aws, max(0, hs - 1))} if include_half_time else {}),
                "postmatch_team_stats": {
                    "shots": {"home": 12 + i % 4, "away": 9 + i % 3},
                    "shots_on_target": {"home": 5 + i % 2, "away": 3 + i % 2},
                    "corners": {"home": 6 + i % 3, "away": 4 + i % 2},
                    "possession": {"home": 54.0, "away": 46.0},
                },
                "pre_match_player_form": {
                    "_derived_as_of_match_date": (start + timedelta(days=i - 1)).date().isoformat(),
                    "_derived_max_input_match_date": (start + timedelta(days=i - 1)).date().isoformat(),
                    "player_last10_appearances": {
                        "home": [
                            [{"goals": (i + n + j) % 2, "assists": 0, "minutes": 90, "starter": True}
                             for j in range(5)]
                            for n in range(8)
                        ],
                        "away": [
                            [{"goals": 0, "assists": (i + n + j) % 2, "minutes": 85, "starter": True}
                             for j in range(5)]
                            for n in range(8)
                        ],
                    },
                },
                "pre_match_lineup": {
                    "lineup_confirmed": True,
                    "lineup_published_at": (start + timedelta(days=i) - timedelta(hours=1)).isoformat(),
                    "starting_xi": {
                        "home": [{"player_id": f"home-{i}-{n}", "player_name": f"Home Player {n}"} for n in range(11)],
                        "away": [{"player_id": f"away-{i}-{n}", "player_name": f"Away Player {n}"} for n in range(11)],
                    },
                },
                "pre_match_availability": {
                    "source_status": "third_party_reported",
                    "observed_at": (start + timedelta(days=i) - timedelta(hours=2)).isoformat(),
                    "teams": {
                        "home": {"status": "third_party_reported", "record_count": 0, "records": []},
                        "away": {"status": "third_party_reported", "record_count": 0, "records": []},
                    },
                },
                "pre_match_odds_quotes": [{
                    "market_type": "european_1x2",

                    "source_quote_timestamp": (start + timedelta(days=i) - timedelta(hours=2)).isoformat(),
                    "decimal_odds": {"home": 2.1, "draw": 3.2, "away": 3.5},
                }],
                "postmatch_player_stats": [
                    {
                        "player_id": f"player-{i}-{side}-{n}",
                        "team": home if side == "H" else away,
                        "side": side,
                        "name": f"Player {side} {n}",
                        "minutes": 90 if side == "H" else 85,
                        "starter": True,
                    }
                    for side in ("H", "A") for n in range(11)
                ],
            },
            observed_at=start + timedelta(days=i),
        ))
    db.commit()


def test_nested_draw_bias_uses_only_a_later_inner_holdout_and_is_bounded():
    from app.services.league_model import _select_nested_draw_bias

    train_rows = [([1.0, float(i % 5), float(i % 3), float(i % 7)], i % 3) for i in range(90)]
    calibration_rows = [
        ([1.0, float(i % 5), float(i % 3), float(i % 7)], 1 if i % 3 != 0 else 0)
        for i in range(30)
    ]
    bias = _select_nested_draw_bias(train_rows, calibration_rows)
    assert bias is not None
    assert -1.5 <= bias <= 1.5


def test_nested_draw_calibration_is_reported_as_experiment_only():
    rows = [([1.0, float(i % 7), float((i * 3) % 5), float((i * 2) % 9)], i % 3) for i in range(200)]
    metrics = _walk_forward_validation(rows, group_keys=list(range(len(rows))))
    experiment = metrics["nested_draw_calibration_experiment"]
    assert experiment["production_enabled"] is False
    assert experiment["status"] in {
        "experimental_pass", "evaluated_not_passed", "insufficient_inner_chronological_holdouts"
    }
    assert experiment["evaluated_folds"] <= metrics["fold_count"]
    if experiment["validation_matches"]:
        assert experiment["raw_brier_score"] is not None
        assert experiment["adjusted_brier_score"] is not None
        assert experiment["raw_log_loss"] is not None
        assert experiment["adjusted_log_loss"] is not None


def test_league_model_trains_and_returns_probabilities_from_verified_history():
    db = make_db()
    add_history(db)
    result = train_league_model(db, "EPL")
    assert result["status"] == "trained"
    assert result["metrics"]["training_epochs"] == 350
    assert result["sample_count"] == 120
    assert result["metrics"]["validation_matches"] == 24
    status = get_league_model_status(db, "EPL")
    assert status["model_ready"] is True
    assert status["quality_status"] in {
        "validated_better_than_prevalence_baseline",
        "below_or_not_proven_better_than_prevalence_baseline",
    }
    assert "prevalence_baseline_brier_score" in status["metrics"]
    walk_forward = status["metrics"]["walk_forward_validation"]
    assert walk_forward["fold_count"] == 4
    assert walk_forward["validation_matches"] == 48
    assert walk_forward["improved_folds"] <= 4
    assert status["quality_status"] == walk_forward["quality_status"]
    prediction = predict_from_league_model(db, "EPL", "team-1", "team-2")
    assert prediction["status"] == "completed"
    assert prediction["probabilities"] is not None
    assert prediction["recommendation_eligible"] is False
    assert prediction["model_quality"] == status["quality_status"]
    assert prediction["recommendation_eligible"] is False
    assert prediction["market_module_status"]["one_x_two"] == "blocked_draw_validation"
    assert prediction["probabilities"] is not None
    assert status["recommendation_eligible"] is False
    assert set(prediction["feature_values"]) in (
        {"intercept", "elo_difference", "recent_points_difference", "recent_goal_difference"},
        set(CHALLENGER_FEATURE_ORDER),
    )
    handicap = prediction["handicap_prediction"]
    assert handicap["status"] == "completed"
    assert handicap["line_source"] == "model_scenario_not_market_odds"
    assert handicap["validation_quality"] in {
        "validated_better_than_prevalence_baseline",
        "below_or_not_proven_better_than_prevalence_baseline",
        "not_evaluated",
    }
    assert handicap["recommendation_eligible"] is (
        handicap["validation_quality"] == "validated_better_than_prevalence_baseline"
    )
    if not handicap["recommendation_eligible"]:
        assert handicap["quality_warning"]
    assert handicap["home_handicap"] in (-1, 1)
    handicap_probs = handicap["probabilities"]
    assert set(handicap_probs) == {
        "handicap_home_win", "handicap_draw", "handicap_home_lose"
    }
    assert abs(sum(handicap_probs.values()) - 100) < 0.1
    assert len(handicap["goal_margin_distribution"]) == 7
    assert prediction["score_prediction"]["status"] == "completed"
    assert prediction["totals_prediction"]["status"] == "completed"
    assert abs(sum(prediction["totals_prediction"]["distribution"].values()) - 100) < 0.1
    assert abs(sum(prediction["score_prediction"]["home_goal_bands"].values()) - 100) < 0.1
    assert abs(sum(prediction["score_prediction"]["away_goal_bands"].values()) - 100) < 0.1
    assert abs(prediction["score_prediction"]["scoreline_total_probability"] - 100) < 0.1
    totals = prediction["totals_prediction"]
    assert totals["consistency_status"] in {"close", "review_required"}
    assert 0 <= totals["consistency_difference_percentage_points"] <= 100
    assert totals["validation_quality"] in {
        "validated_better_than_prevalence_baseline",
        "below_or_not_proven_better_than_prevalence_baseline",
        "not_evaluated",
    }
    assert totals["recommendation_eligible"] is (
        totals["validation_quality"] == "validated_better_than_prevalence_baseline"
        and totals["consistency_status"] == "close"
    )
    if not totals["recommendation_eligible"]:
        assert totals["quality_warning"]
    assert set(prediction["market_quality"]) == {
        "one_x_two", "handicap_1x2", "home_goal_bands", "away_goal_bands", "goal_totals"
    }
    assert prediction["market_quality"]["handicap_1x2"] in {
        "validated_better_than_prevalence_baseline",
        "below_or_not_proven_better_than_prevalence_baseline",
    }
    assert "prevalence_baseline_brier_score" in status["metrics"]["goal_margin_validation"]
    assert "prevalence_baseline_brier_score" in status["metrics"]["home_goal_validation"]
    assert "prevalence_baseline_brier_score" in status["metrics"]["away_goal_validation"]
    assert "prevalence_baseline_brier_score" in status["metrics"]["total_goal_validation"]
    assert prediction["market_module_status"]["half_time_full_time"] == "unavailable_no_verified_half_time_history"
    assert prediction["market_module_status"]["corners"] == "unavailable_no_verified_corner_history"
    db.close()




def test_efl_championship_model_trains_only_on_its_own_cross_checked_history():
    db = make_db()
    add_history(
        db, count=120, league_key="EFL_CHAMPIONSHIP",
        evidence_status="independently_cross_checked",
    )
    result = train_league_model(db, "EFL_CHAMPIONSHIP")
    assert result["status"] == "trained"
    assert result["sample_count"] == 120
    assert get_league_model_status(db, "EFL_CHAMPIONSHIP")["model_ready"] is True
    assert db.query(HistoricalMatchRecord).filter(
        HistoricalMatchRecord.league_key == "EFL_CHAMPIONSHIP"
    ).count() == 120
    assert db.query(HistoricalMatchRecord).filter(
        HistoricalMatchRecord.league_key == "EPL"
    ).count() == 0
    db.close()


def test_simultaneous_fixtures_share_identical_pre_match_features():
    db = make_db()
    kickoff = datetime(2026, 1, 1, 15, 0, tzinfo=timezone.utc)
    common = dict(
        league_key="EPL", dataset_key="epl", kickoff_utc=kickoff,
        match_status="closed", source="Sportradar Soccer v4",
        evidence_status="official_confirmed", validation_status="accepted",
        quarantine_reasons=[], observed_at=kickoff,
    )
    first = HistoricalMatchRecord(
        **common, provider_match_id="simultaneous-1",
        home_team_id="team-a", home_team="A", away_team_id="team-b",
        away_team="B", home_score=3, away_score=0,
        record_fingerprint="a" * 64, raw_record={},
    )
    second = HistoricalMatchRecord(
        **common, provider_match_id="simultaneous-2",
        home_team_id="team-b", home_team="B", away_team_id="team-a",
        away_team="A", home_score=0, away_score=2,
        record_fingerprint="b" * 64, raw_record={},
    )
    rows, _, _, _ = _build_rows([first, second])
    assert len(rows) == 2
    assert rows[0][0] == rows[1][0]
    db.close()


def test_walk_forward_validation_never_splits_shared_kickoff_groups():
    rows = [([1.0, float(i)], i % 3) for i in range(20)]
    group_keys = [i // 2 for i in range(20)]
    metrics = _walk_forward_validation(rows, group_keys=group_keys)
    assert metrics["fold_count"] == 4
    assert metrics["validation_matches"] == 8
    assert metrics["validation_time_groups"] == 4
    assert len(metrics["fold_details"]) == 4
    assert all(item["train_matches"] < 20 for item in metrics["fold_details"])
    assert sum(item["validation_matches"] for item in metrics["fold_details"]) == 8
    assert all(sum(item["validation_class_counts"].values()) == item["validation_matches"] for item in metrics["fold_details"])
    assert all(sum(item["predicted_class_counts"].values()) == item["validation_matches"] for item in metrics["fold_details"])
    assert all(sum(sum(row.values()) for row in item["confusion_matrix_true_by_predicted"].values()) == item["validation_matches"] for item in metrics["fold_details"])
    assert all(set(item["class_recall"]) == {"home_win", "draw", "away_win"} for item in metrics["fold_details"])
    class_diagnostics = metrics["class_diagnostics"]
    assert sum(class_diagnostics["validation_class_counts"].values()) == metrics["validation_matches"]
    assert sum(class_diagnostics["predicted_class_counts"].values()) == metrics["validation_matches"]
    assert set(class_diagnostics["class_recall"]) == {"home_win", "draw", "away_win"}
    assert class_diagnostics["draw_direction_status"] in {
        "no_draw_top_picks_in_walk_forward",
        "draw_top_picks_observed_but_not_independently_calibrated",
    }
    assert class_diagnostics["class_recall"]["draw"] is None or (
        0 <= class_diagnostics["class_recall"]["draw"] <= 1
    )
    assert all(0 <= item["baseline_accuracy"] <= 1 for item in metrics["fold_details"])
    assert all("validation_start_group" in item and "validation_end_group" in item for item in metrics["fold_details"])
    assert all(item["validation_start_group"] == str(group_keys[item["train_matches"]]) for item in metrics["fold_details"])
    assert all(item["validation_end_group"] == str(group_keys[item["train_matches"] + item["validation_matches"] - 1]) for item in metrics["fold_details"])


def test_training_blocks_when_verified_sample_is_too_small():
    db = make_db()
    add_history(db, 20)
    result = train_league_model(db, "EPL")
    assert result["status"] == "insufficient_verified_history"
    assert result["model_created"] is False
    assert get_league_model_status(db, "EPL")["model_ready"] is False
    db.close()


def test_model_training_is_isolated_by_league():
    db = make_db()
    add_history(db, 120)
    assert train_league_model(db, "LALIGA")["status"] == "insufficient_verified_history"
    assert get_league_model_status(db, "EPL")["model_ready"] is False
    db.close()


def test_half_time_full_time_model_trains_only_when_verified_period_scores_exist():
    db = make_db()
    add_history(db, 120, include_half_time=True)
    result = train_league_model(db, "EPL")
    assert result["status"] == "trained"
    status = get_league_model_status(db, "EPL")
    assert status["modules"]["half_time_full_time"] == "trained"
    prediction = predict_from_league_model(db, "EPL", "team-1", "team-2")
    assert prediction["status"] == "completed"
    assert prediction["probabilities"] is not None
    assert prediction["recommendation_eligible"] is False
    assert prediction["draw_validation"]["status"] == "blocked"
    assert prediction["recommendation_eligible"] is False
    assert prediction["one_x_two_prediction"]["status"] == "research_only"
    assert abs(sum(prediction["one_x_two_prediction"]["probabilities"].values()) - 100) < 0.1
    htft = prediction["half_time_full_time_prediction"]
    assert htft["status"] == "completed"
    assert htft["sample_count"] == 120
    assert len(htft["distribution"]) == 9
    assert abs(sum(htft["distribution"].values()) - 100) < 0.1
    db.close()


def test_scoreline_consistency_flags_large_divergence():
    from app.services.league_model import _scoreline_consistency

    primary = {"home_win": 40.0, "draw": 30.0, "away_win": 30.0}
    close = {"home_win": 36.0, "draw": 33.0, "away_win": 31.0}
    result = _scoreline_consistency(primary, close)
    assert result["status"] == "close"
    assert result["max_gap_percentage_points"] == 4.0

    inconsistent = {"home_win": 31.0, "draw": 38.0, "away_win": 31.0}
    result = _scoreline_consistency(primary, inconsistent)
    assert result["status"] == "review_required"
    assert result["max_gap_percentage_points"] == 9.0


def test_scoreline_consistency_is_independent_of_probability_order():
    from app.services.league_model import _scoreline_consistency

    primary = {"home_win": 55.0, "draw": 25.0, "away_win": 20.0}
    implied = {"home_win": 20.0, "draw": 25.0, "away_win": 55.0}
    result = _scoreline_consistency(primary, implied)
    assert result["status"] == "review_required"
    assert result["gaps_percentage_points"] == {"home_win": 35.0, "draw": 0.0, "away_win": 35.0}


def test_expanded_challenger_builds_only_pre_kickoff_features_and_serializable_state():
    db = make_db()
    add_history(db, 120)
    records = list(db.query(HistoricalMatchRecord).order_by(
        HistoricalMatchRecord.kickoff_utc.asc(), HistoricalMatchRecord.id.asc()
    ))
    rows, state, group_keys = build_challenger_rows(records)
    assert len(rows) == 120
    assert len(group_keys) == 120
    assert len(CHALLENGER_FEATURE_ORDER) >= 74
    assert all(len(features) == len(CHALLENGER_FEATURE_ORDER) for features, _ in rows)
    assert {
        "absolute_elo_gap",
        "absolute_recent_points_gap",
        "absolute_recent_goal_difference_gap",
        "home_recent_draw_rate",
        "away_recent_draw_rate",
        "combined_recent_goals_for",
        "combined_recent_goals_against",
        "home_recent_draw_rate_last10",
        "away_recent_draw_rate_last10",
        "home_venue_draw_rate",
        "away_venue_draw_rate",
        "head_to_head_draw_rate_last5",
        "head_to_head_goals_total_last5",
        "absolute_venue_points_gap",
        "combined_venue_goals_for",
        "combined_venue_goals_against",
        "home_recent_goal_difference_volatility",
        "away_recent_goal_difference_volatility",
        "absolute_goal_difference_volatility_gap",
        "combined_recent_total_goals_volatility",
        "absolute_recent_goals_for_gap",
        "absolute_recent_goals_against_gap",
        "absolute_recent_total_goals_gap",
        "points_gap_x_combined_draw_rate",
        "goal_difference_gap_x_head_to_head_draw_rate",
        "recent_draw_rate_gap",
        "home_recent_xg_for",
        "away_recent_xg_for",
        "home_recent_xg_against",
        "away_recent_xg_against",
        "home_recent_shots_for",
        "away_recent_shots_for",
        "home_recent_shots_against",
        "away_recent_shots_against",
        "home_recent_market_win_probability",
        "away_recent_market_win_probability",
        "combined_recent_market_draw_probability",
        "home_recent_player_xg",
        "away_recent_player_xg",
        "home_recent_player_goal_contributions",
        "away_recent_player_goal_contributions",
        "home_recent_player_key_passes",
        "away_recent_player_key_passes",
        "home_recent_player_defensive_actions",
        "away_recent_player_defensive_actions",
        "home_recent_player_rating",
        "away_recent_player_rating",
        "home_recent_xg_data_coverage",
        "away_recent_xg_data_coverage",
        "home_recent_odds_data_coverage",
        "away_recent_odds_data_coverage",
        "home_recent_player_data_coverage",
        "away_recent_player_data_coverage",
        "home_recent_confirmed_lineup_coverage",
        "away_recent_confirmed_lineup_coverage",
        "home_recent_starter_count",
        "away_recent_starter_count",
        "home_recent_absent_player_count",
        "away_recent_absent_player_count",
    }.issubset(set(CHALLENGER_FEATURE_ORDER))
    # The first fixture has no prior team-result history. Its independently
    # date-validated player snapshot is still a legitimate pre-match input.
    assert rows[0][0][:35] == [1.0] + [0.0] * 34
    first_feature_index = {name: position for position, name in enumerate(CHALLENGER_FEATURE_ORDER)}
    assert rows[0][0][first_feature_index["home_recent_player_data_coverage"]] == 1.0
    assert rows[0][0][first_feature_index["away_recent_player_data_coverage"]] == 1.0
    assert set(state) == {"team_ratings", "team_histories", "pair_histories", "feature_order"}
    assert state["feature_order"] == CHALLENGER_FEATURE_ORDER
    assert all(len(history) <= 30 for history in state["team_histories"].values())
    db.close()


def test_challenger_consumes_date_validated_pre_match_team_and_player_snapshots():
    from types import SimpleNamespace

    kickoff = datetime(2026, 12, 20, 15, 0, tzinfo=timezone.utc)
    raw = {
        "pre_match_team_technical_trends": {
            "_derived_as_of_match_date": "2026-12-20",
            "_derived_max_input_match_date": "2026-12-19",
            "shots": {"home": 12.0, "away": 18.0},
            "shots_on_target": {"home": 5.0, "away": 7.0},
            "corners": {"home": 4.0, "away": 6.0},
            "rolling_possession": {"home": 54.0, "away": 46.0},
            "xg": {"home": 1.8, "away": 1.1},
        },
        "pre_match_player_form": {
            "_derived_as_of_match_date": "2026-12-20",
            "_derived_max_input_match_date": "2026-12-19",
            "player_last10_appearances": {
                "home": [[{"goals": 2, "assists": 1, "shots": 4, "minutes": 90, "starter": True}]],
                "away": [[{"goals": 0, "assists": 1, "shots": 2, "minutes": 80, "starter": True}]],
            },
        },
    }
    record = SimpleNamespace(
        id=1, kickoff_utc=kickoff, home_team_id="home", away_team_id="away",
        home_score=2, away_score=1, raw_record=raw,
    )
    rows, _, _ = build_challenger_rows([record])
    features = rows[0][0]
    index = {name: position for position, name in enumerate(CHALLENGER_FEATURE_ORDER)}
    assert features[index["home_recent_shots_for"]] == 12.0 / 20.0
    assert features[index["away_recent_shots_for"]] == 18.0 / 20.0
    assert features[index["home_recent_xg_for"]] == 1.8 / 2.0
    assert features[index["home_recent_player_goal_contributions"]] == 1.0
    assert features[index["away_recent_player_goal_contributions"]] == 1.0 / 3.0
    assert features[index["home_recent_player_data_coverage"]] == 1.0

    # A snapshot whose source data reaches kickoff is rejected to prevent leakage.
    raw["pre_match_player_form"]["_derived_max_input_match_date"] = "2026-12-20"
    rows_after_leak = build_challenger_rows([record])[0]
    assert rows_after_leak[0][0][index["home_recent_player_data_coverage"]] == 0.0


def test_expanded_challenger_and_champion_are_compared_on_identical_walk_forward_folds():
    champion = [([1.0, float(i % 7), float((i * 3) % 5), float((i * 2) % 9)], i % 3) for i in range(200)]
    challenger = [
        ([1.0, float(i % 7), float((i * 3) % 5), float((i * 2) % 9),
          float((i * 5) % 11), float((i * 4) % 13), float(i % 3),
          float((i * 2) % 7), float((i % 14) - 7) / 7.0], label)
        for i, (_, label) in enumerate(champion)
    ]
    groups = [i // 2 for i in range(len(champion))]
    report = compare_challenger_walk_forward(champion, challenger, groups)
    assert report["fold_count"] == 4
    assert report["validation_matches"] == 80
    assert report["production_enabled"] is False or report["status"] == "validated_challenger_pass"
    assert set(report["metrics"]) == {"champion", "challenger", "prevalence"}
    assert set(report["class_diagnostics"]) == {"champion", "challenger", "prevalence"}
    assert all(set(item["class_recall"]) == {"home_win", "draw", "away_win"} for item in report["class_diagnostics"].values())
    assert all(item["draw_top_picks"] >= 0 for item in report["class_diagnostics"].values())
    assert all("mean_probabilities_by_actual_class" in item for item in report["class_diagnostics"].values())
    sweep = report["draw_threshold_sweep"]
    assert sweep["status"] == "diagnostic_only_not_production"
    assert sweep["thresholds_are_not_promoted"] is True
    assert set(sweep["results"]) == {"champion", "challenger"}
    assert "0.30" in sweep["results"]["challenger"]
    assert 0 <= sweep["results"]["challenger"]["0.30"]["accuracy"] <= 1
    assert report["draw_decision_policy"]["status"] in {"nested_threshold_candidate", "no_nested_threshold_candidate"}
    assert all(item["validation_matches"] == 20 for item in report["fold_details"])


def test_simultaneous_fixtures_share_identical_expanded_pre_match_features():
    db = make_db()
    kickoff = datetime(2026, 1, 1, 15, 0, tzinfo=timezone.utc)
    common = dict(
        league_key="EPL", dataset_key="epl", kickoff_utc=kickoff,
        match_status="closed", source="Sportradar Soccer v4",
        evidence_status="official_confirmed", validation_status="accepted",
        quarantine_reasons=[], observed_at=kickoff,
    )
    db.add_all([
        HistoricalMatchRecord(
            **common, provider_match_id="challenger-simultaneous-1",
            home_team_id="team-a", home_team="A", away_team_id="team-b",
            away_team="B", home_score=3, away_score=0,
            record_fingerprint="c" * 64, raw_record={},
        ),
        HistoricalMatchRecord(
            **common, provider_match_id="challenger-simultaneous-2",
            home_team_id="team-b", home_team="B", away_team_id="team-a",
            away_team="A", home_score=0, away_score=2,
            record_fingerprint="d" * 64, raw_record={},
        ),
    ])
    db.commit()
    records = list(db.query(HistoricalMatchRecord).order_by(
        HistoricalMatchRecord.kickoff_utc.asc(), HistoricalMatchRecord.id.asc()
    ))
    rows, _, _ = build_challenger_rows(records)
    assert len(rows) == 2
    assert rows[0][0] == rows[1][0]
    db.close()


def test_draw_validation_gate_blocks_models_with_no_draw_top_picks():
    metrics = {
        "expanded_feature_challenger": {
            "class_diagnostics": {
                "challenger": {
                    "actual_counts": {"home_win": 430, "draw": 270, "away_win": 300},
                    "predicted_counts": {"home_win": 900, "draw": 0, "away_win": 100},
                    "draw_top_picks": 0,
                    "draw_recall": 0.0,
                    "draw_precision": None,
                }
            }
        }
    }
    result = _draw_validation_gate(metrics, challenger_enabled=True)
    assert result["status"] == "blocked"
    assert result["draw_top_picks"] == 0


def test_draw_validation_gate_requires_precision_above_prevalence_and_minimum_recall():
    good_stratum = {"matches": 100, "draws": 20, "draw_rate": 0.20}
    metrics = {
        "draw_data_quality_audit": {
            "model_feature_row_coverage": 1.0,
            "verified_label_sources_only": True,
            "label_accuracy_claim": None,
            "synthetic_or_weak_labels_added": 0,
            "time_strata": {
                "last_3_months": good_stratum,
                "last_6_months": good_stratum,
                "last_12_months": good_stratum,
            },
            "strength_scenario_strata": {
                "balanced_strength": good_stratum,
                "home_favored": good_stratum,
                "away_favored": good_stratum,
            },
        },
        "draw_feature_separation": {"max_draw_signal_mi_advantage": 0.12},
        "expanded_feature_challenger": {
            "draw_decision_policy": {
                "status": "nested_threshold_candidate",
                "production_threshold": 0.31,
            },
            "class_diagnostics": {
                "challenger": {
                    "actual_counts": {"home_win": 430, "draw": 270, "away_win": 300},
                    "predicted_counts": {"home_win": 800, "draw": 100, "away_win": 100},
                    "draw_top_picks": 227,
                    "draw_recall": 0.80,
                    "draw_precision": 0.95,
                    "draw_f1": 0.869,
                    "draw_ece": 0.02,
                }
            }
        }
    }
    result = _draw_validation_gate(metrics, challenger_enabled=True)
    assert result["status"] == "passed"
    assert result["draw_prevalence"] == 0.27


def test_draw_validation_gate_can_assess_champion_when_challenger_is_not_enabled():
    metrics = {
        "walk_forward_validation": {
            "class_diagnostics": {
                "validation_class_counts": {"home_win": 430, "draw": 270, "away_win": 300},
                "predicted_class_counts": {"home_win": 800, "draw": 100, "away_win": 100},
                "class_recall": {"home_win": 0.7, "draw": 0.08, "away_win": 0.4},
                "confusion_matrix_true_by_predicted": {
                    "home_win": {"home_win": 300, "draw": 80, "away_win": 50},
                    "draw": {"home_win": 50, "draw": 42, "away_win": 178},
                    "away_win": {"home_win": 50, "draw": 0, "away_win": 250},
                },
            }
        }
    }
    result = _draw_validation_gate(metrics, challenger_enabled=False)
    assert result["status"] == "blocked"
    assert result["draw_top_picks"] == 100
    assert result["draw_precision"] == 0.42
    assert result["nested_threshold_status"] == "missing"


def test_binary_draw_probability_head_combines_without_breaking_probability_sum():
    from app.services.model_challenger import combine_draw_probability

    combined = combine_draw_probability([0.50, 0.20, 0.30], 0.40)
    assert abs(combined[0] - 0.375) < 1e-12
    assert abs(combined[1] - 0.4) < 1e-12
    assert abs(combined[2] - 0.225) < 1e-12
    assert abs(sum(combined) - 1.0) < 1e-12


def test_head_to_head_draw_features_only_use_prior_matches():
    from types import SimpleNamespace
    from app.services.model_challenger import build_challenger_rows, FEATURE_ORDER as CHALLENGER_FEATURE_ORDER

    records = [
        SimpleNamespace(id=i, home_team_id="A", away_team_id="B", home_score=1, away_score=1,
                        kickoff_utc=datetime(2025, 1, i, tzinfo=timezone.utc))
        for i in (1, 2)
    ]
    records.append(SimpleNamespace(id=3, home_team_id="A", away_team_id="B", home_score=2, away_score=0,
                                   kickoff_utc=datetime(2025, 1, 3, tzinfo=timezone.utc)))
    rows, state, _ = build_challenger_rows(records)
    h2h_index = CHALLENGER_FEATURE_ORDER.index("head_to_head_draw_rate_last5")
    assert rows[0][0][h2h_index] == 0.0
    assert rows[1][0][h2h_index] == 1.0
    assert rows[2][0][h2h_index] == 1.0
    assert state["pair_histories"]["A|B"][-1]["is_draw"] == 0.0


def test_weighted_draw_head_applies_class_weight_and_prior_correction():
    from app.services.model_challenger import (
        DRAW_POSITIVE_CLASS_WEIGHT,
        _fit_weighted_draw_head,
        _weighted_draw_probability,
    )

    rows = [
        ([1.0, float(index % 7) / 7.0], 1 if index % 4 == 0 else (0 if index % 2 else 2))
        for index in range(120)
    ]
    weights = _fit_weighted_draw_head(rows, epochs=40)
    assert len(weights) == 2
    assert all(len(row) == 2 for row in weights)
    raw_weighted = _weighted_draw_probability(weights, [1.0, 0.35], 1.0)
    corrected = _weighted_draw_probability(weights, [1.0, 0.35], DRAW_POSITIVE_CLASS_WEIGHT)
    assert 0.0 < corrected < raw_weighted < 1.0


def test_draw_data_audit_reports_verified_label_coverage_and_natural_strata():
    from datetime import datetime, timezone, timedelta
    from types import SimpleNamespace
    from app.services.league_model import _draw_data_quality_audit

    now = datetime(2026, 12, 29, tzinfo=timezone.utc)
    records = [
        SimpleNamespace(
            home_score=(1 if index % 5 == 0 else 2),
            away_score=(1 if index % 5 == 0 else 0),
            kickoff_utc=now - timedelta(days=index * 12),
        )
        for index in range(20)
    ]
    rows = []
    for index, record in enumerate(records):
        features = [0.0] * len(CHALLENGER_FEATURE_ORDER)
        features[1] = 0.7 if index % 2 == 0 else 0.1
        label = 1 if record.home_score == record.away_score else 0
        rows.append((features, label))

    audit = _draw_data_quality_audit(records, records, rows)
    assert audit["score_label_coverage"] == 1.0
    assert audit["model_feature_row_coverage"] == 1.0
    assert audit["coverage_target_met"] is True
    assert audit["label_accuracy_claim"] is None
    assert audit["synthetic_or_weak_labels_added"] == 0
    assert audit["time_strata"]["last_12_months"]["draw_rate"] >= 0.05
    assert audit["strength_scenario_strata"]["home_favored"]["matches"] > 0
    assert audit["strength_scenario_strata"]["balanced_strength"]["matches"] > 0


def test_draw_feature_separation_diagnostics_are_training_window_only():
    from app.services.league_model import _feature_separation_diagnostics

    rows = []
    for index in range(100):
        features = [1.0] + [0.0] * (len(CHALLENGER_FEATURE_ORDER) - 1)
        features[1] = 1.0 if index % 2 == 0 else 0.0
        rows.append((features, 1 if index % 2 == 0 else 0))
    result = _feature_separation_diagnostics(rows)
    assert result["status"] == "diagnostic_only"
    assert result["feature_count"] == len(CHALLENGER_FEATURE_ORDER) - 1
    assert result["top_draw_discriminators"][0]["feature"] == CHALLENGER_FEATURE_ORDER[1]


def test_draw_validation_gate_blocks_missing_or_low_coverage_strata():
    metrics = {
        "draw_data_quality_audit": {
            "model_feature_row_coverage": 0.80,
            "verified_label_sources_only": True,
            "synthetic_or_weak_labels_added": 0,
            "time_strata": {},
            "strength_scenario_strata": {},
        },
        "draw_feature_separation": {"max_draw_signal_mi_advantage": 0.15},
        "expanded_feature_challenger": {
            "draw_decision_policy": {
                "status": "nested_threshold_candidate",
                "production_threshold": 0.30,
            },
            "class_diagnostics": {
                "challenger": {
                    "actual_counts": {"home_win": 400, "draw": 300, "away_win": 300},
                    "predicted_counts": {"home_win": 500, "draw": 250, "away_win": 250},
                    "draw_top_picks": 250,
                    "draw_recall": 0.80,
                    "draw_precision": 0.90,
                    "draw_f1": 0.85,
                    "draw_ece": 0.02,
                }
            },
        },
    }
    result = _draw_validation_gate(metrics, challenger_enabled=True)
    assert result["status"] == "blocked"
    assert result["data_quality"]["coverage_pass"] is False
    assert result["data_quality"]["time_strata_pass"] is False


def test_platt_draw_calibration_is_monotonic_and_preserves_probability_sum():
    from app.services.model_challenger import (
        _fit_platt_calibration,
        _apply_platt_to_distribution,
    )

    probabilities = [0.08, 0.12, 0.18, 0.24, 0.35, 0.48, 0.62, 0.75]
    labels = [0, 0, 0, 0, 0, 1, 1, 1]
    platt_a, platt_b = _fit_platt_calibration(probabilities, labels)
    assert platt_a > 0
    distribution = _apply_platt_to_distribution([0.40, 0.30, 0.30], platt_a, platt_b)
    assert all(0.0 <= value <= 1.0 for value in distribution)
    assert abs(sum(distribution) - 1.0) < 1e-9
    assert distribution[1] > 0.0


def test_failed_nested_draw_threshold_does_not_apply_unvalidated_platt_collapse():
    from app.services.model_challenger import _validated_challenger_probabilities

    base = [0.43, 0.29, 0.28]
    failed_selection = {
        "status": "draw_recall_targets_not_met",
        "threshold": None,
        "platt_a": 0.01,
        "platt_b": -2.90,
    }
    result = _validated_challenger_probabilities(base, 0.65, failed_selection)
    assert result == base
    assert result[1] == 0.29
    assert abs(sum(result) - 1.0) < 1e-12


def test_selected_nested_draw_threshold_applies_validated_draw_head_and_calibration():
    from app.services.model_challenger import _validated_challenger_probabilities

    result = _validated_challenger_probabilities(
        [0.50, 0.20, 0.30],
        0.40,
        {"status": "selected", "threshold": 0.31, "platt_a": 1.0, "platt_b": 0.0},
    )
    assert abs(sum(result) - 1.0) < 1e-12
    assert result[1] == 0.4


def test_nonlinear_challenger_is_serializable_and_returns_valid_probabilities():
    rows = []
    for index in range(90):
        features = [1.0, float(index % 7) / 7.0, float(index % 5) / 5.0]
        label = 1 if index % 4 == 0 else (0 if index % 3 == 0 else 2)
        rows.append((features, label))
    model = _fit_nonlinear(rows, epochs=4, batch_size=32)
    assert model["kind"] == "tanh_mlp_1x12_softmax"
    assert len(model["mean"]) == 3
    probabilities = _nonlinear_probabilities(model, rows[-1][0])
    assert len(probabilities) == 3
    assert all(0.0 <= value <= 1.0 for value in probabilities)
    assert abs(sum(probabilities) - 1.0) < 1e-8


def test_model_trains_on_eligible_subset_without_waiting_for_all_history_enrichment():
    db = make_db()
    add_history(db, count=120)
    records = db.query(HistoricalMatchRecord).order_by(HistoricalMatchRecord.kickoff_utc.asc()).all()
    for index, record in enumerate(records):
        if index >= 100:
            record.training_eligible = False
            record.raw_record = {}
            continue
        kickoff = record.kickoff_utc
        # SQLite reads DateTime(timezone=True) as naive; fixture timestamps are UTC.
        if kickoff.tzinfo is None:
            kickoff = kickoff.replace(tzinfo=timezone.utc)
        observed_at = (kickoff - timedelta(hours=1)).isoformat()
        source_day = (kickoff.date() - timedelta(days=1)).isoformat()
        raw = dict(record.raw_record or {})
        raw["postmatch_player_stats"] = [
            {
                "player_id": f"{index}-home-{player}",
                "side": "home",
                "name": f"Home player {player}",
                "team": record.home_team,
                "minutes": 90,
                "starter": player < 9,
            }
            for player in range(9)
        ] + [
            {
                "player_id": f"{index}-away-{player}",
                "side": "away",
                "name": f"Away player {player}",
                "team": record.away_team,
                "minutes": 90,
                "starter": player < 9,
            }
            for player in range(9)
        ]
        raw["pre_match_player_form"] = {
            "_derived_as_of_match_date": source_day,
            "_derived_max_input_match_date": source_day,
            "player_last10_appearances": {
                "home": [[{"minutes": 90, "starter": True} for _ in range(5)] for _ in range(8)],
                "away": [[{"minutes": 85, "starter": True} for _ in range(5)] for _ in range(8)],
            },
        }
        raw["pre_match_lineup"] = {
            "lineup_confirmed": True,
            "lineup_published_at": observed_at,
            "starting_xi": {
                "home": [{"player_id": f"{index}-home-xi-{p}"} for p in range(11)],
                "away": [{"player_id": f"{index}-away-xi-{p}"} for p in range(11)],
            },
        }
        raw["pre_match_availability"] = {
            "source_status": "third_party_reported",
            "observed_at": observed_at,
            "teams": {
                "home": {"status": "third_party_reported"},
                "away": {"status": "third_party_reported"},
            },
        }
        raw["pre_match_odds_quotes"] = [{
            "market_type": "european_1x2",

            "source_quote_timestamp": observed_at,
            "decimal_odds": {"home": 2.1, "draw": 3.2, "away": 3.5},
        }]
        record.raw_record = raw
    db.commit()

    from app.services.league_model import count_training_eligible_matches
    assert count_training_eligible_matches(db, "EPL") == 100

    result = train_league_model(db, "EPL")

    # The 100 fully evidenced rows train immediately; the remaining 20
    # incomplete rows stay out of this run and can enter after enrichment.
    assert result["status"] == "trained"
    assert result["sample_count"] == 100
    assert result["model_created"] is True


def test_training_gate_rejects_availability_side_observed_after_kickoff():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from app.services.league_model import _training_data_quality

    kickoff = datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)
    dates = {
        "_derived_max_input_match_date": "2026-12-18",
        "_derived_as_of_match_date": "2026-12-20",
    }
    record = SimpleNamespace(
        kickoff_utc=kickoff, home_team_id="home", away_team_id="away",
        home_score=1, away_score=0,
        raw_record={
            "postmatch_team_stats": {
                "shots": {"home": 12, "away": 8},
                "shots_on_target": {"home": 4, "away": 2},
                "corners": {"home": 5, "away": 3},
                "possession": {"home": 55, "away": 45},
            },
            "postmatch_player_stats": [
                {
                    "player_id": f"{side}-{i}", "name": f"{side} player {i}",
                    "team": side, "side": side, "minutes": 90, "starter": True,
                }
                for side in ("home", "away") for i in range(11)
            ],
            "pre_match_player_form": {
                **dates,
                "player_last10_appearances": {
                    side: [[{"minutes": 90, "starter": True} for _ in range(5)] for _ in range(8)]
                    for side in ("home", "away")
                },
            },
            "pre_match_lineup": {
                "lineup_confirmed": True,
                "lineup_published_at": "2026-12-21T12:00:00+00:00",
                "starting_xi": {
                    side: [{"player_id": f"{side}-{i}"} for i in range(11)]
                    for side in ("home", "away")
                },
            },
            "pre_match_availability": {
                "source_status": "third_party_reported",
                "observed_at": "2026-12-21T10:00:00+00:00",
                "teams": {
                    "home": {"status": "third_party_reported", "observed_at": "2026-12-21T10:00:00+00:00"},
                    "away": {"status": "third_party_reported", "observed_at": "2026-12-21T16:00:00+00:00"},
                },
            },
            "pre_match_odds_quotes": [{
                "market_type": "european_1x2",
                "source_quote_timestamp": "2026-12-21T09:00:00+00:00",
                "decimal_odds": {"home": 2.1, "draw": 3.2, "away": 3.5},
            }],
        },
    )
    eligible, _ = _training_data_quality(record)
    assert eligible is False



def test_legacy_block_player_form_uses_stored_root_date_guards_without_fetching():
    from app.services.league_model import _materialize_training_evidence, _quality_snapshot

    raw = {
        "derived_max_input_match_date": "2026-12-20",
        "derived_as_of_match_date": "2026-12-21",
        "canonical_data_blocks": {
            "08_player_form": {
                "player_last10_appearances": {
                    "home": [[{"minutes": 90, "starter": True} for _ in range(5)] for _ in range(8)],
                    "away": [[{"minutes": 85, "starter": True} for _ in range(5)] for _ in range(8)],
                }
            }
        },
    }
    materialized = _materialize_training_evidence(raw)
    kickoff = datetime(2026, 12, 22, 15, 0, tzinfo=timezone.utc)
    snapshot = _quality_snapshot(materialized, "pre_match_player_form", kickoff)
    assert snapshot
    assert snapshot["_derived_max_input_match_date"] == "2026-12-20"
    assert snapshot["_derived_as_of_match_date"] == "2026-12-21"


def test_legacy_block_and_root_player_form_merge_without_overwriting_observed_values():
    from app.services.league_model import _materialize_training_evidence

    raw = {
        "pre_match_player_form": {
            "_derived_max_input_match_date": "2026-12-20",
            "_derived_as_of_match_date": "2026-12-21",
            "player_last10_appearances": {"home": [[{"minutes": 90, "starter": True} for _ in range(5)]]},
        },
        "canonical_data_blocks": {
            "08_player_form": {
                "player_last10_appearances": {"away": [[{"minutes": 85, "starter": True} for _ in range(5)]]}
            }
        },
    }
    materialized = _materialize_training_evidence(raw)
    appearances = materialized["pre_match_player_form"]["player_last10_appearances"]
    assert "home" in appearances and "away" in appearances
    assert materialized["pre_match_player_form"]["_derived_max_input_match_date"] == "2026-12-20"



def test_official_postmatch_match_report_xi_is_valid_historical_lineup_evidence():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from app.services.league_model import _training_data_quality

    kickoff = datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)
    record = SimpleNamespace(
        kickoff_utc=kickoff, home_team_id="home", away_team_id="away",
        home_score=2, away_score=1,
        raw_record={
            "postmatch_team_stats": {
                "shots": {"home": 12, "away": 8},
                "shots_on_target": {"home": 5, "away": 3},
                "corners": {"home": 6, "away": 4},
                "possession": {"home": 54, "away": 46},
            },
            "postmatch_player_stats": [
                {"player_id": f"{side}-{i}", "name": f"{side} player {i}",
                 "team": side, "side": side, "minutes": 90, "starter": True}
                for side in ("home", "away") for i in range(11)
            ],
            "pre_match_player_form": {
                "_derived_max_input_match_date": "2026-12-18",
                "_derived_as_of_match_date": "2026-12-20",
                "player_last10_appearances": {
                    side: [[{"minutes": 90, "starter": True} for _ in range(5)] for _ in range(8)]
                    for side in ("home", "away")
                },
            },
            "postmatch_official_lineup": {
                "source_status": "official_postmatch_report",
                "source_url": "https://official.example/match-report",
                "starting_xi": {
                    side: [{"player_id": f"{side}-{i}"} for i in range(11)]
                    for side in ("home", "away")
                },
            },
            "pre_match_availability": {
                "source_status": "third_party_reported",
                "teams": {
                    side: {"status": "third_party_reported", "observed_at": "2026-12-21T10:00:00+00:00"}
                    for side in ("home", "away")
                },
            },
            "pre_match_odds_quotes": [{
                "market_type": "european_1x2",
                "source_quote_timestamp": "2026-12-21T14:20:00+00:00",
                "decimal_odds": {"home": 2.1, "draw": 3.2, "away": 3.5},
            }],
        },
    )
    eligible, passed_families = _training_data_quality(record)
    assert eligible is True
    assert passed_families == 6


def test_complete_postmatch_player_stats_can_fill_missing_player_form_evidence_without_feature_leakage():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from app.services.league_model import _training_data_quality

    kickoff = datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)
    record = SimpleNamespace(
        kickoff_utc=kickoff, home_team_id="home", away_team_id="away",
        home_score=2, away_score=1,
        raw_record={
            "postmatch_team_stats": {
                "shots": {"home": 12, "away": 8},
                "shots_on_target": {"home": 5, "away": 3},
                "corners": {"home": 6, "away": 4},
                "possession": {"home": 54, "away": 46},
            },
            "postmatch_player_stats": [
                {"player_id": f"{side}-{i}", "name": f"{side} player {i}",
                 "team": side, "side": side, "minutes": 90, "starter": True,
                 "shots": 1, "passes": 20}
                for side in ("home", "away") for i in range(11)
            ],
            "postmatch_official_lineup": {
                "source_status": "official_postmatch_report",
                "source_url": "https://official.example/match-report",
                "starting_xi": {
                    side: [{"player_id": f"{side}-{i}"} for i in range(11)]
                    for side in ("home", "away")
                },
            },
            "pre_match_availability": {
                "source_status": "third_party_reported",
                "teams": {
                    side: {"status": "third_party_reported", "observed_at": "2026-12-21T10:00:00+00:00"}
                    for side in ("home", "away")
                },
            },
            "pre_match_odds_quotes": [{
                "market_type": "european_1x2",
                "source_quote_timestamp": "2026-12-21T14:20:00+00:00",
                "decimal_odds": {"home": 2.1, "draw": 3.2, "away": 3.5},
            }],
        },
    )
    eligible, passed_families = _training_data_quality(record)
    assert eligible is True
    assert passed_families == 6
