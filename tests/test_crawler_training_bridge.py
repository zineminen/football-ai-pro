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

def test_pre_match_technical_trends_and_player_form_pass_training_quality_gate():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from app.services.league_model import _training_data_quality

    kickoff = datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)
    snapshot_dates = {
        "_derived_max_input_match_date": "2026-12-18",
        "_derived_as_of_match_date": "2026-12-20",
    }
    record = SimpleNamespace(
        kickoff_utc=kickoff,
        home_team_id="home", away_team_id="away", home_score=2, away_score=1,
        raw_record={
            "postmatch_team_stats": {
                "shots": {"home": 14, "away": 10},
                "shots_on_target": {"home": 5, "away": 3},
                "corners": {"home": 6, "away": 4},
                "possession": {"home": 55, "away": 45},
            },
            "pre_match_player_form": {
                **snapshot_dates,
                "player_last10_appearances": {
                    "home": [[{"minutes": 90, "starter": True} for _ in range(5)] for _ in range(8)],
                    "away": [[{"minutes": 85, "starter": True} for _ in range(5)] for _ in range(8)],
                },
            },
            "pre_match_lineup": {
                "lineup_confirmed": True,
                "lineup_published_at": "2026-12-21T12:00:00+00:00",
                "starting_xi": {
                    "home": [{"player_id": f"h-{n}", "player_name": f"Home {n}"} for n in range(11)],
                    "away": [{"player_id": f"a-{n}", "player_name": f"Away {n}"} for n in range(11)],
                },
            },
            "pre_match_availability": {
                "source_status": "third_party_reported",
                "observed_at": "2026-12-21T12:30:00+00:00",
                "teams": {
                    "home": {"status": "third_party_reported"},
                    "away": {"status": "third_party_reported"},
                },
            },
            "pre_match_odds_quotes": [{
                "market_type": "european_1x2",

                "source_quote_timestamp": "2026-12-21T10:00:00+00:00",
                "decimal_odds": {"home": 2.1, "draw": 3.2, "away": 3.5},
            }],
            "postmatch_player_stats": [
                {
                    "player_id": f"{side}-{index}", "name": f"{side} player {index}",
                    "team": "Home FC" if side == "H" else "Away FC",
                    "side": side, "minutes": 90, "starter": True,
                }
                for side in ("H", "A") for index in range(11)
            ],
        },
    )
    eligible, feature_family_count = _training_data_quality(record)
    assert eligible is True
    assert feature_family_count == 6


def test_same_day_enrichment_cannot_replace_missing_mandatory_evidence():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from app.services.league_model import _training_data_quality

    record = SimpleNamespace(
        kickoff_utc=datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc),
        home_team_id="home", away_team_id="away", home_score=1, away_score=1,
        raw_record={
            "pre_match_team_technical_trends": {
                "_derived_max_input_match_date": "2026-12-21",
                "_derived_as_of_match_date": "2026-12-21",
                "shots": {"home": 14, "away": 10},
                "shots_on_target": {"home": 5, "away": 3},
                "corners": {"home": 6, "away": 4},
                "rolling_possession": {"home": 55, "away": 45},
            },
            "pre_match_player_form": {
                "_derived_max_input_match_date": "2026-12-18",
                "_derived_as_of_match_date": "2026-12-20",
                "player_last10_appearances": {
                    "home": [[{"minutes": 90, "starter": True} for _ in range(5)] for _ in range(8)],
                    "away": [[{"minutes": 85, "starter": True} for _ in range(5)] for _ in range(8)],
                },
            },
        },
    )
    eligible, _ = _training_data_quality(record)
    assert eligible is False


def test_distinct_upstream_publishers_count_even_when_host_domain_is_shared():
    from app.services.crawler_training_bridge import _independent_result_sources

    observations = [
        {"source": "open-matchday-results", "provider": "open-matchday",
         "domain": "raw.githubusercontent.com",
         "data_values": {"result_label": {"home_score": 3, "away_score": 2}}},
        {"source": "openfootball", "provider": "openfootball",
         "domain": "raw.githubusercontent.com",
         "data_values": {"result_label": {"home_score": 3, "away_score": 2}}},
    ]
    agrees, sources = _independent_result_sources(observations, (3, 2))
    assert agrees is True
    assert sources == ["open-matchday-results", "openfootball"]


def test_source_aliases_from_one_publisher_do_not_count_as_independent():
    from app.services.crawler_training_bridge import _independent_result_sources

    observations = [
        {"source": "open-matchday-results", "provider": "open-matchday",
         "domain": "raw.githubusercontent.com",
         "data_values": {"result_label": {"home_score": 3, "away_score": 2}}},
        {"source": "open-matchday", "provider": "open-matchday",
         "domain": "raw.githubusercontent.com",
         "data_values": {"result_label": {"home_score": 3, "away_score": 2}}},
    ]
    agrees, sources = _independent_result_sources(observations, (3, 2))
    assert agrees is False
    assert sources == ["open-matchday-results"]


def test_espn_player_rows_get_team_attribution_from_same_match_roster_only():
    from app.services.crawler_training_bridge import _normalized_player_match_stats

    payload = {
        "home_team": "Blackburn Rovers",
        "away_team": "Oxford United",
        "postmatch_player_stats": [
            {"player_id": "h1", "player_name": "Home Player", "team": None,
             "side": None, "minutes": 90, "starter": True},
            {"player_id": "a1", "player_name": "Away Player", "team": None,
             "side": None, "minutes": 90, "starter": True},
            {"player_id": "unknown", "player_name": "Unknown Player", "team": None,
             "side": None, "minutes": 12, "starter": False},
        ],
        "postmatch_official_lineup": {
            "home": [{"player_id": "h1"}],
            "away": [{"player_id": "a1"}],
        },
    }
    rows = _normalized_player_match_stats(payload)
    assert rows[0]["side"] == "home"
    assert rows[0]["team"] == "Blackburn Rovers"
    assert rows[1]["side"] == "away"
    assert rows[1]["team"] == "Oxford United"
    assert rows[2].get("side") is None
    assert rows[2].get("team") is None
    # The post-match roster must not be promoted into pre-match XI evidence.
    assert "starting_xi" not in payload


def test_partial_json_merge_preserves_existing_evidence_and_adds_new_fields():
    from app.services.crawler_training_bridge import _merge_nonempty_json

    old = {
        "pre_match_player_form": {"player_last10_appearances": {"home": [[{"minutes": 90}]]}},
        "pre_match_lineup": {"lineup_confirmed": True, "starting_xi": {"home": [{"player_id": "h1"}]}},
        "postmatch_team_stats": {"shots": {"home": 14, "away": 9}},
        "source_names": ["source_a"],
    }
    incoming = {
        "pre_match_player_form": {},
        "pre_match_lineup": {},
        "postmatch_team_stats": {"corners": {"home": 6, "away": 4}},
        "source_names": ["source_b"],
    }
    merged = _merge_nonempty_json(old, incoming)
    assert merged["pre_match_player_form"] == old["pre_match_player_form"]
    assert merged["pre_match_lineup"] == old["pre_match_lineup"]
    assert merged["postmatch_team_stats"]["shots"] == {"home": 14, "away": 9}
    assert merged["postmatch_team_stats"]["corners"] == {"home": 6, "away": 4}
    assert merged["source_names"] == ["source_a", "source_b"]


def test_legacy_model_artifact_is_not_ready_without_strict_history(monkeypatch):
    from types import SimpleNamespace
    from app.services import league_model

    artifact = SimpleNamespace(
        artifact={}, model_version=league_model.MODEL_VERSION, status="ready",
        sample_count=930, team_count=20, metrics={}, trained_at=None,
    )
    class FakeDB:
        def scalar(self, _query):
            return artifact

    monkeypatch.setattr(league_model, "count_training_eligible_matches", lambda _db, _key: 0)
    status = league_model.get_league_model_status(FakeDB(), "EPL")
    assert status["model_ready"] is False
    assert status["status"] == "blocked_strict_training_evidence"
    assert status["strict_training_eligible_matches"] == 0


def test_prediction_blocks_legacy_artifact_without_strict_training_sample(monkeypatch):
    from types import SimpleNamespace
    from app.services import league_model

    artifact = SimpleNamespace(sample_count=930)
    class FakeDB:
        def scalar(self, _query):
            return artifact

    monkeypatch.setattr(league_model, "count_training_eligible_matches", lambda _db, _key: 0)
    result = league_model.predict_from_league_model(FakeDB(), "EPL", "home", "away")
    assert result["status"] == "blocked"
    assert result["strict_training_eligible_matches"] == 0
    assert result["stored_artifact_sample_count"] == 930


def test_compact_derivation_payload_bounds_detailed_stats_to_date_window():
    from app.services.web_crawler import _compact_derivation_payload

    def row(day):
        return {
            "match_date": day,
            "match_status": "finished",
            "home_team": "Home FC",
            "away_team": "Away FC",
            "result_label": {"home_score": 1, "away_score": 0},
            "postmatch_team_stats": {"shots": {"home": 10, "away": 4}},
            "postmatch_player_stats": [{"player_id": "p1", "team": "Home FC", "minutes": 90}],
        }

    before = _compact_derivation_payload(row("2024-12-31"), "2025-01-01", "2025-12-31")
    within = _compact_derivation_payload(row("2025-06-01"), "2025-01-01", "2025-12-31")
    after = _compact_derivation_payload(row("2026-01-01"), "2025-01-01", "2025-12-31")
    assert before["result_label"]["home_score"] == 1
    assert before["postmatch_team_stats"] == {}
    assert before["postmatch_player_stats"] == []
    assert within["postmatch_team_stats"]["shots"]["home"] == 10
    assert len(within["postmatch_player_stats"]) == 1
    assert after["result_label"]["home_score"] == 1
    assert after["postmatch_team_stats"] == {}
    assert after["postmatch_player_stats"] == []


def test_block_evidence_is_materialized_for_historical_promotion():
    from app.services.crawler_training_bridge import _materialize_block_evidence

    payload = {
        "postmatch_team_stats": {"shots": {"home": 12, "away": 7}},
        "_block_payloads": {
            "16_postmatch_team_stats": {
                "shots": {"home": 10, "away": 6},
                "shots_on_target": {"home": 4, "away": 2},
                "corners": {"home": 5, "away": 3},
                "possession": {"home": 58, "away": 42},
            },
            "17_postmatch_player_stats": {
                "player_rows": [{
                    "player_id": "p1", "name": "Player One",
                    "minutes": 90, "starter": True, "side": "home",
                    "team": "Home FC",
                }],
            },
            "10_lineup": {
                "lineup_confirmed": True,
                "lineup_published_at": "2025-12-09T11:00:00+00:00",
                "starting_xi": {"home": [{"player": "Player One"}]},
            },
        },
    }
    normalized = _materialize_block_evidence(payload)
    assert normalized["postmatch_team_stats"]["shots"]["home"] == 12
    assert normalized["postmatch_team_stats"]["shots_on_target"] == {"home": 4, "away": 2}
    assert normalized["postmatch_team_stats"]["corners"] == {"home": 5, "away": 3}
    assert normalized["postmatch_player_stats"][0]["player_id"] == "p1"
    assert normalized["lineup_confirmed"] is True
    assert "_block_payloads" in normalized


def test_player_stats_team_side_uses_verified_team_ids():
    from app.services.crawler_training_bridge import _normalized_player_match_stats

    rows = _normalized_player_match_stats({
        "home_team": "Home FC", "away_team": "Away FC",
        "home_team_id": "h1", "away_team_id": "a1",
        "postmatch_player_stats": [
            {"player_id": "p1", "name": "Home Player", "team_id": "h1", "minutes": 90, "starter": True},
            {"player_id": "p2", "name": "Away Player", "team_id": "a1", "minutes": 90, "starter": True},
        ],
    })
    assert rows[0]["side"] == "home" and rows[0]["team"] == "Home FC"
    assert rows[1]["side"] == "away" and rows[1]["team"] == "Away FC"


def test_verified_odds_requires_complete_pre_match_european_1x2():
    from datetime import datetime, timezone
    from app.services.crawler_training_bridge import _verified_odds_family

    kickoff = datetime(2025, 12, 9, 20, 0, tzinfo=timezone.utc)
    asian_only = {
        "_odds_quotes": [{
            "market_type": "asian_handicap",
            "captured_at": "2025-12-09T18:00:00+00:00",
            "decimal_odds": {"home": 1.91, "away": 1.95},
        }],
    }
    complete_1x2 = {
        "_odds_quotes": [{
            "market_type": "european_1x2",
            "captured_at": "2025-12-09T18:00:00+00:00",
            "decimal_odds": {"home": 2.1, "draw": 3.2, "away": 3.6},
        }],
    }
    post_kickoff = {
        "_odds_quotes": [{
            "market_type": "european_1x2",
            "captured_at": "2025-12-09T21:00:00+00:00",
            "decimal_odds": {"home": 2.1, "draw": 3.2, "away": 3.6},
        }],
    }
    assert _verified_odds_family(asian_only, kickoff) is False
    assert _verified_odds_family(complete_1x2, kickoff) is True
    assert _verified_odds_family(post_kickoff, kickoff) is False

def test_canonical_fixture_aggregation_combines_evidence_from_sibling_quarantine_rows():
    from types import SimpleNamespace
    from app.services.crawler_training_bridge import _aggregate_canonical_evidence

    anchor = {
        "home_team": "Liverpool",
        "away_team": "Arsenal",
        "is_adult_competition": True,
        "match_status": "finished",
        "postmatch_team_stats": {"shots": {"home": 15, "away": 9}},
        "_source_observations": [{"source": "results-a", "provider": "publisher-a"}],
    }
    sibling = SimpleNamespace(payload={
        "home_team": "Liverpool",
        "away_team": "Arsenal",
        "is_adult_competition": True,
        "postmatch_team_stats": {"corners": {"home": 7, "away": 3}},
        "postmatch_player_stats": [
            {"player_id": "h1", "name": "Home Player", "minutes": 90, "side": "home"}
        ],
        "postmatch_official_lineup": {
            "source_status": "official_postmatch_report",
            "source_url": "https://official.example/report",
            "starting_xi": {
                "home": [{"player_id": f"h{i}"} for i in range(11)],
                "away": [{"player_id": f"a{i}"} for i in range(11)],
            },
        },
        "_source_observations": [{"source": "stats-b", "provider": "publisher-b"}],
    })
    historical_only = SimpleNamespace(payload={
        "home_team": "Liverpool", "away_team": "Arsenal",
        "is_adult_competition": False,
        "postmatch_team_stats": {"possession": {"home": 60, "away": 40}},
    })

    merged = _aggregate_canonical_evidence(
        anchor, [sibling, historical_only], "EPL"
    )
    assert merged["postmatch_team_stats"]["shots"]["home"] == 15
    assert merged["postmatch_team_stats"]["corners"]["away"] == 3
    assert "possession" not in merged["postmatch_team_stats"]
    assert merged["postmatch_player_stats"][0]["player_id"] == "h1"
    assert merged["postmatch_official_lineup"]["source_status"] == "official_postmatch_report"
    assert len(merged["postmatch_official_lineup"]["starting_xi"]["home"]) == 11
    assert {row["source"] for row in merged["_source_observations"]} == {
        "results-a", "stats-b"
    }


def test_materialize_block_evidence_merges_partial_root_and_catalog_blocks():
    from app.services.crawler_training_bridge import _materialize_block_evidence

    payload = {
        "postmatch_player_stats": [
            {"player_id": "p1", "name": "Player One", "minutes": 90, "side": "home"}
        ],
        "derived_team_technical_trends": {
            "shots": {"home": 12, "away": 8}
        },
        "_block_payloads": {
            "07_team_technical_trends": {
                "shots_on_target": {"home": 5, "away": 3},
                "corners": {"home": 6, "away": 4},
                "rolling_possession": {"home": 54, "away": 46},
                "_derived_max_input_match_date": "2026-12-18",
                "_derived_as_of_match_date": "2026-12-20",
            },
            "08_player_form": {
                "player_last10_appearances": {
                    "home": [[{"minutes": 90, "starter": True} for _ in range(5)] for _ in range(8)],
                    "away": [[{"minutes": 85, "starter": True} for _ in range(5)] for _ in range(8)],
                },
                "_derived_max_input_match_date": "2026-12-18",
                "_derived_as_of_match_date": "2026-12-20",
            },
            "17_postmatch_player_stats": {
                "player_rows": [
                    {"player_id": "p1", "name": "Player One", "minutes": 90,
                     "side": "home", "team": "Home FC", "starter": True},
                    {"player_id": "p2", "name": "Player Two", "minutes": 90,
                     "side": "away", "team": "Away FC", "starter": True},
                ]
            },
        },
    }

    merged = _materialize_block_evidence(payload)
    assert merged["derived_team_technical_trends"]["shots"]["home"] == 12
    assert merged["derived_team_technical_trends"]["shots_on_target"]["away"] == 3
    assert merged["derived_player_form"]["player_last10_appearances"]["home"]
    assert len(merged["postmatch_player_stats"]) == 2
    assert merged["postmatch_player_stats"][0]["team"] == "Home FC"
    assert merged["postmatch_player_stats"][1]["player_id"] == "p2"


def test_player_form_snapshots_are_not_concatenated_without_player_identity():
    from app.services.crawler_training_bridge import _merge_evidence_json

    old = {
        "home": [[{"minutes": 90, "starter": True} for _ in range(5)] for _ in range(5)],
        "away": [[{"minutes": 90, "starter": True} for _ in range(5)] for _ in range(5)],
    }
    new = {
        "home": [[{"minutes": 80, "starter": True} for _ in range(5)] for _ in range(5)],
        "away": [[{"minutes": 80, "starter": True} for _ in range(5)] for _ in range(5)],
    }
    merged = _merge_evidence_json(old, new, "player_last10_appearances")
    assert len(merged["home"]) == 5
    assert len(merged["away"]) == 5

    more_complete = {
        "home": [[{"minutes": 90, "starter": True} for _ in range(5)] for _ in range(8)],
        "away": [[{"minutes": 90, "starter": True} for _ in range(5)] for _ in range(8)],
    }
    selected = _merge_evidence_json(old, more_complete, "player_last10_appearances")
    assert len(selected["home"]) == 8
    assert len(selected["away"]) == 8


def test_partial_canonical_evidence_stays_quarantined_without_mutating_history(monkeypatch):
    from datetime import datetime, timezone
    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import sessionmaker
    from app.database import Base
    from app.models_history import HistoricalMatchRecord
    from app.services import crawler_training_bridge as bridge
    from app.services.web_crawler import CrawlerRecord, _identity_team
    from app.leagues import get_league
    from app.services.data_catalog import DATA_BLOCKS

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    monkeypatch.setattr(bridge, "SessionLocal", factory)

    kickoff = datetime(2026, 12, 20, 15, 0, tzinfo=timezone.utc)
    league = get_league("EPL")
    dataset_key = league["dataset"]
    home, away = "Liverpool", "Arsenal"
    home_key, away_key = _identity_team(home, "EPL"), _identity_team(away, "EPL")
    legacy_id = (
        f"{str(dataset_key).lower().replace('_', '-')}:"
        f"2026-12-20:{home_key}:{away_key}"
    )
    canonical = f"EPL:2026-12-20:{home_key}:{away_key}"
    blocks = {key: {} for key in DATA_BLOCKS}

    with factory() as db:
        history = HistoricalMatchRecord(
            league_key="EPL", dataset_key=dataset_key,
            provider_match_id=legacy_id, kickoff_utc=kickoff,
            home_team_id="home-id", home_team=home,
            away_team_id="away-id", away_team=away,
            home_score=1, away_score=0, match_status="finished",
            source="official_import", evidence_status="official_confirmed",
            validation_status="accepted", training_eligible=False,
            quarantine_reasons=[], record_fingerprint="a" * 64,
            raw_record={}, observed_at=kickoff,
        )
        crawler = CrawlerRecord(
            league_key="EPL", source_name="ESPN",
            source_url="https://www.espn.com/soccer/",
            source_record_id="fixture-2026-12-20",
            canonical_match_key=canonical, canonical_identity_checked=True,
            status="quarantined", quality_score=90, reasons=[],
            reviewed_at=kickoff,
            review_note="Evidence remains in quarantine; history write is deferred until all six strict evidence families pass.",
            payload={
                "is_adult_competition": True,
                "competition": "Premier League",
                "home_team": home, "away_team": away,
                "kickoff_utc": kickoff.isoformat(),
                "kickoff_precision": "provider_exact",
                "match_status": "finished",
                "result_label": {"home_score": 1, "away_score": 0},
                "_block_payloads": blocks,
                "_source_observations": [],
            },
            pulled_at=kickoff,
        )
        db.add_all([history, crawler])
        db.commit()
        crawler_id = crawler.id

    result = bridge.promote_completed_crawler_history("EPL", max_records=50)
    assert result["history_promoted"] == 0
    assert result["history_partial_enrichment"] == 1

    with factory() as db:
        saved = db.scalar(select(HistoricalMatchRecord).where(
            HistoricalMatchRecord.league_key == "EPL",
            HistoricalMatchRecord.provider_match_id == legacy_id,
        ))
        quarantined = db.get(CrawlerRecord, crawler_id)
        assert saved is not None
        assert saved.training_eligible is False
        # Partial evidence remains in crawler quarantine until the complete
        # strict evidence gate passes; it must not mutate the history row.
        assert saved.validation_status == "accepted"
        assert saved.raw_record == {}
        assert quarantined.status == "quarantined"


def test_history_merge_fills_missing_fields_and_records_conflicts_without_overwrite():
    from app.services.crawler_training_bridge import _merge_nonempty_json

    conflicts = []
    old = {
        "postmatch_team_stats": {
            "shots": {"home": 14},
            "corners": {"home": 6, "away": 4},
        },
        "source_observations": [{"source": "historical-import", "observed_at": "2026-12-01T00:00:00+00:00"}],
    }
    incoming = {
        "postmatch_team_stats": {
            "shots": {"away": 9},
            "corners": {"home": 7, "away": 4},
        },
        "source_observations": [{"source": "crawler-feed", "observed_at": "2026-12-20T10:00:00+00:00"}],
    }
    merged = _merge_nonempty_json(
        old, incoming, conflicts=conflicts,
        incoming_source="crawler-feed",
        incoming_source_url="https://example.com/match",
        observed_at="2026-12-20T10:00:00+00:00",
    )
    assert merged["postmatch_team_stats"]["shots"] == {"home": 14, "away": 9}
    assert merged["postmatch_team_stats"]["corners"] == {"home": 6, "away": 4}
    assert len(merged["source_observations"]) == 2
    assert any(
        item["field"] == "postmatch_team_stats.corners.home"
        and item["existing_value"] == 6
        and item["incoming_value"] == 7
        and item["incoming_source"] == "crawler-feed"
        and item["observed_at"] == "2026-12-20T10:00:00+00:00"
        for item in conflicts
    )


def test_identity_verified_fixture_without_score_is_saved_as_non_trainable_partial():
    from datetime import datetime, timezone
    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import sessionmaker
    from app.database import Base
    from app.models_history import HistoricalMatchRecord
    from app.services.crawler_training_bridge import _persist_identity_verified_partial
    from app.services.web_crawler import CrawlerRecord

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    kickoff = datetime(2026, 12, 20, 15, 0, tzinfo=timezone.utc)
    canonical = "EPL:2026-12-20:liverpool:arsenal"
    payload = {
        "is_adult_competition": True,
        "match_status": "finished",
        "home_team": "Liverpool",
        "away_team": "Arsenal",
        "_block_payloads": {"16_postmatch_team_stats": {"shots": {"home": 12, "away": 8}}},
        "_source_observations": [{"source": "stats-provider", "observed_at": kickoff.isoformat()}],
    }
    with factory() as db:
        crawler = CrawlerRecord(
            league_key="EPL", source_name="stats-provider",
            source_url="https://example.com/match",
            source_record_id="fixture-1", canonical_match_key=canonical,
            canonical_identity_checked=True, status="quarantined",
            quality_score=90, reasons=[], payload=payload, pulled_at=kickoff,
        )
        db.add(crawler)
        db.flush()
        saved = _persist_identity_verified_partial(
            db, "EPL", "epl", crawler, payload, canonical,
            "Liverpool", "Arsenal", "liverpool", "arsenal", kickoff,
            reason="verified_final_score_missing",
        )
        assert saved is True
        db.commit()
        record = db.scalar(select(HistoricalMatchRecord).where(
            HistoricalMatchRecord.league_key == "EPL",
            HistoricalMatchRecord.provider_match_id.startswith("crawler:"),
        ))
        assert record is not None
        assert record.home_score is None and record.away_score is None
        assert record.training_eligible is False
        assert record.validation_status == "quarantined"
        assert record.raw_record["identity_verified"] is True
        assert record.raw_record["canonical_data_blocks"]["16_postmatch_team_stats"]
        assert "verified_final_score_missing" in record.quarantine_reasons


def test_legacy_canonical_data_blocks_are_materialized_for_training_without_inventing_evidence():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from app.services.league_model import _compact_training_raw_record, _training_data_quality

    kickoff = datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)
    form = {
        "_derived_max_input_match_date": "2026-12-18",
        "_derived_as_of_match_date": "2026-12-20",
        "player_last10_appearances": {
            "home": [[{"minutes": 90, "starter": True} for _ in range(5)] for _ in range(8)],
            "away": [[{"minutes": 90, "starter": True} for _ in range(5)] for _ in range(8)],
        },
    }
    raw = {
        "canonical_data_blocks": {
            "16_postmatch_team_stats": {
                "shots": {"home": 14, "away": 10},
                "shots_on_target": {"home": 5, "away": 3},
                "corners": {"home": 6, "away": 4},
                "possession": {"home": 55, "away": 45},
            },
            "08_player_form": form,
            "10_lineup": {
                "lineup_confirmed": True,
                "lineup_published_at": "2026-12-21T12:00:00+00:00",
                "starting_xi": {
                    "home": [{"player_id": f"h-{n}"} for n in range(11)],
                    "away": [{"player_id": f"a-{n}"} for n in range(11)],
                },
                "availability_report": {
                    "source_status": "third_party_reported",
                    "observed_at": "2026-12-21T12:30:00+00:00",
                    "teams": {
                        "home": {"status": "third_party_reported"},
                        "away": {"status": "third_party_reported"},
                    },
                },
            },
            "14_odds": {
                "verified_quotes": [{
                    "market_type": "european_1x2",
                    "bookmaker": "Bookmaker A",
                    "source_quote_timestamp": "2026-12-21T10:00:00+00:00",
                    "decimal_odds": {"home": 2.1, "draw": 3.2, "away": 3.5},
                }],
            },
        },
        "postmatch_player_stats": [
            {
                "player_id": f"{side}-{n}", "name": f"{side} player {n}",
                "team": "Home FC" if side == "H" else "Away FC",
                "side": side, "minutes": 90, "starter": True,
            }
            for side in ("H", "A") for n in range(11)
        ],
    }
    compact = _compact_training_raw_record(raw)
    assert compact["postmatch_team_stats"]["shots"]["home"] == 14
    assert compact["pre_match_player_form"]["player_last10_appearances"]["home"]
    assert compact["pre_match_lineup"]["lineup_confirmed"] is True
    assert compact["pre_match_availability"]["teams"]["away"]["status"] == "third_party_reported"
    assert compact["pre_match_odds_quotes"][0]["source_quote_timestamp"] == "2026-12-21T10:00:00+00:00"

    record = SimpleNamespace(
        kickoff_utc=kickoff, home_team_id="home", away_team_id="away",
        home_score=2, away_score=1, raw_record=compact,
    )
    eligible, family_count = _training_data_quality(record)
    assert eligible is True
    assert family_count == 6


def test_legacy_block_odds_after_kickoff_and_empty_lineup_are_not_promoted():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from app.services.league_model import _compact_training_raw_record, _training_data_quality

    raw = _compact_training_raw_record({
        "canonical_data_blocks": {
            "10_lineup": {},
            "14_odds": {
                "verified_quotes": [{
                    "market_type": "european_1x2",
                    "bookmaker": "Bookmaker A",
                    "source_quote_timestamp": "2026-12-21T16:00:00+00:00",
                    "decimal_odds": {"home": 2.1, "draw": 3.2, "away": 3.5},
                }],
            },
        },
    })
    record = SimpleNamespace(
        kickoff_utc=datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc),
        home_team_id="home", away_team_id="away", home_score=1, away_score=0,
        raw_record=raw,
    )
    eligible, _ = _training_data_quality(record)
    assert eligible is False
    assert raw.get("pre_match_lineup") is None


def test_postmatch_archive_capture_accepts_only_pre_kickoff_bookmaker_quote_time():
    from datetime import datetime, timezone
    from app.services.crawler_training_bridge import _verified_archive_quote_timestamp

    kickoff = datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)
    captured_after_match = datetime(2026, 12, 21, 18, 0, tzinfo=timezone.utc)
    assert _verified_archive_quote_timestamp(
        {"source_quote_timestamp": "2026-12-21T14:30:00+00:00"},
        captured_after_match, kickoff,
    ) == "2026-12-21T14:30:00+00:00"
    assert _verified_archive_quote_timestamp(
        {}, captured_after_match, kickoff,
    ) is None
    assert _verified_archive_quote_timestamp(
        {"source_quote_timestamp": "2026-12-21T15:05:00+00:00"},
        captured_after_match, kickoff,
    ) is None
