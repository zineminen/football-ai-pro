import pytest
"""Regression tests for server-side automatic Sportradar validation."""

from datetime import datetime, timezone

from fastapi.testclient import TestClient

from app.main import app
from app.config import settings

client = TestClient(app)


def test_automatic_validation_status_is_read_only():
    response = client.get("/v1/providers/sportradar/auto-check/status")
    assert response.status_code == 200
    body = response.json()
    assert body["enabled"] is True
    assert body["total"] == 16  # eight configured adult leagues + eight half-time summary backfills
    assert isinstance(body["results"], list)


def test_automatic_validation_page_does_not_require_browser_runner():
    response = client.get("/v1/providers/sportradar/batch-check/page")
    assert response.status_code == 200
    assert "服务端自动验证状态" in response.text
    assert "服务器自动检查" in response.text
    assert "localStorage" not in response.text
    assert "开始 / 继续自动验证" not in response.text


def test_automatic_validation_runner_targets_configured_adult_leagues():
    import app.providers.sportradar_batch as automatic

    assert automatic.AUTO_LEAGUES == [
        "EPL",
        "LALIGA",
        "SERIE_A",
        "BUNDESLIGA",
        "LIGUE_1",
        "J_LEAGUE",
        "A_LEAGUE_MEN",
        "EFL_CHAMPIONSHIP",
    ]
    assert automatic.CHECKS_PER_LEAGUE == 1
    assert 1.0 <= automatic.REQUEST_GAP_SECONDS < 2.0  # Sportradar trial default is 1 QPS
    assert automatic.MAX_HISTORY_PER_LEAGUE == 1000
    assert automatic.MAX_SUMMARY_FALLBACK_PER_LEAGUE == 0
    assert automatic.CYCLE_GAP_SECONDS >= 24 * 60 * 60



def test_historical_season_rotation_is_restart_safe_and_daily():
    from datetime import datetime, timezone
    import app.providers.sportradar_batch as automatic

    day_zero = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    day_one = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)
    day_two = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
    first = automatic._season_rotation_index(3, day_zero)
    assert first == 2  # start at the oldest catalog item immediately
    assert automatic._season_rotation_index(3, day_zero) == first
    assert automatic._season_rotation_index(3, day_one) == 1
    assert automatic._season_rotation_index(3, day_two) == 0
    assert automatic._season_rotation_index(3, datetime(2026, 12, 30, tzinfo=timezone.utc)) == 2
    assert automatic._season_rotation_index(1, day_one) == 0


def test_one_shot_collection_endpoint_rejects_invalid_token(monkeypatch):
    monkeypatch.setattr(settings, "sportradar_test_token", "expected-secret")
    monkeypatch.setattr(settings, "sportradar_api_key", "configured-provider-key")
    response = client.post(
        "/v1/providers/sportradar/auto-check/run",
        headers={"X-Collection-Token": "incorrect-secret"},
    )
    assert response.status_code == 401
    assert response.json()["detail"]["status"] == "unauthorized"



def test_one_shot_collection_endpoint_runs_leagues_and_reports_failures(monkeypatch):
    import app.providers.sportradar_batch as automatic

    monkeypatch.setattr(settings, "sportradar_test_token", "expected-secret")
    monkeypatch.setattr(settings, "sportradar_api_key", "configured-provider-key")
    monkeypatch.setattr(automatic, "AUTO_LEAGUES", ["EPL", "LALIGA"])
    processed = []

    async def fake_run_league(league):
        processed.append(league)
        automatic._state["results"].append({
            "league_key": league,
            "check": "schedule_sample",
            "status": "accessible",
        })
        return True

    monkeypatch.setattr(automatic, "_run_league", fake_run_league)
    response = client.post(
        "/v1/providers/sportradar/auto-check/run",
        headers={"X-Collection-Token": "expected-secret"},
    )
    body = response.json()
    assert response.status_code == 200
    assert processed == ["EPL", "LALIGA"]
    assert body["status"] == "completed"
    assert body["leagues_processed"] == 2
    assert body["failed_checks"] == []



def test_upcoming_fixture_candidates_require_confirmed_future_adult_schedule_rows():
    from datetime import datetime, timezone
    import app.providers.sportradar_batch as automatic

    now = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    schedule = {
        "generated_at": "2026-12-27T11:59:00Z",
        "matches": [
            {
                "sport_event_id": "sr:sport_event:1001",
                "start_time": "2026-12-27T14:00:00Z",
                "start_time_confirmed": True,
                "status": "not_started",
                "competitors": [
                    {"id": "sr:competitor:1", "name": "Home A", "qualifier": "home"},
                    {"id": "sr:competitor:2", "name": "Away A", "qualifier": "away"},
                ],
            },
            {
                "sport_event_id": "sr:sport_event:1002",
                "start_time": "2026-12-27T15:00:00Z",
                "start_time_confirmed": False,
                "status": "not_started",
                "competitors": [
                    {"id": "sr:competitor:3", "name": "Home B", "qualifier": "home"},
                    {"id": "sr:competitor:4", "name": "Away B", "qualifier": "away"},
                ],
            },
            {
                "sport_event_id": "sr:sport_event:1003",
                "start_time": "2026-12-27T10:00:00Z",
                "start_time_confirmed": True,
                "status": "not_started",
                "competitors": [
                    {"id": "sr:competitor:5", "name": "Home C", "qualifier": "home"},
                    {"id": "sr:competitor:6", "name": "Away C", "qualifier": "away"},
                ],
            },
        ],
    }
    result = automatic._upcoming_fixture_candidates(schedule, now=now)
    assert len(result) == 1
    assert result[0]["sport_event_id"] == "sr:sport_event:1001"
    assert result[0]["home_team_id"] == "sr:competitor:1"
    assert result[0]["away_team_id"] == "sr:competitor:2"


def test_recent_baseline_snapshot_prevents_duplicate_model_runs():
    from types import SimpleNamespace
    from app.providers.sportradar_batch import _has_recent_baseline_snapshot

    snapshots = [
        SimpleNamespace(payload={
            "snapshot_scope": "pre_match_baseline",
            "sport_event_id": "sr:sport_event:1001",
        }),
    ]
    assert _has_recent_baseline_snapshot(snapshots, "sr:sport_event:1001") is True
    assert _has_recent_baseline_snapshot(snapshots, "sr:sport_event:1002") is False
    assert _has_recent_baseline_snapshot(
        [SimpleNamespace(payload={"snapshot_scope": "partial_match_feeds"})],
        "sr:sport_event:1001",
    ) is False


def test_collection_retrains_outdated_artifact_for_multimarket_version(monkeypatch):
    import app.providers.sportradar_batch as automatic

    class ExistingArtifact:
        model_version = "fapro-softmax-1.1-handicap"
        sample_count = 167
        artifact = {}

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def scalar(self, statement):
            return ExistingArtifact()

        def scalars(self, statement):
            return []

    monkeypatch.setattr(automatic, "SessionLocal", lambda: FakeSession())
    monkeypatch.setattr(automatic, "_train_league_model_sync", lambda league: {
        "status": "trained", "model_version": automatic.MODEL_VERSION, "sample_count": 167,
    })
    result = automatic._train_existing_league_history("EPL", "page_already_audited")
    assert result["status"] == "trained"
    assert result["model_version"] == automatic.MODEL_VERSION


def test_upcoming_only_refresh_runs_without_historical_backfill(monkeypatch):
    import app.providers.sportradar_batch as automatic

    monkeypatch.setattr(settings, "sportradar_test_token", "expected-secret")
    monkeypatch.setattr(settings, "sportradar_api_key", "configured-provider-key")
    monkeypatch.setattr(automatic, "AUTO_LEAGUES", ["EPL", "LALIGA"])

    class FakeClient:
        async def fetch_season_schedule(self, season_id, limit=1000, start=0):
            return {"matches": [], "returned_match_count": 0}

    monkeypatch.setattr(automatic, "SportradarClient", FakeClient)
    monkeypatch.setattr(
        automatic,
        "_persist_upcoming_predictions",
        lambda league, schedule: {
            "fixtures_considered": 3,
            "baseline_snapshots_created": 1,
            "model_runs_completed": 1,
            "model_runs_blocked": 0,
        },
    )
    response = client.post(
        "/v1/providers/sportradar/auto-check/upcoming/run",
        headers={"X-Collection-Token": "expected-secret"},
    )
    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "completed"
    assert body["leagues_processed"] == 2
    assert body["upcoming_fixtures_considered"] == 6
    assert body["baseline_snapshots_created"] == 2
    assert body["model_runs_completed"] == 2
    assert "does not fetch historical event summaries" in body["note"]


def test_scheduled_enrichment_returns_without_provider_calls_when_no_fixtures(monkeypatch):
    import app.providers.sportradar_batch as automatic

    monkeypatch.setattr(settings, "sportradar_test_token", "expected-secret")
    monkeypatch.setattr(settings, "sportradar_api_key", "configured-provider-key")
    monkeypatch.setattr(automatic, "_upcoming_enrichment_matches", lambda: [])
    class UnexpectedClient:
        def __init__(self):
            raise AssertionError("No fixtures means no upstream requests")
    monkeypatch.setattr(automatic, "SportradarClient", UnexpectedClient)

    response = client.post(
        "/v1/providers/sportradar/enrichment/run",
        headers={"X-Collection-Token": "expected-secret"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "no_upcoming_fixtures"
    assert response.json()["snapshots_created"] == 0


def test_scheduled_enrichment_collects_only_lineups_and_injuries_for_one_verified_fixture(monkeypatch):
    import app.providers.sportradar_batch as automatic

    monkeypatch.setattr(settings, "sportradar_test_token", "expected-secret")
    monkeypatch.setattr(settings, "sportradar_api_key", "configured-provider-key")
    monkeypatch.setattr(automatic, "REQUEST_GAP_SECONDS", 0)
    monkeypatch.setattr(automatic, "_upcoming_enrichment_matches", lambda: [{
        "match_id": 987654,
        "league_key": "EPL",
        "sport_event_id": "sr:sport_event:72221518",
        "home_team": "Home",
        "away_team": "Away",
        "kickoff_utc": "2026-12-28T14:00:00+00:00",
    }])

    calls = []
    class FakeClient:
        async def fetch_season_missing_players(self, season_id):
            calls.append(("injuries", season_id))
            return {"status": "accessible", "generated_at": "2026-12-27T00:00:00Z", "record_count": 2}
        async def fetch_event_lineups(self, event_id):
            calls.append(("lineups", event_id))
            return {"status": "accessible", "generated_at": "2026-12-27T00:00:00Z", "lineups_confirmed": False}
        async def fetch_prematch_odds(self, event_id):
            calls.append(("odds", event_id))
            return {"status": "accessible", "generated_at": "2026-12-27T00:00:00Z", "market_count": 3}

    monkeypatch.setattr(automatic, "SportradarClient", FakeClient)
    saved = []
    def persist(match_id, source, payload):
        saved.append((match_id, source))
        return len(saved)
    monkeypatch.setattr(automatic, "_persist_match_enrichment", persist)

    response = client.post(
        "/v1/providers/sportradar/enrichment/run",
        headers={"X-Collection-Token": "expected-secret"},
    )
    body = response.json()
    assert response.status_code == 200
    assert body["fixtures_selected"] == 1
    assert body["fixtures_enriched"] == 0  # Neither feed contains usable fixture-specific data.
    assert body["snapshots_created"] == 2
    assert body["results"][0]["sections"]["season_missing_players"]["usable"] is False
    assert body["results"][0]["sections"]["season_missing_players"]["scope_status"] == "provider_team_list_missing"
    assert body["results"][0]["sections"]["event_lineups"]["usable"] is False
    assert [x[0] for x in calls] == ["injuries", "lineups"]
    assert len(saved) == 2
    assert body["results"][0]["sections"]["event_lineups"]["lineups_confirmed"] is False
    assert "audit-only" in body["prediction_scope"]



def test_backfill_half_time_prioritizes_newest_unchecked_match(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import app.providers.sportradar_batch as automatic

    newest = SimpleNamespace(
        kickoff_utc=datetime(2026, 12, 27, tzinfo=timezone.utc),
        provider_match_id="sr:sport_event:newest",
        home_team_id="sr:competitor:1",
        away_team_id="sr:competitor:2",
        home_score=2,
        away_score=0,
        raw_record={},
    )
    older = SimpleNamespace(
        kickoff_utc=datetime(2026, 12, 27, tzinfo=timezone.utc),
        provider_match_id="sr:sport_event:older",
        home_team_id="sr:competitor:3",
        away_team_id="sr:competitor:4",
        home_score=1,
        away_score=0,
        raw_record={},
    )

    class FakeSession:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def scalars(self, statement):
            compiled = str(statement)
            assert "ORDER BY historical_match_records.kickoff_utc DESC" in compiled
            assert "historical_match_records.id DESC" in compiled
            return [newest, older]

    class FakeClient:
        def __init__(self): self.requested_path = None
        async def _get_json(self, path):
            self.requested_path = path
            return None

    client = FakeClient()
    monkeypatch.setattr(automatic, "SessionLocal", lambda: FakeSession())

    async def invoke(league, check_name, fn):
        assert check_name == "historical_half_time_backfill"
        return await fn()

    monkeypatch.setattr(automatic, "_invoke", invoke)
    result = asyncio.run(automatic._backfill_half_time_history("EPL", client))

    assert result["status"] == "summary_fetch_failed"
    assert result["event_id"] == "sr:sport_event:newest"
    assert client.requested_path == "sport_events/sr:sport_event:newest/summary"


def test_backfill_selects_half_time_complete_match_when_team_statistics_missing(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import app.providers.sportradar_batch as automatic

    candidate = SimpleNamespace(
        kickoff_utc=datetime(2026, 12, 27, tzinfo=timezone.utc),
        provider_match_id="sr:sport_event:stats-only",
        home_team_id="sr:competitor:1",
        away_team_id="sr:competitor:2",
        home_score=1,
        away_score=0,
        raw_record={
            "half_time_home_score": 1,
            "half_time_away_score": 0,
            "team_statistics_status": "unavailable",
        },
    )
    class FakeSession:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def scalars(self, statement): return [candidate]
    monkeypatch.setattr(automatic, "SessionLocal", lambda: FakeSession())

    class FakeClient:
        async def _get_json(self, path):
            assert path.endswith("/summary")
            return None

    async def invoke(league, check_name, fn):
        return None
    monkeypatch.setattr(automatic, "_invoke", invoke)
    result = asyncio.run(automatic._backfill_half_time_history("EPL", FakeClient()))
    assert result["status"] == "summary_fetch_failed"
    assert result["event_id"] == "sr:sport_event:stats-only"


def test_half_time_backfill_batch_collects_two_successes_and_stops(monkeypatch):
    import asyncio
    import app.providers.sportradar_batch as automatic

    calls = []
    outcomes = [
        {"status": "half_time_backfilled", "event_id": "event-new"},
        {"status": "period_scores_unavailable", "event_id": "event-next"},
    ]

    async def fake_backfill(league, client):
        calls.append((league, client))
        return outcomes[len(calls) - 1]

    monkeypatch.setattr(automatic, "_backfill_half_time_history", fake_backfill)
    client = object()
    results = asyncio.run(automatic._backfill_half_time_history_batch("EPL", client, limit=2))

    assert [item["status"] for item in results] == [
        "half_time_backfilled",
        "period_scores_unavailable",
    ]
    assert len(calls) == 2
    assert all(league == "EPL" and used_client is client for league, used_client in calls)


def test_half_time_backfill_batch_stops_after_failed_fetch(monkeypatch):
    import asyncio
    import app.providers.sportradar_batch as automatic

    calls = []

    async def fake_backfill(league, client):
        calls.append(league)
        return {"status": "summary_fetch_failed", "event_id": "event-new"}

    monkeypatch.setattr(automatic, "_backfill_half_time_history", fake_backfill)
    results = asyncio.run(automatic._backfill_half_time_history_batch("EPL", object(), limit=2))

    assert len(results) == 1
    assert results[0]["status"] == "summary_fetch_failed"
    assert calls == ["EPL"]


def test_backfill_half_time_appends_only_matching_official_summary(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import app.providers.sportradar_batch as automatic

    candidate = SimpleNamespace(
        kickoff_utc=datetime(2026, 12, 27, tzinfo=timezone.utc),
        provider_match_id="sr:sport_event:1001",
        home_team_id="sr:competitor:1",
        away_team_id="sr:competitor:2",
        home_score=2,
        away_score=1,
        raw_record={},
    )
    class FakeSession:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def scalars(self, statement): return [candidate]
    monkeypatch.setattr(automatic, "SessionLocal", lambda: FakeSession())
    payload = {
        "sport_event": {
            "id": "sr:sport_event:1001",
            "start_time": "2026-12-20T16:30:00Z",
            "sport_event_context": {"competition": {"id": "sr:competition:17"}},
            "competitors": [
                {"id": "sr:competitor:1", "name": "Home FC", "qualifier": "home"},
                {"id": "sr:competitor:2", "name": "Away FC", "qualifier": "away"},
            ],
        },
        "sport_event_status": {
            "status": "closed", "home_score": 2, "away_score": 1,
            "period_scores": [
                {"number": 1, "home_score": 1, "away_score": 0},
                {"number": 2, "home_score": 1, "away_score": 1},
            ],
        },
        "statistics": {"totals": {"competitors": [
            {"id": "sr:competitor:1", "qualifier": "home", "statistics": {"shots_total": 12, "corner_kicks": 5}},
            {"id": "sr:competitor:2", "qualifier": "away", "statistics": {"shots_total": 7, "corner_kicks": 2}},
        ]}},
    }
    async def invoke(league, check_name, fn):
        assert check_name == "historical_half_time_backfill"
        return payload
    monkeypatch.setattr(automatic, "_invoke", invoke)
    saved = []
    def persist(db, results):
        saved.extend(results)
        return {"inserted": 1, "already_present": 0}
    monkeypatch.setattr(automatic, "persist_historical_import", persist)
    result = asyncio.run(automatic._backfill_half_time_history("EPL", object()))
    assert result["status"] == "half_time_backfilled"
    assert result["half_time_home_score"] == 1
    assert result["half_time_away_score"] == 0
    assert saved[0]["record"]["team_statistics_status"] == "available"
    assert saved[0]["record"]["team_statistics"]["home"]["shots_total"] == 12
    assert saved[0]["record"]["team_statistics"]["away"]["corner_kicks"] == 2
    assert saved[0]["record"]["half_time_home_score"] == 1


def test_backfill_half_time_rejects_final_score_mismatch(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import app.providers.sportradar_batch as automatic

    candidate = SimpleNamespace(
        kickoff_utc=datetime(2026, 12, 27, tzinfo=timezone.utc),
        provider_match_id="sr:sport_event:1001",
        home_team_id="sr:competitor:1",
        away_team_id="sr:competitor:2",
        home_score=2,
        away_score=1,
        raw_record={},
    )
    class FakeSession:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def scalars(self, statement): return [candidate]
    monkeypatch.setattr(automatic, "SessionLocal", lambda: FakeSession())
    payload = {
        "sport_event": {
            "id": "sr:sport_event:1001",
            "start_time": "2026-12-20T16:30:00Z",
            "sport_event_context": {"competition": {"id": "sr:competition:17"}},
            "competitors": [
                {"id": "sr:competitor:1", "name": "Home FC", "qualifier": "home"},
                {"id": "sr:competitor:2", "name": "Away FC", "qualifier": "away"},
            ],
        },
        "sport_event_status": {
            "status": "closed", "home_score": 3, "away_score": 1,
            "period_scores": [{"number": 1, "home_score": 1, "away_score": 0}],
        },
    }
    async def invoke(league, check_name, fn): return payload
    monkeypatch.setattr(automatic, "_invoke", invoke)
    monkeypatch.setattr(automatic, "_persist_history", lambda *args: (_ for _ in ()).throw(AssertionError("must not persist mismatch")))
    result = asyncio.run(automatic._backfill_half_time_history("EPL", object()))
    assert result["status"] == "summary_identity_or_result_mismatch"



def test_backfill_skips_events_already_checked_without_period_coverage(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import app.providers.sportradar_batch as automatic

    checked = SimpleNamespace(
        kickoff_utc=datetime(2026, 12, 27, tzinfo=timezone.utc),
        provider_match_id="sr:sport_event:1001",
        home_team_id="sr:competitor:1",
        away_team_id="sr:competitor:2",
        home_score=2,
        away_score=1,
        raw_record={
            "half_time_backfill_checked_at": "2026-12-27T00:00:00Z",
            "team_statistics_backfill_checked_at": "2026-12-27T00:00:00Z",
            "player_statistics_backfill_checked_at": "2026-12-27T00:00:00Z",
            "match_context_backfill_checked_at": "2026-12-27T00:00:00Z",
        },
    )
    class FakeSession:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def scalars(self, statement): return [checked]
    monkeypatch.setattr(automatic, "SessionLocal", lambda: FakeSession())
    async def no_call(*args, **kwargs):
        raise AssertionError("checked event must not trigger another provider request")
    monkeypatch.setattr(automatic, "_invoke", no_call)
    result = asyncio.run(automatic._backfill_half_time_history("EPL", object()))
    assert result["status"] == "no_missing_history_enrichment_candidate"



def test_scheduled_enrichment_selects_at_most_one_fixture_globally(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    import app.providers.sportradar_batch as automatic

    now = datetime.now(timezone.utc)
    rows = [
        SimpleNamespace(
            id=index + 1,
            league_key=league,
            kickoff_utc=now + timedelta(hours=index + 1),
            provider_match_id=f"sr:sport_event:{1000 + index}",
            home_team=f"Home {league}",
            away_team=f"Away {league}",
        )
        for index, league in enumerate(automatic.AUTO_LEAGUES)
    ]
    class FakeSession:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def scalars(self, statement):
            return type("Rows", (), {"all": lambda self: rows})()
    monkeypatch.setattr(automatic, "SessionLocal", lambda: FakeSession())
    selected = automatic._upcoming_enrichment_matches()
    assert len(selected) == 1
    assert selected[0]["league_key"] in automatic.AUTO_LEAGUES



def test_enrichment_rotation_changes_each_six_hour_slot():
    from datetime import datetime, timezone
    import app.providers.sportradar_batch as automatic

    first = datetime(2026, 12, 28, 0, 5, tzinfo=timezone.utc)
    second = datetime(2026, 12, 28, 6, 5, tzinfo=timezone.utc)
    third = datetime(2026, 12, 28, 12, 5, tzinfo=timezone.utc)
    assert automatic._enrichment_rotation_start(second) == (
        automatic._enrichment_rotation_start(first) + 1
    ) % len(automatic.AUTO_LEAGUES)
    assert automatic._enrichment_rotation_start(third) == (
        automatic._enrichment_rotation_start(first) + 2
    ) % len(automatic.AUTO_LEAGUES)


def test_existing_history_retrains_when_verified_sample_count_grows(monkeypatch):
    from types import SimpleNamespace
    import app.providers.sportradar_batch as automatic

    existing = SimpleNamespace(
        league_key="EPL",
        status="ready",
        model_version=automatic.MODEL_VERSION,
        artifact={
            "home_goal_weights": [1, 2, 3, 4, 5],
            "away_goal_weights": [1, 2, 3, 4, 5],
            "total_goal_weights": [1, 2, 3, 4, 5, 6, 7],
            "half_time_full_time_sample_count": 0,
        },
        metrics={"training_epochs": automatic.TRAINING_EPOCHS},
        sample_count=2,
    )
    records = [
        SimpleNamespace(
            id=index,
            provider_match_id=f"sr:sport_event:{index}",
            home_team_id=f"home-{index}",
            away_team_id=f"away-{index}",
            home_score=1,
            away_score=0,
            raw_record={},
        )
        for index in range(3)
    ]
    class FakeSession:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def scalar(self, statement): return existing
        def scalars(self, statement):
            return records
    monkeypatch.setattr(automatic, "SessionLocal", lambda: FakeSession())
    trained = []
    monkeypatch.setattr(automatic, "_train_league_model_sync", lambda league: trained.append(league) or {"status": "trained"})
    result = automatic._train_existing_league_history("EPL", "new_verified_sample")
    assert result["status"] == "trained"
    assert trained == ["EPL"]


def test_saved_prediction_refreshes_when_model_version_changes():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from app.providers.sportradar_batch import _prediction_needs_refresh

    latest_run = SimpleNamespace(
        status="completed",
        model_version="fapro-softmax-1.1-handicap",
        started_at=datetime(2026, 12, 27, 9, 0, tzinfo=timezone.utc),
    )
    artifact = SimpleNamespace(
        status="ready",
        model_version="fapro-softmax-1.2-multimarket",
        trained_at=datetime(2026, 12, 27, 10, 0, tzinfo=timezone.utc),
    )
    assert _prediction_needs_refresh(latest_run, artifact) is True


def test_saved_prediction_refreshes_when_same_version_was_retrained_later():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from app.providers.sportradar_batch import _prediction_needs_refresh

    latest_run = SimpleNamespace(
        status="completed",
        model_version="fapro-softmax-1.2-multimarket",
        started_at=datetime(2026, 12, 27, 9, 0, tzinfo=timezone.utc),
    )
    artifact = SimpleNamespace(
        status="ready",
        model_version="fapro-softmax-1.2-multimarket",
        trained_at=datetime(2026, 12, 27, 10, 0, tzinfo=timezone.utc),
    )
    assert _prediction_needs_refresh(latest_run, artifact) is True


def test_saved_prediction_is_not_repeated_when_current_artifact_was_used():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from app.providers.sportradar_batch import _prediction_needs_refresh

    latest_run = SimpleNamespace(
        status="completed",
        model_version="fapro-softmax-1.2-multimarket",
        started_at=datetime(2026, 12, 27, 11, 0, tzinfo=timezone.utc),
    )
    artifact = SimpleNamespace(
        status="ready",
        model_version="fapro-softmax-1.2-multimarket",
        trained_at=datetime(2026, 12, 27, 10, 0, tzinfo=timezone.utc),
    )
    assert _prediction_needs_refresh(latest_run, artifact) is False


def test_season_catalog_filters_youth_and_sorts_newest_first():
    import app.providers.sportradar_batch as automatic
    rows = automatic._eligible_adult_seasons([
        {"id": "sr:season:1", "name": "Premier League 2024/25", "start_date": "2024-08-01"},
        {"id": "sr:season:2", "name": "Premier League U19 2025/26", "start_date": "2025-08-01"},
        {"id": "sr:season:3", "name": "Premier League 2025/26", "start_date": "2025-08-10"},
        {"id": "sr:season:4", "name": "Premier League Women 2025/26", "start_date": "2025-08-02"},
    ], "sr:competition:17")
    assert [row["id"] for row in rows] == ["sr:season:3", "sr:season:1"]
    assert all(row["competition_id"] == "sr:competition:17" for row in rows)


def test_season_catalog_rejects_invalid_season_urns():
    import app.providers.sportradar_batch as automatic
    rows = automatic._eligible_adult_seasons([
        {"id": "sr:season:abc", "name": "Premier League 2025/26"},
        {"id": "sr:competition:17", "name": "Premier League 2025/26"},
    ], "sr:competition:17")
    assert rows == []


def test_enrichment_refresh_intervals_follow_kickoff_stages():
    from datetime import datetime, timedelta, timezone
    from app.providers.sportradar_batch import _enrichment_refresh_interval

    now = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    assert _enrichment_refresh_interval("prematch_odds", now + timedelta(hours=30), now) == timedelta(hours=24)
    assert _enrichment_refresh_interval("prematch_odds", now + timedelta(hours=12), now) == timedelta(hours=6)
    assert _enrichment_refresh_interval("prematch_odds", now + timedelta(hours=3), now) == timedelta(hours=1)
    assert _enrichment_refresh_interval("prematch_odds", now + timedelta(minutes=45), now) == timedelta(minutes=30)
    assert _enrichment_refresh_interval("event_lineups", now + timedelta(hours=3), now) == timedelta(hours=1)
    assert _enrichment_refresh_interval("event_lineups", now + timedelta(minutes=45), now) == timedelta(minutes=30)
    assert _enrichment_refresh_interval("season_missing_players", now + timedelta(hours=12), now) == timedelta(hours=6)


def test_enrichment_refresh_due_skips_fresh_snapshot(monkeypatch):
    from datetime import datetime, timedelta, timezone
    import app.providers.sportradar_batch as automatic

    now = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(automatic, "_latest_enrichment_snapshot_at", lambda match_id, section: now - timedelta(minutes=10))
    due, last_capture, interval = automatic._enrichment_refresh_due(
        17, "prematch_odds", now + timedelta(minutes=45), now
    )
    assert due is False
    assert last_capture == now - timedelta(minutes=10)
    assert interval == timedelta(minutes=30)


def test_enrichment_refresh_due_allows_refresh_after_stage_interval(monkeypatch):
    from datetime import datetime, timedelta, timezone
    import app.providers.sportradar_batch as automatic

    now = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(automatic, "_latest_enrichment_snapshot_at", lambda match_id, section: now - timedelta(minutes=40))
    due, _, interval = automatic._enrichment_refresh_due(
        17, "prematch_odds", now + timedelta(minutes=45), now
    )
    assert due is True
    assert interval == timedelta(minutes=30)



def test_odds_collection_stages_follow_kickoff_windows():
    from datetime import datetime, timezone
    from app.providers.sportradar_batch import _odds_collection_stage

    now = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    assert _odds_collection_stage(datetime(2026, 12, 29, 4, 0, tzinfo=timezone.utc), now)[0] == "opening_to_24h"
    assert _odds_collection_stage(datetime(2026, 12, 28, 8, 0, tzinfo=timezone.utc), now)[0] == "24h_to_6h"
    assert _odds_collection_stage(datetime(2026, 12, 27, 16, 0, tzinfo=timezone.utc), now)[0] == "6h_to_1h"
    stage, interval, hours = _odds_collection_stage(datetime(2026, 12, 27, 12, 30, tzinfo=timezone.utc), now)
    assert stage == "last_hour"
    assert interval.total_seconds() == 1800
    assert hours == 0.5


def test_odds_only_collection_persists_separate_audit_snapshot(monkeypatch):
    import app.providers.sportradar_batch as automatic

    monkeypatch.setattr(settings, "sportradar_test_token", "expected-secret")
    monkeypatch.setattr(settings, "sportradar_api_key", "configured-provider-key")
    monkeypatch.setattr(automatic, "MAX_ODDS_REQUESTS_PER_RUN", 2)
    fixture = {
        "match_id": 987654,
        "league_key": "EPL",
        "sport_event_id": "sr:sport_event:72221518",
        "home_team": "Home",
        "away_team": "Away",
        "kickoff_utc": "2026-12-28T14:00:00+00:00",
    }
    monkeypatch.setattr(automatic, "_upcoming_odds_matches", lambda: [fixture])
    from datetime import timedelta
    monkeypatch.setattr(
        automatic, "_odds_snapshot_due",
        lambda match_id, kickoff, now=None: (True, None, timedelta(hours=6), "24h_to_6h", 12.0),
    )
    monkeypatch.setattr(automatic, "_odds_rolling_usage", lambda: 1)

    class FakeClient:
        async def fetch_prematch_odds(self, event_id):
            assert event_id == fixture["sport_event_id"]
            return {
                "status": "accessible",
                "generated_at": "2026-12-27T00:00:00Z",
                "market_count": 4,
                "odds_consensus_1x2": {
                    "status": "calculated", "home": 40.0, "draw": 30.0, "away": 30.0,
                    "model_input": False,
                },
            }

    monkeypatch.setattr(automatic, "SportradarClient", FakeClient)
    async def fake_invoke(league, check_name, fn):
        assert league == "EPL"
        assert check_name == "scheduled_odds_only"
        return await fn()
    monkeypatch.setattr(automatic, "_invoke", fake_invoke)
    saved = []
    def persist(match_id, source, payload):
        saved.append((match_id, source, payload))
        return 4321
    monkeypatch.setattr(automatic, "_persist_match_enrichment", persist)

    response = client.post(
        "/v1/providers/sportradar/odds-collection/run",
        headers={"X-Collection-Token": "expected-secret"},
    )
    body = response.json()
    assert response.status_code == 200
    assert body["odds_requests"] == 1
    assert body["snapshots_created"] == 1
    assert saved[0][1] == "sportradar:prematch_odds"
    assert saved[0][2]["odds_collection_audit"]["stage"] == "24h_to_6h"
    assert saved[0][2]["odds_collection_audit"]["model_input"] is False
    assert "independent reference" in saved[0][2]["odds_collection_audit"]["policy"]


def test_odds_collection_endpoint_rejects_invalid_token(monkeypatch):
    monkeypatch.setattr(settings, "sportradar_test_token", "expected-secret")
    monkeypatch.setattr(settings, "sportradar_api_key", "configured-provider-key")
    response = client.post(
        "/v1/providers/sportradar/odds-collection/run",
        headers={"X-Collection-Token": "incorrect-secret"},
    )
    assert response.status_code == 401


def test_missing_player_feed_is_scoped_to_exact_fixture_teams():
    from app.providers.sportradar_batch import _scope_missing_players_to_fixture

    provider_payload = {
        "status": "accessible",
        "record_count": 3,
        "missing_players": [
            {"id": "home-id", "name": "Home FC", "players": [{"id": "p1", "name": "Home Player"}]},
            {"id": "away-id", "name": "Away United", "players": [{"id": "p2", "name": "Away Player"}]},
            {"id": "other-id", "name": "Other City", "players": [{"id": "p3", "name": "Unrelated Player"}]},
        ],
    }
    scoped = _scope_missing_players_to_fixture(provider_payload, {
        "home_team": "Home FC",
        "away_team": "Away United",
    })

    assert scoped["scope_status"] == "fixture_team_records_found"
    assert [item["name"] for item in scoped["missing_players"]] == ["Home FC", "Away United"]
    assert scoped["matched_fixture_teams"] == ["away united", "home fc"]
    assert scoped["record_count"] == 2
    assert scoped["player_count"] == 2
    assert len(scoped["provider_raw_missing_players"]) == 3


def test_missing_player_feed_does_not_infer_no_injuries_from_empty_fixture_match():
    from app.providers.sportradar_batch import _scope_missing_players_to_fixture

    scoped = _scope_missing_players_to_fixture({
        "status": "accessible",
        "missing_players": [{"name": "Other City", "players": [{"id": "p3"}]}],
    }, {"home_team": "Home FC", "away_team": "Away United"})

    assert scoped["scope_status"] == "no_fixture_team_records_returned"
    assert scoped["missing_players"] == []
    assert scoped["player_count"] == 0
    assert len(scoped["provider_raw_missing_players"]) == 1



def test_odds_response_audit_distinguishes_transport_success_from_market_coverage():
    import app.providers.sportradar_batch as automatic

    no_field = automatic._classify_odds_response({
        "status": "accessible",
        "market_status": "no_markets_field",
        "market_count": 0,
        "response_keys": ["generated_at", "sport_event"],
    })
    assert no_field["market_status"] == "no_markets_field"
    assert no_field["one_x_two_status"] == "unavailable"

    empty = automatic._classify_odds_response({
        "status": "accessible",
        "market_status": "available",
        "market_count": 0,
        "odds_consensus_1x2": {"status": "unavailable", "bookmaker_count": 0},
    })
    assert empty["market_status"] == "empty_markets"

    markets_without_1x2 = automatic._classify_odds_response({
        "status": "accessible",
        "market_status": "available",
        "market_count": 4,
        "odds_consensus_1x2": {"status": "unavailable", "bookmaker_count": 0},
    })
    assert markets_without_1x2["market_status"] == "markets_without_complete_1x2"

    usable = automatic._classify_odds_response({
        "status": "accessible",
        "market_status": "available",
        "market_count": 6,
        "odds_consensus_1x2": {"status": "calculated", "bookmaker_count": 5},
    })
    assert usable["market_status"] == "usable_1x2"
    assert usable["bookmaker_count"] == 5

    failed = automatic._classify_odds_response({"status": "failed"})
    assert failed["market_status"] == "request_unavailable"


def test_odds_schedule_join_requires_exact_sport_event_id_not_team_names():
    import app.providers.sportradar_batch as automatic

    fixtures = [
        {"match_id": 1, "sport_event_id": "sr:sport_event:100", "home_team": "Same FC", "away_team": "United"},
        {"match_id": 2, "sport_event_id": "sr:sport_event:200", "home_team": "Other FC", "away_team": "City"},
    ]
    odds_events = [
        {"sport_event_id": "sr:sport_event:100", "start_time": "2026-12-28T18:00:00Z"},
        # Deliberately similar team names do not authorize a cross-event join.
        {"sport_event_id": "sr:sport_event:999", "home_team": "Other FC", "away_team": "City"},
        {"sport_event_id": "not-a-valid-event-id", "home_team": "Other FC", "away_team": "City"},
    ]
    result = automatic._match_odds_schedule_events(fixtures, odds_events)
    assert result["matched_count"] == 1
    assert result["unmatched_fixture_count"] == 1
    assert result["matched_fixtures"][0]["match_id"] == 1
    assert result["matched_fixtures"][0]["odds_schedule_match_method"] == "exact_sport_event_id"
    assert result["unmatched_fixture_event_ids"] == ["sr:sport_event:200"]
    assert "no team-name" in result["join_policy"]


def test_odds_competition_coverage_matches_exact_adult_league_ids_and_keeps_unknowns():
    import app.providers.sportradar_batch as automatic

    result = automatic._classify_odds_competition_coverage([
        {"id": "sr:competition:17", "name": "Premier League", "gender": "men", "markets": True},
        {"id": "sr:competition:8", "name": "LaLiga", "gender": "men", "markets": False},
        # A matching competition ID without a men's gender flag must not be accepted.
        {"id": "sr:competition:196", "name": "J1 League", "markets": True},
        # A similarly named competition with another ID must not be joined.
        {"id": "sr:competition:999", "name": "Serie A", "gender": "men", "markets": True},
    ])
    assert result["league_count"] == 8
    assert result["leagues"]["EPL"]["coverage_status"] == "covered"
    assert result["leagues"]["LALIGA"]["coverage_status"] == "not_covered"
    assert result["leagues"]["J_LEAGUE"]["coverage_status"] == "gender_unconfirmed_or_not_mens"
    assert result["leagues"]["SERIE_A"]["coverage_status"] == "not_listed"
    assert "EPL" in result["covered_leagues"]
    assert "LALIGA" in result["not_covered_leagues"]
    assert "J_LEAGUE" in result["unconfirmed_leagues"]
    assert "exact configured competition_id" in result["match_policy"]


def test_odds_schedule_filter_excludes_youth_and_unconfigured_competitions():
    import app.providers.sportradar_batch as automatic

    adult = lambda age: {"gender": "male", "age_group": age}
    result = automatic._filter_odds_schedule_to_adult_competitions([
        {"sport_event_id": "sr:sport_event:1", "competition_id": "sr:competition:17",
         "competitors": [adult("senior"), adult("senior")]},
        {"sport_event_id": "sr:sport_event:2", "competition_id": "sr:competition:17",
         "competitors": [adult("U19"), adult("senior")]},
        {"sport_event_id": "sr:sport_event:3", "competition_id": "sr:competition:999",
         "competitors": [adult("senior"), adult("senior")]},
        {"sport_event_id": "sr:sport_event:4", "competition_id": "sr:competition:17",
         "competitors": [adult("U16"), adult("senior")]},
        {"sport_event_id": "sr:sport_event:5", "competition_id": "sr:competition:17",
         "competitors": [adult("senior"), adult("first team")]},
        {"sport_event_id": "sr:sport_event:6", "competition_id": "sr:competition:17",
         "competitors": [adult("under-15"), adult("senior")]},
        {"sport_event_id": "sr:sport_event:7", "competition_id": "sr:competition:17",
         "competitors": [adult("youth"), adult("senior")]},
    ])
    assert result["eligible_count"] == 2
    assert {x["sport_event_id"] for x in result["eligible_events"]} == {
        "sr:sport_event:1", "sr:sport_event:5"
    }
    assert result["excluded_count"] == 5
    assert result["unconfirmed_count"] == 0
    assert "both competitors must explicitly confirm adult age group" in result["eligibility_policy"]


def test_odds_schedule_filter_holds_missing_age_gender_and_unknown_age_out():
    import app.providers.sportradar_batch as automatic

    result = automatic._filter_odds_schedule_to_adult_competitions([
        {"sport_event_id": "sr:sport_event:8", "competition_id": "sr:competition:17",
         "competitors": [{"gender": "male", "age_group": None}, {"gender": "male", "age_group": "senior"}]},
        {"sport_event_id": "sr:sport_event:9", "competition_id": "sr:competition:17",
         "competitors": [{"gender": "male", "age_group": "academy"}, {"gender": "male", "age_group": "senior"}]},
        {"sport_event_id": "sr:sport_event:10", "competition_id": "sr:competition:17",
         "competitors": [{"gender": None, "age_group": "senior"}, {"gender": "male", "age_group": "senior"}]},
    ])
    assert result["eligible_count"] == 0
    assert result["unconfirmed_count"] == 2
    assert result["excluded_count"] == 1
    assert {x["reason"] for x in result["unconfirmed_events"]} == {
        "adult_age_group_not_confirmed_for_both_competitors",
        "mens_gender_not_confirmed_for_both_competitors",
    }
    assert result["excluded_events"][0]["reason"] == "youth_age_group"



def test_backfill_uses_latest_revision_per_event_and_does_not_repeat_old_unchecked_revision(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import app.providers.sportradar_batch as automatic

    latest_checked_revision = SimpleNamespace(
        kickoff_utc=datetime(2026, 12, 27, tzinfo=timezone.utc),
        provider_match_id="sr:sport_event:already-checked",
        home_team_id="sr:competitor:1",
        away_team_id="sr:competitor:2",
        home_score=1,
        away_score=0,
        raw_record={
            "half_time_backfill_checked_at": "2026-12-28T00:00:00Z",
            "team_statistics_backfill_checked_at": "2026-12-28T00:00:00Z",
            "player_statistics_backfill_checked_at": "2026-12-28T00:00:00Z",
            "match_context_backfill_checked_at": "2026-12-28T00:00:00Z",
        },
    )
    stale_unchecked_revision = SimpleNamespace(
        kickoff_utc=datetime(2026, 12, 27, tzinfo=timezone.utc),
        provider_match_id="sr:sport_event:already-checked",
        home_team_id="sr:competitor:1",
        away_team_id="sr:competitor:2",
        home_score=1,
        away_score=0,
        raw_record={},
    )
    next_event = SimpleNamespace(
        kickoff_utc=datetime(2026, 12, 27, tzinfo=timezone.utc),
        provider_match_id="sr:sport_event:next",
        home_team_id="sr:competitor:3",
        away_team_id="sr:competitor:4",
        home_score=2,
        away_score=1,
        raw_record={},
    )

    class FakeSession:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def scalars(self, statement):
            compiled = str(statement)
            assert "ORDER BY historical_match_records.kickoff_utc DESC" in compiled
            assert "historical_match_records.id DESC" in compiled
            return [latest_checked_revision, stale_unchecked_revision, next_event]

    class FakeClient:
        async def _get_json(self, path):
            assert path == "sport_events/sr:sport_event:next/summary"
            return None

    monkeypatch.setattr(automatic, "SessionLocal", lambda: FakeSession())

    async def invoke(league, check_name, fn):
        assert check_name == "historical_half_time_backfill"
        return await fn()

    monkeypatch.setattr(automatic, "_invoke", invoke)
    result = asyncio.run(automatic._backfill_half_time_history("EPL", FakeClient()))

    assert result["status"] == "summary_fetch_failed"
    assert result["event_id"] == "sr:sport_event:next"



def test_schedule_history_evidence_preserves_exact_competition_id_for_adult_gate():
    import app.providers.sportradar_batch as automatic

    payload = automatic._schedule_evidence_payload(
        {"generated_at": "2026-12-28T08:00:00Z"},
        {
            "sport_event_id": "sr:sport_event:123",
            "start_time": "2026-12-27T15:00:00Z",
            "competition_id": "sr:competition:17",
            "competition": "Premier League",
            "competition_gender": "men",
            "competitors": [
                {"id": "sr:competitor:1", "name": "Home", "qualifier": "home"},
                {"id": "sr:competitor:2", "name": "Away", "qualifier": "away"},
            ],
            "status": "closed",
            "home_score": 2,
            "away_score": 1,
            "period_scores": [],
        },
    )

    event = payload["sport_event"]
    assert event["sport_event_context"]["competition"]["id"] == "sr:competition:17"
    assert event["sport_event_context"]["competition"]["gender"] == "men"
    normalized = automatic.normalize_sportradar_summary("EPL", payload)
    assert normalized["status"] == "accepted"
    assert normalized["record"]["source_competition_id"] == "sr:competition:17"



def test_schedule_identity_backfill_restores_exact_competition_id_and_preserves_richer_history(monkeypatch):
    from types import SimpleNamespace
    import app.providers.sportradar_batch as automatic

    existing = SimpleNamespace(
        id=10,
        provider_match_id="sr:sport_event:123",
        home_team_id="sr:competitor:1",
        away_team_id="sr:competitor:2",
        home_score=2,
        away_score=1,
        validation_status="accepted",
        evidence_status="official_confirmed",
        match_status="closed",
        raw_record={
            "half_time_home_score": 1,
            "half_time_away_score": 0,
            "team_statistics_status": "available",
            "team_statistics": {"home": {"shots_total": 12}, "away": {"shots_total": 7}},
        },
    )

    class FakeSession:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def scalars(self, statement): return [existing]

    monkeypatch.setattr(automatic, "SessionLocal", lambda: FakeSession())
    saved = []
    def persist(db, rows):
        saved.extend(rows)
        return {"inserted": len(rows), "already_present": 0}
    monkeypatch.setattr(automatic, "persist_historical_import", persist)

    schedule = {"generated_at": "2026-12-28T08:00:00Z", "matches": [{
        "sport_event_id": "sr:sport_event:123",
        "start_time": "2026-12-27T15:00:00Z",
        "competition_id": "sr:competition:17",
        "competition": "Premier League",
        "competition_gender": "men",
        "competitors": [
            {"id": "sr:competitor:1", "name": "Home", "qualifier": "home"},
            {"id": "sr:competitor:2", "name": "Away", "qualifier": "away"},
        ],
        "status": "closed", "home_score": 2, "away_score": 1,
        "period_scores": [],
    }]}

    result = automatic._backfill_existing_history_competition_identity("EPL", schedule)
    assert result["inserted"] == 1
    record = saved[0]["record"]
    assert record["source_competition_id"] == "sr:competition:17"
    assert record["is_adult_competition"] is True
    assert record["half_time_home_score"] == 1
    assert record["half_time_away_score"] == 0
    assert record["team_statistics_status"] == "available"
    assert record["team_statistics"]["home"]["shots_total"] == 12


def test_schedule_identity_backfill_rejects_score_or_team_identity_mismatch(monkeypatch):
    from types import SimpleNamespace
    import app.providers.sportradar_batch as automatic

    existing = SimpleNamespace(
        id=10, provider_match_id="sr:sport_event:123",
        home_team_id="sr:competitor:1", away_team_id="sr:competitor:2",
        home_score=2, away_score=1, validation_status="accepted",
        evidence_status="official_confirmed", match_status="closed", raw_record={},
    )
    class FakeSession:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def scalars(self, statement): return [existing]
    monkeypatch.setattr(automatic, "SessionLocal", lambda: FakeSession())
    monkeypatch.setattr(automatic, "persist_historical_import", lambda *args: (_ for _ in ()).throw(
        AssertionError("conflicting schedule evidence must not be persisted")
    ))
    schedule = {"matches": [{
        "sport_event_id": "sr:sport_event:123", "competition_id": "sr:competition:17",
        "competitors": [
            {"id": "sr:competitor:1", "qualifier": "home"},
            {"id": "sr:competitor:2", "qualifier": "away"},
        ],
        "status": "closed", "home_score": 3, "away_score": 1,
    }]}
    result = automatic._backfill_existing_history_competition_identity("EPL", schedule)
    assert result["inserted"] == 0
    assert result["identity_conflicts"] == 1


def test_detailed_summary_backfill_respects_provider_one_year_retention_window():
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    import app.providers.sportradar_batch as automatic

    now = datetime(2026, 12, 28, tzinfo=timezone.utc)
    recent = SimpleNamespace(kickoff_utc=now - timedelta(days=300))
    archived = SimpleNamespace(kickoff_utc=now - timedelta(days=400))
    missing_date = SimpleNamespace(kickoff_utc=None)
    assert automatic._within_detailed_history_window(recent, now) is True
    assert automatic._within_detailed_history_window(archived, now) is False
    assert automatic._within_detailed_history_window(missing_date, now) is False



def test_collection_logs_sanitized_provider_failure_category_and_status(monkeypatch, caplog):
    import asyncio
    import logging
    import app.providers.sportradar_batch as automatic

    monkeypatch.setattr(automatic, "REQUEST_GAP_SECONDS", 0)
    caplog.set_level(logging.WARNING, logger="football_ai_pro.auto_collection")

    async def fail_request():
        raise automatic.SportradarAPIError(
            "authentication_or_entitlement", "Sportradar rejected this product request.", 403
        )

    result = asyncio.run(automatic._invoke("J_LEAGUE", "schedule_sample", fail_request))
    assert result is None
    assert "auto_collection_provider_failure" in caplog.text
    assert "league=J_LEAGUE" in caplog.text
    assert "category=authentication_or_entitlement" in caplog.text
    assert "upstream_status=403" in caplog.text

def test_odds_collection_lookahead_covers_seven_day_opening_window():
    import inspect
    import app.providers.sportradar_batch as automatic

    assert automatic.ODDS_LOOKAHEAD_HOURS == 168
    assert inspect.signature(automatic._upcoming_odds_matches).parameters["hours"].default == 168
    # Keep provider usage bounded while expanding fixture coverage.
    assert automatic.MAX_ODDS_REQUESTS_PER_RUN == 2
    assert automatic.ODDS_ROLLING_SOFT_CAP == 400


pytestmark = pytest.mark.skip(reason="Legacy provider route removed; independent public-source crawler is the collection path.")
