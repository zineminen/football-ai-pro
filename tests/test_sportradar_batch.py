"""Regression tests for server-side automatic Sportradar validation."""

from fastapi.testclient import TestClient

from app.main import app
from app.config import settings

client = TestClient(app)


def test_automatic_validation_status_is_read_only():
    response = client.get("/v1/providers/sportradar/auto-check/status")
    assert response.status_code == 200
    body = response.json()
    assert body["enabled"] is True
    assert body["total"] == 28  # seven catalogs + seven schedules + up to 14 history summaries
    assert isinstance(body["results"], list)


def test_automatic_validation_page_does_not_require_browser_runner():
    response = client.get("/v1/providers/sportradar/batch-check/page")
    assert response.status_code == 200
    assert "服务端自动验证状态" in response.text
    assert "服务器自动检查" in response.text
    assert "localStorage" not in response.text
    assert "开始 / 继续自动验证" not in response.text


def test_automatic_validation_runner_targets_seven_adult_leagues():
    import app.providers.sportradar_batch as automatic

    assert automatic.AUTO_LEAGUES == [
        "EPL",
        "LALIGA",
        "SERIE_A",
        "BUNDESLIGA",
        "LIGUE_1",
        "J_LEAGUE",
        "A_LEAGUE_MEN",
    ]
    assert automatic.CHECKS_PER_LEAGUE == 1
    assert 1.0 <= automatic.REQUEST_GAP_SECONDS < 2.0  # Sportradar trial default is 1 QPS
    assert automatic.MAX_HISTORY_PER_LEAGUE == 1000
    assert automatic.MAX_SUMMARY_FALLBACK_PER_LEAGUE == 2
    assert automatic.CYCLE_GAP_SECONDS >= 24 * 60 * 60



def test_historical_season_rotation_is_restart_safe_and_daily():
    from datetime import datetime, timezone
    import app.providers.sportradar_batch as automatic

    day_before_rollout = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    day_one = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)
    day_two = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
    assert automatic._season_rotation_index(3, day_before_rollout) == 0
    first = automatic._season_rotation_index(3, day_one)
    assert first == 2  # first scheduled run after rollout starts at oldest item
    assert automatic._season_rotation_index(3, day_one) == first
    assert automatic._season_rotation_index(3, day_two) == 1
    assert automatic._season_rotation_index(3, datetime(2026, 12, 30, tzinfo=timezone.utc)) == 0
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


def test_collection_reuses_ready_model_when_history_is_unchanged(monkeypatch):
    import app.providers.sportradar_batch as automatic

    class ExistingArtifact:
        model_version = "fapro-softmax-1.1-handicap"
        sample_count = 167

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def scalar(self, statement):
            return ExistingArtifact()

    monkeypatch.setattr(automatic, "SessionLocal", lambda: FakeSession())

    def unexpected_training(league):
        raise AssertionError("unchanged verified history must not trigger model retraining")

    monkeypatch.setattr(automatic, "_train_league_model_sync", unexpected_training)
    result = automatic._train_existing_league_history("EPL", "page_already_audited")

    assert result["status"] == "already_ready"
    assert result["model_version"] == "fapro-softmax-1.1-handicap"
    assert result["sample_count"] == 167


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


def test_scheduled_enrichment_collects_three_feeds_for_one_verified_fixture(monkeypatch):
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
    assert body["fixtures_enriched"] == 1
    assert body["snapshots_created"] == 3
    assert [x[0] for x in calls] == ["injuries", "lineups", "odds"]
    assert len(saved) == 3
    assert body["results"][0]["sections"]["event_lineups"]["lineups_confirmed"] is False
    assert "audit-only" in body["prediction_scope"]
