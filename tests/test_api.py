from fastapi.testclient import TestClient
import pytest
from app.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["version"] == "3.10.0"

def test_market_comparison_route_is_registered():
    routes = [
        route for route in app.routes
        if getattr(route, "path", None) == "/v1/matches/{match_id}/market-comparison"
        and "GET" in (getattr(route, "methods", set()) or set())
    ]
    assert len(routes) == 1


def test_prediction_input_page():
    response = client.get("/")
    assert response.status_code == 200
    assert "Football AI Pro 3.10" in response.text
    assert "直接运行已核验比赛" in response.text
    assert "SPORTRADAR_TEST_TOKEN" not in response.text
    assert "/v1/system/status" in response.text

def test_prediction_page_localizes_htft_and_draw_validation_and_shows_odds_comparison():
    response = client.get("/")
    assert response.status_code == 200
    for label in ("胜胜", "胜平", "胜负", "平胜", "平平", "平负", "负胜", "负平", "负负"):
        assert label in response.text
    assert "blocked_draw_validation:'平局专项验证未通过'" in response.text
    assert "欧洲赔率去水概率 vs 模型胜平负概率" in response.text
    assert "赔率主胜" in response.text
    assert "模型平局" in response.text
    assert "主胜差值" in response.text
    assert "平局差值" in response.text
    assert "客胜差值" in response.text


def test_leagues_has_nine_isolated_adult_competitions():
    response = client.get("/v1/leagues")
    assert response.status_code == 200
    leagues = response.json()
    assert len(leagues) == 9
    assert "PRIMEIRA_LIGA" in leagues
    assert "EFL_CHAMPIONSHIP" in leagues
    assert leagues["PRIMEIRA_LIGA"]["dataset"] == "primeira_liga"
    assert leagues["EFL_CHAMPIONSHIP"]["dataset"] == "efl_championship"


def test_only_championship_is_enabled_for_the_new_strict_history_pipeline():
    leagues = client.get("/v1/leagues").json()
    assert leagues["PRIMEIRA_LIGA"]["provider_collection_enabled"] is False
    assert leagues["PRIMEIRA_LIGA"]["activation_status"] == "blocked_pending_verified_provider_identity_and_history"
    assert leagues["EFL_CHAMPIONSHIP"]["provider_collection_enabled"] is True
    assert "activation_status" not in leagues["EFL_CHAMPIONSHIP"]

def test_manual_match_registration_is_removed():
    response = client.post("/v1/matches", json={"league_key": "EPL", "home_team": "Test Home", "away_team": "Test Away", "is_adult_competition": True})
    assert response.status_code == 404


def test_manual_match_registration_is_removed_for_every_league():
    for league_key in ("PRIMEIRA_LIGA", "EFL_CHAMPIONSHIP"):
        response = client.post("/v1/matches", json={
            "league_key": league_key, "home_team": "Test Home", "away_team": "Test Away",
            "is_adult_competition": True,
        })
        assert response.status_code == 404


def test_sportradar_connection_check_requires_server_side_key(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.settings, "sportradar_api_key", None)
    response = client.post("/v1/providers/sportradar/test-connection")
    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "not_configured"


def test_sportradar_connection_check_returns_catalog_result(monkeypatch):
    import app.main as main

    async def fake_test_connection(self):
        return {
            "success": True,
            "provider": "sportradar",
            "access_level": "trial",
            "http_status": 200,
            "competitions_count": 7,
            "observed_at": "2026-12-27T00:00:00+00:00",
            "validation_scope": "Soccer v4 competitions catalog connectivity only",
        }

    monkeypatch.setattr(main.settings, "sportradar_api_key", "unit-test-only")
    monkeypatch.setattr(main.SportradarClient, "test_connection", fake_test_connection)
    monkeypatch.setattr(main, "_last_sportradar_test_at", -1_000_000.0)
    response = client.post("/v1/providers/sportradar/test-connection")
    assert response.status_code == 200
    assert response.json()["status"] == "connected"
    assert response.json()["competitions_count"] == 7
    assert "unit-test-only" not in response.text


def test_sportradar_catalog_matches_only_exact_country_and_mens_gender():
    from app.providers.sportradar import SportradarClient

    rows = [
        {"competition": {"id": "sr:competition:17", "name": "Premier League", "gender": "men"},
         "category": {"name": "England", "country_code": "ENG"}},
        {"competition": {"id": "sr:competition:999", "name": "Premier League", "gender": "women"},
         "category": {"name": "England", "country_code": "ENG"}},
        {"competition": {"id": "sr:competition:18", "name": "J1 League", "gender": "men"},
         "category": {"name": "Japan", "country_code": "JPN"}},
    ]
    result = SportradarClient.summarize_target_competitions(rows)
    assert result["leagues"]["EPL"]["adult_men_confirmed"] is True
    assert result["leagues"]["EPL"]["candidates"][0]["id"] == "sr:competition:17"
    assert result["leagues"]["J_LEAGUE"]["adult_men_confirmed"] is True
    assert result["leagues"]["LALIGA"]["catalog_match"] is False


def test_sportradar_seasons_check_requires_server_side_key(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.settings, "sportradar_api_key", None)
    response = client.get("/v1/providers/sportradar/seasons-check")
    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "not_configured"


def test_sportradar_seasons_check_queries_all_eight_competitions(monkeypatch):
    import app.main as main

    calls = []

    async def fake_fetch_seasons(self, competition_id):
        calls.append(competition_id)
        return {
            "competition_id": competition_id,
            "season_count": 1,
            "seasons": [{"id": "sr:season:1", "name": "2026", "year": "2026",
                         "start_date": "2026-01-01", "end_date": "2026-12-31",
                         "is_current": True}],
        }

    monkeypatch.setattr(main.settings, "sportradar_api_key", "unit-test-only")
    monkeypatch.setattr(main.SportradarClient, "fetch_competition_seasons", fake_fetch_seasons)
    monkeypatch.setattr(main, "_last_sportradar_seasons_at", -1_000_000.0)
    response = client.get("/v1/providers/sportradar/seasons-check")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "seasons_checked"
    assert body["requests_made"] == 8
    assert body["accessible_leagues"] == 8
    assert len(calls) == 8
    assert body["leagues"]["EPL"]["status"] == "accessible"
    assert "unit-test-only" not in response.text


def test_sportradar_seasons_check_stops_after_rate_limit(monkeypatch):
    import app.main as main
    from app.providers.sportradar import SportradarAPIError

    calls = []

    async def fake_fetch_seasons(self, competition_id):
        calls.append(competition_id)
        raise SportradarAPIError("rate_limit", "Sportradar request quota/rate limit reached.", 429)

    monkeypatch.setattr(main.settings, "sportradar_api_key", "unit-test-only")
    monkeypatch.setattr(main.SportradarClient, "fetch_competition_seasons", fake_fetch_seasons)
    monkeypatch.setattr(main, "_last_sportradar_seasons_at", -1_000_000.0)
    response = client.get("/v1/providers/sportradar/seasons-check")
    assert response.status_code == 200
    body = response.json()
    assert body["requests_made"] == 1
    assert len(calls) == 1
    assert body["leagues"]["EPL"]["status"] == "failed"
    assert body["leagues"]["LALIGA"]["status"] == "not_checked"



def test_sportradar_single_league_season_check_uses_one_upstream_request(monkeypatch):
    import app.main as main

    calls = []

    async def fake_fetch_seasons(self, competition_id):
        calls.append(competition_id)
        return {
            "competition_id": competition_id,
            "season_count": 1,
            "seasons": [{"id": "sr:season:1", "name": "2026/27", "year": "2026/27",
                         "start_date": "2026-08-01", "end_date": "2027-05-31",
                         "is_current": None}],
        }

    monkeypatch.setattr(main.settings, "sportradar_api_key", "unit-test-only")
    monkeypatch.setattr(main.SportradarClient, "fetch_competition_seasons", fake_fetch_seasons)
    monkeypatch.setattr(main, "_last_sportradar_single_season_at", -1_000_000.0)
    response = client.get("/v1/providers/sportradar/seasons-check/BUNDESLIGA")
    assert response.status_code == 200
    body = response.json()
    assert body["league_key"] == "BUNDESLIGA"
    assert body["competition_id"] == "sr:competition:35"
    assert body["status"] == "accessible"
    assert len(calls) == 1
    assert "unit-test-only" not in response.text


def test_sportradar_single_league_season_check_rejects_unknown_league(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.settings, "sportradar_api_key", "unit-test-only")
    response = client.get("/v1/providers/sportradar/seasons-check/UNKNOWN")
    assert response.status_code == 400
    assert response.json()["detail"]["status"] == "unsupported_league"



def test_sportradar_schedule_check_uses_one_bounded_feed_request(monkeypatch):
    import app.main as main

    calls = []

    async def fake_schedule(self, season_id, limit=10):
        calls.append((season_id, limit))
        return {
            "season_id": season_id,
            "generated_at": "2026-12-27T00:00:00+00:00",
            "returned_match_count": 1,
            "matches": [{"sport_event_id": "sr:sport_event:1", "start_time": "2026-12-28T00:00:00+00:00"}],
        }

    monkeypatch.setattr(main.settings, "sportradar_api_key", "unit-test-only")
    monkeypatch.setattr(main.SportradarClient, "fetch_season_schedule", fake_schedule)
    monkeypatch.setattr(main, "_last_sportradar_schedule_at", -1_000_000.0)
    response = client.get("/v1/providers/sportradar/schedules-check/EPL")
    assert response.status_code == 200
    body = response.json()
    assert body["season_id"] == "sr:season:140756"
    assert body["returned_match_count"] == 1
    assert calls == [("sr:season:140756", 10)]
    assert "unit-test-only" not in response.text


def test_sportradar_schedule_check_rejects_unknown_league(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.settings, "sportradar_api_key", "unit-test-only")
    response = client.get("/v1/providers/sportradar/schedules-check/UNKNOWN")
    assert response.status_code == 400
    assert response.json()["detail"]["status"] == "unsupported_league"



def test_sportradar_upcoming_check_filters_status_time_and_duplicates(monkeypatch):
    import app.main as main

    async def fake_schedule(self, season_id, limit=10):
        assert season_id == "sr:season:140756"
        assert limit == 1000
        return {
            "season_id": season_id,
            "generated_at": "2026-12-27T00:00:00+00:00",
            "returned_match_count": 4,
            "matches": [
                {"sport_event_id": "sr:sport_event:future", "start_time": "2027-01-10T12:00:00+00:00", "status": "not_started", "competitors": []},
                {"sport_event_id": "sr:sport_event:closed", "start_time": "2026-12-20T12:00:00+00:00", "status": "closed", "competitors": []},
                {"sport_event_id": "sr:sport_event:postponed", "start_time": "2027-01-11T12:00:00+00:00", "status": "postponed", "competitors": []},
                {"sport_event_id": "sr:sport_event:future", "start_time": "2027-01-10T12:00:00+00:00", "status": "not_started", "competitors": []},
            ],
        }

    monkeypatch.setattr(main.settings, "sportradar_api_key", "unit-test-only")
    monkeypatch.setattr(main.SportradarClient, "fetch_season_schedule", fake_schedule)
    monkeypatch.setattr(main, "_last_sportradar_upcoming_at", -1_000_000.0)
    response = client.get("/v1/providers/sportradar/upcoming-check/EPL")
    assert response.status_code == 200
    body = response.json()
    assert body["upcoming_match_count"] == 1
    assert body["upcoming_matches"][0]["sport_event_id"] == "sr:sport_event:future"
    assert body["duplicate_or_missing_id_count"] == 1
    assert body["excluded_status_counts"]["closed"] == 1
    assert body["excluded_status_counts"]["postponed"] == 1
    assert body["may_be_truncated"] is False
    assert "unit-test-only" not in response.text


def test_sportradar_upcoming_check_rejects_unknown_league(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.settings, "sportradar_api_key", "unit-test-only")
    response = client.get("/v1/providers/sportradar/upcoming-check/UNKNOWN")
    assert response.status_code == 400
    assert response.json()["detail"]["status"] == "unsupported_league"



def test_retrain_all_requires_server_token(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.settings, "sportradar_test_token", "expected-secret")
    response = client.post("/v1/models/retrain-all")
    assert response.status_code == 401
    assert response.json()["detail"]["status"] == "unauthorized"


def test_retrain_all_enqueues_epl_and_efl_independently(monkeypatch):
    import app.main as main
    from types import SimpleNamespace

    monkeypatch.setattr(main.settings, "sportradar_test_token", "expected-secret")
    monkeypatch.setattr(main, "_training_worker_state", lambda _db: (True, None))
    calls = []
    def enqueue(_db, league_key):
        calls.append(league_key)
        return SimpleNamespace(id=len(calls), league_key=league_key, status="queued")
    monkeypatch.setattr(main, "_enqueue_training_job", enqueue)
    response = client.post("/v1/models/retrain-all", headers={"X-Collection-Token": "expected-secret"})
    assert response.status_code == 202
    assert calls == ["EPL", "EFL_CHAMPIONSHIP"]
    assert [job["league_key"] for job in response.json()["jobs"]] == ["EPL", "EFL_CHAMPIONSHIP"]
    assert all(job["status"] == "queued" for job in response.json()["jobs"])



def test_retrain_one_league_requires_server_token(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.settings, "sportradar_test_token", "expected-secret")
    response = client.post("/v1/models/retrain/EPL")
    assert response.status_code == 401
    assert response.json()["detail"]["status"] == "unauthorized"


def test_retrain_one_league_enqueues_without_training_in_http_request(monkeypatch):
    import app.main as main
    from types import SimpleNamespace

    monkeypatch.setattr(main.settings, "sportradar_test_token", "expected-secret")
    monkeypatch.setattr(main, "_training_worker_state", lambda _db: (True, None))
    monkeypatch.setattr(main, "_enqueue_training_job", lambda _db, key: SimpleNamespace(
        id=41, league_key=key, status="queued"
    ))
    response = client.post("/v1/models/retrain/EPL", headers={"X-Collection-Token": "expected-secret"})
    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    assert response.json()["job_id"] == 41
    assert response.json()["league_key"] == "EPL"


def test_retrain_all_status_does_not_count_unvalidated_models_as_quality_ready(monkeypatch):
    import app.main as main

    def fake_status(_db, league_key):
        quality = (
            "below_or_not_proven_better_than_prevalence_baseline"
            if league_key == "A_LEAGUE_MEN"
            else "validated_better_than_prevalence_baseline"
        )
        metrics = {
            "prevalence_baseline_brier_score": 0.5,
            "goal_margin_validation": {
                "prevalence_baseline_brier_score": 0.5,
                "quality_status": quality,
            },
            "home_goal_validation": {
                "prevalence_baseline_brier_score": 0.5,
                "quality_status": quality,
            },
            "away_goal_validation": {
                "prevalence_baseline_brier_score": 0.5,
                "quality_status": quality,
            },
            "total_goal_validation": {
                "prevalence_baseline_brier_score": 0.5,
                "quality_status": quality,
            },
        }
        return {
            "model_version": "fapro-softmax-1.3-kickoff-grouped",
            "multi_market_ready": True,
            "quality_status": quality,
            "metrics": metrics,
        }

    monkeypatch.setattr(main, "get_league_model_status", fake_status)
    response = client.get("/v1/models/retrain-all")
    assert response.status_code == 200
    body = response.json()
    assert body["multi_market_ready_leagues"] == 8
    assert len(body["quality_ready_leagues"]) == 7
    assert body["market_quality_ready_leagues"] == 7
    assert body["total_leagues"] == 8
    assert body["status"] == "partial"


def test_only_public_efl_history_import_router_is_mounted(monkeypatch):
    import app.main as main

    public_path = "/v1/history/public-import/efl-championship"
    monkeypatch.setattr(main.settings, "fap_collection_token", "unit-test-collection-token")
    health = client.get(public_path + "/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ready"
    unauthorized = client.post(public_path, json={"records": []})
    assert unauthorized.status_code == 401
    assert not any(
        getattr(route, "path", "").startswith("/v1/history/import/")
        for route in app.routes
    )


def test_background_crawler_does_not_overlap_scheduled_epl_and_championship_workflow():
    import app.main as main

    assert set(main.COLLECTION_LEAGUES) == {
        "LALIGA", "SERIE_A", "BUNDESLIGA", "LIGUE_1", "J_LEAGUE", "A_LEAGUE_MEN"
    }
    assert "EPL" not in main.COLLECTION_LEAGUES
    assert "EFL_CHAMPIONSHIP" not in main.COLLECTION_LEAGUES


def test_public_efl_import_persists_in_bounded_chunks(monkeypatch):
    import app.services.public_efl_import as importer

    monkeypatch.setattr(importer.settings, "fap_collection_token", "unit-test-collection-token")
    monkeypatch.setattr(
        importer,
        "validate_historical_batch",
        lambda rows: [{"status": "accepted", "reasons": [], "record": {}} for _ in rows],
    )

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(importer, "SessionLocal", FakeSession)
    persisted_chunk_sizes = []

    def fake_persist(_db, outcomes):
        persisted_chunk_sizes.append(len(outcomes))
        return {
            "inserted": len(outcomes),
            "already_present": 0,
            "deduplication": {
                "duplicate_groups_merged": 0,
                "duplicate_rows_removed": 0,
                "conflict_groups_quarantined": 0,
            },
        }

    monkeypatch.setattr(importer, "persist_historical_import", fake_persist)
    valid_record = {
        "league_key": "EFL_CHAMPIONSHIP",
        "evidence_status": "independently_cross_checked",
        "raw_record": {
            "tier": 2,
            "expunged": 0,
            "kickoff_precision": "date_only",
            "cross_check": {
                "matched": True,
                "date_and_home_away_match": True,
                "home_score_match": True,
                "away_score_match": True,
                "secondary_source_count": 1,
            },
            "source_urls": {
                "primary": "https://raw.githubusercontent.com/seanelvidge/archive/",
                "secondary": "https://raw.githubusercontent.com/openfootball/england/",
            },
        },
    }
    response = client.post(
        "/v1/history/public-import/efl-championship",
        headers={"X-Collection-Token": "unit-test-collection-token"},
        json={"records": [valid_record for _ in range(120)]},
    )

    assert response.status_code == 200
    assert persisted_chunk_sizes == [50, 50, 20]
    assert response.json()["accepted"] == 120
    assert response.json()["persistence"]["inserted"] == 120
