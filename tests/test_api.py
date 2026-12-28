from fastapi.testclient import TestClient
import pytest
from app.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["version"] == "3.10.0"

def test_prediction_input_page():
    response = client.get("/")
    assert response.status_code == 200
    assert "Football AI Pro 3.10" in response.text
    assert "直接运行已核验比赛" in response.text
    assert "SPORTRADAR_TEST_TOKEN" not in response.text
    assert "/v1/system/status" in response.text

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

def test_prediction_is_not_fabricated():
    match = client.post("/v1/matches", json={"league_key": "EPL", "home_team": "Test Home", "away_team": "Test Away", "is_adult_competition": True})
    assert match.status_code == 200
    response = client.post("/v1/predictions", json={"match_id": match.json()["id"]})
    assert response.status_code == 503
    assert "blocked" in str(response.json()).lower()


def test_new_league_predictions_are_blocked_without_verified_model_artifacts():
    for league_key in ("PRIMEIRA_LIGA", "EFL_CHAMPIONSHIP"):
        match = client.post("/v1/matches", json={
            "league_key": league_key,
            "home_team": "Test Home",
            "away_team": "Test Away",
            "is_adult_competition": True,
        })
        assert match.status_code == 200
        response = client.post("/v1/predictions", json={"match_id": match.json()["id"]})
        assert response.status_code == 503
        assert "blocked" in str(response.json()).lower()


@pytest.mark.skip(reason="Sportradar explicitly excluded; use public-site crawler tests.")
def test_sportradar_connection_check_requires_server_side_key(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.settings, "sportradar_api_key", None)
    response = client.post("/v1/providers/sportradar/test-connection")
    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "not_configured"


@pytest.mark.skip(reason="Sportradar explicitly excluded; use public-site crawler tests.")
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


@pytest.mark.skip(reason="Sportradar explicitly excluded; use public-site crawler tests.")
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


@pytest.mark.skip(reason="Sportradar explicitly excluded; use public-site crawler tests.")
def test_sportradar_seasons_check_requires_server_side_key(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.settings, "sportradar_api_key", None)
    response = client.get("/v1/providers/sportradar/seasons-check")
    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "not_configured"


@pytest.mark.skip(reason="Sportradar explicitly excluded; use public-site crawler tests.")
def test_sportradar_seasons_check_queries_all_seven_competitions(monkeypatch):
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
    assert body["requests_made"] == 7
    assert body["accessible_leagues"] == 7
    assert len(calls) == 7
    assert body["leagues"]["EPL"]["status"] == "accessible"
    assert "unit-test-only" not in response.text


@pytest.mark.skip(reason="Sportradar explicitly excluded; use public-site crawler tests.")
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



@pytest.mark.skip(reason="Sportradar explicitly excluded; use public-site crawler tests.")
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


@pytest.mark.skip(reason="Sportradar explicitly excluded; use public-site crawler tests.")
def test_sportradar_single_league_season_check_rejects_unknown_league(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.settings, "sportradar_api_key", "unit-test-only")
    response = client.get("/v1/providers/sportradar/seasons-check/UNKNOWN")
    assert response.status_code == 400
    assert response.json()["detail"]["status"] == "unsupported_league"



@pytest.mark.skip(reason="Sportradar explicitly excluded; use public-site crawler tests.")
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


@pytest.mark.skip(reason="Sportradar explicitly excluded; use public-site crawler tests.")
def test_sportradar_schedule_check_rejects_unknown_league(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.settings, "sportradar_api_key", "unit-test-only")
    response = client.get("/v1/providers/sportradar/schedules-check/UNKNOWN")
    assert response.status_code == 400
    assert response.json()["detail"]["status"] == "unsupported_league"



@pytest.mark.skip(reason="Sportradar explicitly excluded; use public-site crawler tests.")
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


@pytest.mark.skip(reason="Sportradar explicitly excluded; use public-site crawler tests.")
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


def test_retrain_all_returns_only_after_synchronous_training(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.settings, "sportradar_test_token", "expected-secret")
    calls = []
    monkeypatch.setattr(main, "_run_all_models_synchronously", lambda: calls.append("trained") or {
        "status": "completed",
        "multi_market_ready_leagues": 7,
        "quality_ready_leagues": 7,
        "market_quality_ready_leagues": 7,
        "total_leagues": 7,
        "training_errors": [],
    })
    response = client.post(
        "/v1/models/retrain-all",
        headers={"X-Collection-Token": "expected-secret"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert calls == ["trained"]
    assert main._model_retrain_all_running is False



def test_retrain_one_league_requires_server_token(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.settings, "sportradar_test_token", "expected-secret")
    response = client.post("/v1/models/retrain/EPL")
    assert response.status_code == 401
    assert response.json()["detail"]["status"] == "unauthorized"


def test_retrain_one_league_returns_after_training(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.settings, "sportradar_test_token", "expected-secret")
    monkeypatch.setattr(main, "_train_single_league_synchronously", lambda key: {
        "status": "trained", "league_key": key, "model": {"model_ready": True}
    })
    response = client.post(
        "/v1/models/retrain/EPL",
        headers={"X-Collection-Token": "expected-secret"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "trained"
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
    assert body["multi_market_ready_leagues"] == 9
    assert body["quality_ready_leagues"] == 8
    assert body["market_quality_ready_leagues"] == 8
    assert body["status"] == "partial"


def test_only_public_efl_history_import_router_is_mounted():
    public_path = "/v1/history/public-import/efl-championship"
    routes = [route for route in app.routes if getattr(route, "path", None) == public_path]
    post_routes = [route for route in routes if "POST" in (getattr(route, "methods", set()) or set())]
    get_routes = [route for route in routes if "GET" in (getattr(route, "methods", set()) or set())]
    import app.main as main
    debug = {
        "app_routes": [(getattr(route, "path", None), getattr(route, "methods", None)) for route in app.routes],
        "public_router_routes": [(getattr(route, "path", None), getattr(route, "methods", None)) for route in main.public_efl_import_router.routes],
    }
    assert len(post_routes) == 1, debug
    assert len(get_routes) == 1, debug
    assert post_routes[0].endpoint.__module__ == "app.services.public_efl_import"
    assert not any(
        getattr(route, "path", "").startswith("/v1/history/import/")
        for route in app.routes
    )
