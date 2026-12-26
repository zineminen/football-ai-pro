from fastapi.testclient import TestClient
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
    assert "比赛输入" in response.text
    assert "/v1/system/status" in response.text

def test_leagues_has_seven_adult_competitions():
    response = client.get("/v1/leagues")
    assert response.status_code == 200
    assert len(response.json()) == 7

def test_prediction_is_not_fabricated():
    match = client.post("/v1/matches", json={"league_key": "EPL", "home_team": "Test Home", "away_team": "Test Away", "is_adult_competition": True})
    assert match.status_code == 200
    response = client.post("/v1/predictions", json={"match_id": match.json()["id"]})
    assert response.status_code == 503
    assert "blocked" in str(response.json()).lower()
