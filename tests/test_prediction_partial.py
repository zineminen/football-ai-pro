from types import SimpleNamespace

from app.services import prediction as prediction_service


class FakeDB:
    def __init__(self):
        self.run = None

    def add(self, run):
        self.run = run

    def flush(self):
        self.run.id = 123

    def commit(self):
        pass


def test_partial_model_run_is_persisted_as_research_only(monkeypatch):
    db = FakeDB()
    match = SimpleNamespace(
        id=77,
        league_key="EPL",
        home_team="Home FC",
        away_team="Away FC",
        kickoff_utc=None,
    )
    result = {
        "status": "partial",
        "recommendation_eligible": False,
        "league_key": "EPL",
        "model_version": "fapro-softmax-1.3-kickoff-grouped",
        "draw_validation": {"status": "blocked", "reason": "Draw gate not passed."},
        "one_x_two_prediction": {
            "status": "research_only",
            "probabilities": {"home_win": 42.0, "draw": 29.0, "away_win": 29.0},
            "recommendation_eligible": False,
        },
    }
    monkeypatch.setattr(prediction_service, "validate_prediction_prerequisites", lambda *_: None)
    monkeypatch.setattr(prediction_service, "resolve_team_ids", lambda *_: ("home-id", "away-id"))
    monkeypatch.setattr(prediction_service, "predict_from_league_model", lambda *_args, **_kwargs: result)

    response = prediction_service.run_prediction(db, match)

    assert response["run_id"] == 123
    assert response["status"] == "partial"
    assert response["one_x_two_prediction"]["probabilities"]["draw"] == 29.0
    assert response["recommendation_eligible"] is False
    assert db.run.status == "partial"
    assert db.run.reason == "Draw gate not passed."
