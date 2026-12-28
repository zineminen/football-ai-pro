import asyncio
from app.services.openfootball_primeira_collector import normalize_primeira_liga_payload, _score


def test_normalizes_only_primeira_liga_finished_scores():
    payload = {
        "name": "Portuguese Primeira Liga 2025/26",
        "matches": [
            {"round": "Matchday 1", "date": "2025-08-08", "time": "20:15",
             "team1": "Casa Pia AC", "team2": "Sporting CP",
             "score": {"ft": [0, 2], "ht": [0, 1]}},
            {"round": "Matchday 2", "date": "2025-08-15", "team1": "AVS",
             "team2": "Casa Pia AC"},
        ],
    }
    rows = normalize_primeira_liga_payload(payload, "2025-26")
    assert len(rows) == 1
    assert rows[0]["home_score"] == 0 and rows[0]["away_score"] == 2
    assert rows[0]["provider_match_id"].startswith("of:")
    assert rows[0]["kickoff_utc"].endswith("+00:00")


def test_accepts_source_alternate_score_shape():
    assert _score({"score": [1, 1]}) == (1, 1)


def test_rejects_non_primeira_competition():
    try:
        normalize_primeira_liga_payload({"name": "Liga Portugal 2", "matches": []}, "2025-26")
    except ValueError as exc:
        assert "not Primeira Liga" in str(exc)
    else:
        raise AssertionError("non-top-flight competition must be rejected")
