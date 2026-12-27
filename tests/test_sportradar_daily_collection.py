import json

import pytest

from app.config import settings
from scripts import sportradar_daily_collection as daily


@pytest.mark.asyncio
async def test_daily_collection_stops_before_provider_calls_without_api_key(monkeypatch, capsys):
    monkeypatch.setattr(settings, "sportradar_api_key", None)

    async def unexpected_call(_league):
        raise AssertionError("provider must not be called without an API key")

    monkeypatch.setattr(daily, "_run_league", unexpected_call)

    exit_code = await daily.main()

    assert exit_code == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "SPORTRADAR_API_KEY_missing"


@pytest.mark.asyncio
async def test_daily_collection_runs_each_configured_league_once(monkeypatch, capsys):
    monkeypatch.setattr(settings, "sportradar_api_key", "test-key")
    monkeypatch.setattr(daily, "AUTO_LEAGUES", ["EPL", "LALIGA"])
    processed = []

    async def fake_run_league(league):
        processed.append(league)
        return True

    monkeypatch.setattr(daily, "_run_league", fake_run_league)
    monkeypatch.setattr(daily, "_state", {"historical_results": []})

    exit_code = await daily.main()

    output = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert processed == ["EPL", "LALIGA"]
    assert output["status"] == "completed"
    assert output["leagues_processed"] == 2
    assert output["leagues_total"] == 2
