import httpx
import pytest
from app.providers.sportmonks import SportmonksClient

@pytest.mark.asyncio
async def test_primeira_liga_search_accepts_only_exact_portugal_senior_league():
    payload={"data":[
        {"id":900,"sport_id":1,"name":"Primeira Liga","type":"league","sub_type":"domestic","country":{"name":"Portugal"},"seasons":[
            {"id":1,"name":"2023/2024","finished":True},
            {"id":2,"name":"2024/2025","finished":True},
            {"id":3,"name":"2025/2026","finished":True}]},
        {"id":901,"sport_id":1,"name":"Liga Revelacao U23","type":"league","sub_type":"domestic","country":{"name":"Portugal"},"seasons":[]},
        {"id":902,"sport_id":1,"name":"Primeira Liga","type":"league","sub_type":"domestic","country":{"name":"Brazil"},"seasons":[]},
    ]}
    async def handler(request):
        assert request.url.path.endswith("/leagues/search/Primeira%20Liga") or request.url.path.endswith("/leagues/search/Primeira Liga")
        assert request.url.params.get("include")=="country;seasons"
        return httpx.Response(200,json=payload)
    transport=httpx.MockTransport(handler)
    client=SportmonksClient("test-token",transport=transport)
    result=await client.find_primeira_liga()
    assert result["status"]=="identified"
    assert result["competition"]["id"]==900
    assert result["target_season_count"]==3
    assert result["all_three_target_seasons_available"] is True
    assert result["persisted"] is False
    assert result["training_enabled"] is False

@pytest.mark.asyncio
async def test_primeira_liga_search_rejects_ambiguous_identity():
    payload={"data":[
        {"id":1,"sport_id":1,"name":"Primeira Liga","type":"league","sub_type":"domestic","country":{"name":"Portugal"},"seasons":[]},
        {"id":2,"sport_id":1,"name":"Primeira Liga","type":"league","sub_type":"domestic","country":{"name":"Portugal"},"seasons":[]},
    ]}
    async def handler(request):
        return httpx.Response(200,json=payload)
    client=SportmonksClient("test-token",transport=httpx.MockTransport(handler))
    result=await client.find_primeira_liga()
    assert result["status"]=="identity_ambiguous"
    assert result["candidate_count"]==2
