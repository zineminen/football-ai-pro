"""Protected, read-only Sportmonks Primeira Liga coverage audit."""
from __future__ import annotations
import secrets, time
from fastapi import APIRouter, Header, HTTPException
from app.config import settings
from app.providers.base import ProviderNotConfigured
from app.providers.sportmonks import SportmonksClient, SportmonksAPIError

router=APIRouter()
_last_probe_at=0.0
PROBE_COOLDOWN_SECONDS=60

def _authorize(token: str | None) -> None:
    expected=settings.sportradar_test_token
    if not expected or not token or not secrets.compare_digest(token,expected):
        raise HTTPException(status_code=401,detail={"status":"unauthorized"})

@router.get("/v1/providers/sportmonks/primeira-liga-coverage-check")
@router.post("/v1/providers/sportmonks/primeira-liga-coverage-check")
async def sportmonks_primeira_liga_coverage_check(x_collection_token: str | None=Header(default=None)):
    global _last_probe_at
    _authorize(x_collection_token)
    client=SportmonksClient()
    if not client.configured:
        raise HTTPException(status_code=503,detail={"status":"not_configured","message":"SPORTMONKS_API_TOKEN is not configured."})
    remaining=PROBE_COOLDOWN_SECONDS-(time.monotonic()-_last_probe_at)
    if remaining>0:
        raise HTTPException(status_code=429,headers={"Retry-After":str(int(remaining)+1)},detail={"status":"cooldown","retry_after_seconds":int(remaining)+1})
    _last_probe_at=time.monotonic()
    try:
        result=await client.find_primeira_liga()
        return {"provider":"sportmonks","validation_scope":"one exact-name Portugal Primeira Liga search with country and seasons includes","probe":result,"fixtures_collected":False,"database_written":False,"model_training_enabled":False,"note":"A successful season catalogue check does not prove fixture-level completeness or result correctness. Candidate fixtures must be cross-verified before training."}
    except ProviderNotConfigured:
        raise HTTPException(status_code=503,detail={"status":"not_configured"}) from None
    except SportmonksAPIError as exc:
        status=429 if exc.category=="rate_limit" else 504 if exc.category=="timeout" else 403 if exc.category=="authentication_or_entitlement" else 502
        headers={"Retry-After":"60"} if status==429 else None
        raise HTTPException(status_code=status,headers=headers,detail={"status":"failed","category":exc.category,"upstream_status":exc.status_code,"message":str(exc)}) from None
