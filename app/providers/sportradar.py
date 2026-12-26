from app.config import settings
from app.providers.base import ProviderStatus, ProviderNotConfigured

class SportradarClient:
    def status(self) -> ProviderStatus:
        ready = bool(settings.sportradar_api_key)
        return ProviderStatus("sportradar", ready,
            "API key present; product entitlement and endpoint validation still required."
            if ready else "SPORTRADAR_API_KEY is not configured.")

    async def fetch_match_data(self, *args, **kwargs):
        if not settings.sportradar_api_key:
            raise ProviderNotConfigured("Sportradar API key is missing.")
        raise NotImplementedError("Implement licensed Sportradar endpoints, normalization and rate limits before collection.")
