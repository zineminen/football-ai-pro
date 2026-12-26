from app.config import settings
from app.providers.base import ProviderStatus, ProviderNotConfigured

class ApiFootballClient:
    def status(self) -> ProviderStatus:
        ready = bool(settings.api_football_api_key)
        return ProviderStatus("api_football", ready,
            "API key present; subscription coverage and endpoint validation still required."
            if ready else "API_FOOTBALL_API_KEY is not configured.")

    async def fetch_match_data(self, *args, **kwargs):
        if not settings.api_football_api_key:
            raise ProviderNotConfigured("API-Football API key is missing.")
        raise NotImplementedError("Implement subscribed API-Football endpoints and response normalization before collection.")
