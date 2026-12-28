from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "development"
    database_url: str = "sqlite:///./football_ai_pro.db"
    sportradar_api_key: str | None = Field(default=None, repr=False)
    sportradar_odds_api_key: str | None = Field(default=None, repr=False)
    sportradar_extended_api_key: str | None = Field(default=None, repr=False)
    sportradar_test_token: str | None = Field(default=None, repr=False)
    # Dedicated internal token used by GitHub Actions upcoming-fixture refresh.
    fap_collection_token: str | None = Field(default=None, repr=False)
    # Must match the access level enabled for this API key in Sportradar.
    sportradar_access_level: str = "trial"
    sportradar_language: str = "en"
    sportradar_timeout_seconds: float = 12.0
    # Keep long-running ingestion out of the web process by default.
    sportradar_auto_collection_enabled: bool = False
    # Hard exclusion policy: provider APIs are not crawler sources.
    excluded_data_providers: str = "sportradar,api_football"
    api_football_api_key: str | None = Field(default=None, repr=False)
    require_verified_data: bool = True

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
