from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_env: str = "development"
    database_url: str = "sqlite:///./football_ai_pro.db"
    sportradar_api_key: str | None = None
    api_football_api_key: str | None = None
    require_verified_data: bool = True
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
