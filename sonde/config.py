"""Server-side environment configuration. No credentials are sent to the UI."""

from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration is loaded lazily; the scaffold runs without API credentials."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    groq_api_key: SecretStr | None = None
    sonde_model: str = "openai/gpt-oss-120b"
    sonde_fallback_model: str = "openai/gpt-oss-20b"
    adzuna_app_id: str | None = None
    adzuna_app_key: SecretStr | None = None
    database_url: SecretStr | None = None
    database_url_unpooled: SecretStr | None = None
    sonde_hosted: bool = False
    sonde_demo_passcode: SecretStr | None = None
    sonde_demo_actions_per_day: int = Field(default=8, ge=1, le=100)
    sonde_adzuna_calls_per_run: int = Field(default=3, ge=1, le=3)

    @field_validator(
        "groq_api_key",
        "adzuna_app_id",
        "adzuna_app_key",
        "database_url",
        "database_url_unpooled",
        "sonde_demo_passcode",
        mode="before",
    )
    @classmethod
    def empty_to_none(cls, value: object) -> object:
        """Treat blank placeholders in .env as unset, rather than credentials."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def checkpoint_url(self) -> SecretStr | None:
        """Prefer a direct connection for PostgreSQL session advisory locks."""
        return self.database_url_unpooled or self.database_url

    @property
    def protected_workspace(self) -> bool:
        return self.sonde_hosted or self.sonde_demo_passcode is not None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings when a server-side feature needs them."""
    return Settings()
