"""Verify that configuration can be used without disclosing credentials."""

from sonde.config import Settings


def test_default_models(monkeypatch):
    monkeypatch.delenv("SONDE_MODEL", raising=False)
    monkeypatch.delenv("SONDE_FALLBACK_MODEL", raising=False)
    settings = Settings(_env_file=None)
    assert settings.sonde_model == "openai/gpt-oss-120b"
    assert settings.sonde_fallback_model == "openai/gpt-oss-20b"


def test_blank_credentials():
    settings = Settings(
        _env_file=None,
        groq_api_key="",
        adzuna_app_id="  ",
        adzuna_app_key="",
        database_url="",
    )
    assert settings.groq_api_key is None
    assert settings.adzuna_app_id is None
    assert settings.adzuna_app_key is None
    assert settings.database_url is None


def test_environment_secrets_are_masked(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-not-a-real-key")
    settings = Settings(_env_file=None)
    assert settings.groq_api_key.get_secret_value() == "test-not-a-real-key"
    assert "test-not-a-real-key" not in repr(settings)
