"""Verify that configuration can be used without disclosing credentials."""

import sys

import pytest

from sonde.agent import __main__ as cli
from sonde.agent.persistence import Connection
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
        database_url_unpooled="",
    )
    assert settings.groq_api_key is None
    assert settings.adzuna_app_id is None
    assert settings.adzuna_app_key is None
    assert settings.database_url is None
    assert settings.database_url_unpooled is None


def test_environment_secrets_are_masked(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-not-a-real-key")
    settings = Settings(_env_file=None)
    assert settings.groq_api_key.get_secret_value() == "test-not-a-real-key"
    assert "test-not-a-real-key" not in repr(settings)


@pytest.mark.parametrize(
    "pooler_url",
    [
        "postgresql://test-user:test-password@ep-example-pooler.us-east-2.aws.neon.tech/app",
        "postgresql:///app?host=ep-example-pooler.us-east-2.aws.neon.tech&user=test-user"
        "&password=test-password",
    ],
    ids=["authority-host", "query-host"],
)
def test_cli_rejects_neon_pooler_without_connecting(pooler_url, monkeypatch, capsys):
    settings = Settings(_env_file=None, database_url=pooler_url, database_url_unpooled="")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(sys, "argv", ["sonde.agent", "--history"])

    def unexpected_connect(*args, **kwargs):
        pytest.fail("The CLI tried to connect to a Neon transaction pooler")

    monkeypatch.setattr(Connection, "connect", unexpected_connect)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "session-level advisory locks" in error
    assert "Set DATABASE_URL_UNPOOLED to a direct connection" in error
    assert "test-password" not in error
    assert "ep-example" not in error
