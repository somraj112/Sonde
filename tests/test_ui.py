"""Smoke test the UI component tree without starting a browser or server."""

import pytest
import reflex as rx

from sonde.agent.runs import RunUnavailable
from sonde.config import Settings
from sonde.ui.home import home
from sonde.ui.scout import ScoutState


def test_home_page_builds():
    assert isinstance(home(), rx.Component)


def test_hosted_workspace_fails_closed_without_a_passcode(monkeypatch):
    from sonde.ui import scout

    settings = Settings(_env_file=None, sonde_hosted=True, sonde_demo_passcode="")
    monkeypatch.setattr(scout, "get_settings", lambda: settings)
    state = ScoutState(_reflex_internal_init=True)
    assert state.access_required
    state.unlock({"passcode": ""})
    assert state.access_required
    with pytest.raises(RunUnavailable, match="Unlock the workspace"):
        state._workspace()


def test_workspace_unlock_checks_passcode_on_the_server(monkeypatch):
    from sonde.ui import scout

    passcode = "a-fake-workspace-passcode-for-tests"
    settings = Settings(_env_file=None, sonde_hosted=True, sonde_demo_passcode=passcode)
    monkeypatch.setattr(scout, "get_settings", lambda: settings)
    state = ScoutState(_reflex_internal_init=True)
    state.unlock({"passcode": "wrong"})
    assert state.access_required
    state.unlock({"passcode": passcode})
    assert not state.access_required
    assert passcode not in str(state.dict())
