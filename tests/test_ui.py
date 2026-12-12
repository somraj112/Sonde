"""Smoke test the UI component tree without starting a browser or server."""

import reflex as rx

from sonde.ui.home import home


def test_home_page_builds():
    assert isinstance(home(), rx.Component)
