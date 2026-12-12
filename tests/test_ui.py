"""Smoke test the UI component tree without starting a browser or server."""

import reflex as rx

from sonde.ui.home import home


def test_home_page_opens_directly_to_the_scout():
    page = home()
    assert isinstance(page, rx.Component)
    markup = str(page)
    assert "Start scout" in markup
    assert "Demo passcode" not in markup
