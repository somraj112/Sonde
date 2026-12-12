"""Reflex entry point; the agent is independent of the web framework."""

import reflex as rx

from sonde.ui.home import home
from sonde.ui.scout import ScoutState

app = rx.App(stylesheets=["/sonde.css"])
app.add_page(
    home,
    route="/",
    title="Sonde — Live Talent Market Intelligence",
    on_load=ScoutState.load_workspace,
)
