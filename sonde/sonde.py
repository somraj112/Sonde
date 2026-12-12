"""Reflex entry point; the agent is independent of the web framework."""

import reflex as rx

from sonde.ui.home import home

app = rx.App(
    theme=rx.theme(appearance="dark", accent_color="teal", radius="medium"),
)
app.add_page(home, route="/", title="Sonde — Live Talent Market Intelligence")
