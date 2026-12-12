"""Reflex application configuration."""

import reflex as rx

from sonde.config import get_settings

config = rx.Config(
    app_name="sonde",
    backend_host="127.0.0.1",
    **(
        {}
        if get_settings().sonde_hosted
        else {"cors_allowed_origins": ["http://localhost:3000", "http://127.0.0.1:3000"]}
    ),
    default_color_mode="system",
    plugins=[
        rx.plugins.RadixThemesPlugin(theme=rx.theme(appearance="inherit", accent_color="grass"))
    ],
)
