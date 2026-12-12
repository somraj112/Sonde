"""Initial application shell, before the agent integration is implemented."""

import reflex as rx


def feature(title: str, description: str) -> rx.Component:
    return rx.box(
        rx.vstack(
            rx.heading(title, size="4", color="#E9F0EE"),
            rx.text(description, size="2", color="#A2B2B6", line_height="1.7"),
            align="start",
            spacing="2",
        ),
        padding="1.4rem",
        border="1px solid #27353A",
        border_radius="12px",
        background="#101B20",
        width="100%",
    )


def home() -> rx.Component:
    return rx.box(
        rx.box(
            rx.hstack(
                rx.hstack(
                    rx.text("◉", color="#70DEC1", size="5"),
                    rx.heading("sonde.", size="6", letter_spacing="-0.06em"),
                    align="center",
                    spacing="2",
                ),
                rx.spacer(),
                rx.badge("Development preview", color_scheme="teal", variant="soft"),
                align="center",
                width="100%",
                max_width="1100px",
                margin="0 auto",
            ),
            padding="1.2rem clamp(1rem, 5vw, 4rem)",
            border_bottom="1px solid #27353A",
        ),
        rx.vstack(
            rx.text(
                "LIVE TALENT MARKET INTELLIGENCE",
                color="#70DEC1",
                font_size="0.75rem",
                letter_spacing="0.16em",
                font_weight="600",
            ),
            rx.heading(
                "From hiring intent to market intelligence.",
                font_size="clamp(2rem, 6vw, 4rem)",
                max_width="800px",
                line_height="1.1",
                letter_spacing="-0.045em",
            ),
            rx.text(
                "Sonde will turn real job postings into an evidence-backed view of demand, "
                "compensation and skills, with a human in the loop.",
                color="#A2B2B6",
                max_width="640px",
                font_size="1.05rem",
                line_height="1.75",
            ),
            rx.box(
                rx.hstack(
                    rx.box(width="8px", height="8px", border_radius="50%", background="#70DEC1"),
                    rx.text("Foundation ready · agent integration pending", size="2"),
                    align="center",
                    spacing="2",
                ),
                border="1px solid #27353A",
                border_radius="8px",
                padding="0.7rem 1rem",
                color="#A2B2B6",
            ),
            rx.grid(
                feature("01 / Demand", "Discover relevant openings and active hiring employers."),
                feature("02 / Compensation", "Compare normalized salary ranges and disclosure."),
                feature("03 / Skills", "Identify skills requested in actual job postings."),
                columns=rx.breakpoints(initial="1", md="3"),
                spacing="4",
                width="100%",
                margin_top="1.5rem",
            ),
            align="start",
            spacing="5",
            max_width="1100px",
            margin="0 auto",
            padding="clamp(2rem, 8vw, 6rem) clamp(1rem, 5vw, 4rem)",
        ),
        min_height="100vh",
        background="#0B1418",
        color="#E9F0EE",
    )
