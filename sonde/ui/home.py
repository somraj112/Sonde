"""Sonde's Scout Workspace, run history, and evidence-backed brief."""

import reflex as rx

from sonde.agent.state import QuestionData
from sonde.ui.scout import EvidenceLink, InsightCard, Metric, ScoutState


def input_field(label: str, name: str, placeholder: str) -> rx.Component:
    return rx.el.div(
        rx.el.label(label, html_for=name),
        rx.el.input(
            id=name,
            name=name,
            placeholder=placeholder,
            max_length=250,
            disabled=ScoutState.busy,
        ),
        class_name="scout-field",
    )


def new_scout() -> rx.Component:
    return rx.el.section(
        rx.el.h1("Scout a market", class_name="scout-title"),
        rx.el.p("Research hiring demand, pay, and skills for a role and location."),
        rx.form(
            rx.el.div(
                input_field("Role", "role", "Data Analyst"),
                input_field("Location", "location", "Bangalore"),
                rx.el.button(
                    "Start scout",
                    type="submit",
                    disabled=ScoutState.busy | ~ScoutState.initialized,
                    class_name="scout-primary",
                ),
                class_name="scout-search",
            ),
            rx.el.details(
                rx.el.summary("Search preferences"),
                rx.el.div(
                    input_field("Seniority", "seniority", "Mid-level"),
                    input_field("Work arrangement", "work_mode", "Hybrid"),
                    input_field("Currency", "currency", "INR"),
                    class_name="scout-filters",
                ),
                class_name="scout-details",
            ),
            on_submit=ScoutState.start,
            class_name="scout-form",
        ),
        class_name="scout-intro",
    )


def history_row(row: rx.Var[dict[str, str]]) -> rx.Component:
    active = row["id"] == ScoutState.selected_run
    return rx.el.li(
        rx.el.button(
            rx.el.span(
                rx.el.strong(row["role"]),
                rx.el.span(row["location"], class_name="scout-muted"),
                class_name="scout-history-title",
            ),
            rx.el.span(
                rx.el.span(row["status"], class_name="scout-history-status"),
                rx.el.span(row["date"], class_name="scout-muted"),
                class_name="scout-history-meta",
            ),
            rx.icon("chevron_right", size=16, aria_hidden=True),
            on_click=ScoutState.open_run(row["id"]),
            disabled=ScoutState.busy,
            aria_current=rx.cond(active, "true", "false"),
            class_name="scout-history-row",
            type="button",
        ),
    )


def history() -> rx.Component:
    return rx.el.section(
        rx.el.h2("Run history"),
        rx.cond(
            ScoutState.history,
            rx.el.ul(rx.foreach(ScoutState.history, history_row), class_name="scout-history-list"),
            rx.el.p("No runs yet.", class_name="scout-muted"),
        ),
        id="run-history",
        class_name="scout-section",
    )


def question_input(question: rx.Var[QuestionData]) -> rx.Component:
    field_id = "answer-" + question["field"]
    return rx.el.div(
        rx.el.label(question["prompt"], html_for=field_id),
        rx.el.input(
            id=field_id,
            name=question["field"],
            required=True,
            max_length=250,
            disabled=ScoutState.busy,
        ),
        class_name="scout-field",
    )


def clarification() -> rx.Component:
    return rx.el.section(
        rx.el.h3("Clarify the request"),
        rx.form(
            rx.foreach(ScoutState.questions, question_input),
            rx.el.button(
                "Continue scout",
                type="submit",
                disabled=ScoutState.busy,
                class_name="scout-primary",
            ),
            on_submit=ScoutState.answer(ScoutState.selected_run, ScoutState.question_set),
            key=ScoutState.question_set,
            class_name="scout-clarification",
        ),
        class_name="scout-questions",
    )


def metric_item(metric: rx.Var[Metric]) -> rx.Component:
    return rx.el.div(
        rx.el.dt(metric["label"]),
        rx.el.dd(metric["value"], class_name="scout-metric-value"),
        rx.el.dd(metric["detail"], class_name="scout-muted"),
    )


def evidence_link(link: rx.Var[EvidenceLink]) -> rx.Component:
    return rx.link(link["label"], href=link["url"], is_external=True, class_name="scout-link")


def insight_row(insight: rx.Var[InsightCard]) -> rx.Component:
    return rx.el.div(
        rx.el.span(insight["label"], class_name="scout-muted scout-meta"),
        rx.el.p(insight["finding"]),
        rx.cond(
            insight["links"],
            rx.el.details(
                rx.el.summary(insight["support"]),
                rx.el.div(rx.foreach(insight["links"], evidence_link), class_name="scout-sources"),
                class_name="scout-details",
            ),
            rx.el.p(insight["support"], class_name="scout-muted scout-meta"),
        ),
        class_name="scout-insight",
    )


def text_list(items: rx.Var[list[str]]) -> rx.Component:
    return rx.el.ul(rx.foreach(items, lambda item: rx.el.li(item)), class_name="scout-text-list")


def ranking(title: str, items: rx.Var[list[str]]) -> rx.Component:
    return rx.el.section(
        rx.el.h3(title),
        rx.cond(
            items, text_list(items), rx.el.p("No data in this sample.", class_name="scout-muted")
        ),
    )


def market_brief() -> rx.Component:
    return rx.el.article(
        rx.el.div(
            rx.el.p("Evidence as of " + ScoutState.as_of, class_name="scout-muted scout-meta"),
            rx.el.div(
                rx.el.button(
                    "Download JSON", on_click=ScoutState.download_json, class_name="scout-quiet"
                ),
                rx.el.button(
                    "Download Markdown",
                    on_click=ScoutState.download_markdown,
                    class_name="scout-quiet",
                ),
                class_name="scout-downloads",
            ),
            class_name="scout-toolbar",
        ),
        rx.el.dl(rx.foreach(ScoutState.metrics, metric_item), class_name="scout-metrics"),
        text_list(ScoutState.summaries),
        rx.el.section(
            rx.el.h3("Evidence and insights"),
            rx.foreach(ScoutState.insights, insight_row),
            class_name="scout-brief-section",
        ),
        rx.el.section(
            rx.el.h3("Recommendations"),
            text_list(ScoutState.recommendations),
            class_name="scout-brief-section",
        ),
        rx.el.div(
            ranking("Top employers", ScoutState.employers),
            ranking("Requested skills", ScoutState.skills),
            class_name="scout-rankings scout-brief-section",
        ),
        rx.el.details(
            rx.el.summary("Search attempts, clarification and method"),
            rx.cond(ScoutState.attempts, text_list(ScoutState.attempts)),
            rx.cond(ScoutState.exchanges, text_list(ScoutState.exchanges)),
            rx.cond(ScoutState.notes, text_list(ScoutState.notes)),
            text_list(ScoutState.assumptions),
            rx.el.div(rx.foreach(ScoutState.source, evidence_link), class_name="scout-sources"),
            class_name="scout-details scout-brief-section",
        ),
        class_name="scout-report",
        aria_label="Market brief",
    )


def run_panel() -> rx.Component:
    return rx.cond(
        ScoutState.busy | ScoutState.error | ScoutState.status,
        rx.el.section(
            rx.cond(
                ScoutState.busy,
                rx.el.div(
                    rx.spinner(size="1"),
                    rx.el.span(ScoutState.phase),
                    role="status",
                    class_name="scout-progress",
                ),
            ),
            rx.cond(
                ScoutState.error, rx.el.p(ScoutState.error, role="alert", class_name="scout-error")
            ),
            rx.cond(
                ScoutState.status,
                rx.el.div(
                    rx.el.div(
                        rx.el.h2(ScoutState.role | "Role to confirm"),
                        rx.el.p(
                            ScoutState.location | "Location to confirm", class_name="scout-muted"
                        ),
                    ),
                    rx.el.span(ScoutState.status_label, class_name="scout-status"),
                    class_name="scout-run-header",
                ),
            ),
            rx.cond(ScoutState.questions, clarification()),
            rx.cond(ScoutState.metrics, market_brief()),
            rx.cond(
                ScoutState.status & ~ScoutState.metrics & ~ScoutState.questions,
                rx.el.div(
                    rx.cond(
                        ScoutState.status == "running",
                        rx.el.button(
                            "Refresh status",
                            on_click=ScoutState.open_run(ScoutState.selected_run),
                            disabled=ScoutState.busy,
                            class_name="scout-quiet",
                        ),
                    ),
                    rx.cond(
                        ScoutState.status == "interrupted",
                        rx.el.p("This run stopped before it saved a brief. Start a new scout."),
                    ),
                    text_list(ScoutState.notes),
                ),
            ),
            class_name="scout-section",
            aria_label="Scout result",
        ),
    )


def theme_toggle() -> rx.Component:
    return rx.color_mode_cond(
        light=rx.el.button(
            rx.icon("moon", size=15, aria_hidden=True),
            "Dark",
            aria_label="Switch to dark mode",
            on_click=rx.toggle_color_mode,
            class_name="scout-theme",
            type="button",
        ),
        dark=rx.el.button(
            rx.icon("sun", size=15, aria_hidden=True),
            "Light",
            aria_label="Switch to light mode",
            on_click=rx.toggle_color_mode,
            class_name="scout-theme",
            type="button",
        ),
    )


def access_form() -> rx.Component:
    return rx.el.section(
        rx.el.h1("Open the workspace", class_name="scout-title"),
        rx.el.p("Enter your Sonde demo passcode."),
        rx.form(
            rx.el.div(
                rx.el.label("Demo passcode", html_for="demo-passcode"),
                rx.el.input(
                    type="password",
                    id="demo-passcode",
                    name="passcode",
                    required=True,
                    auto_complete="current-password",
                    max_length=256,
                ),
                class_name="scout-field",
            ),
            rx.el.button("Unlock Sonde", type="submit", class_name="scout-primary"),
            on_submit=ScoutState.unlock,
            reset_on_submit=True,
            class_name="scout-clarification scout-form",
        ),
        rx.cond(
            ScoutState.access_error,
            rx.el.p(ScoutState.access_error, role="alert", class_name="scout-error"),
        ),
        class_name="scout-intro",
    )


def home() -> rx.Component:
    return rx.el.div(
        rx.el.header(
            rx.el.div(
                rx.el.span("sonde", rx.el.span("."), class_name="scout-wordmark"),
                rx.el.nav(
                    rx.cond(~ScoutState.access_required, rx.el.a("History", href="#run-history")),
                    theme_toggle(),
                    aria_label="Workspace",
                ),
                class_name="scout-wrap scout-header",
            ),
            class_name="scout-top",
        ),
        rx.el.main(
            rx.cond(
                ScoutState.access_required,
                access_form(),
                rx.el.div(new_scout(), run_panel(), history()),
            ),
            class_name="scout-wrap scout-main",
        ),
        class_name=rx.color_mode_cond("scout-shell scout-light", "scout-shell scout-dark"),
    )
