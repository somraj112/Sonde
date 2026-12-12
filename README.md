# Sonde

**Live Talent Market Intelligence**

Sonde is a human-in-the-loop AI agent designed to turn a hiring request into an evidence-backed market brief using real job postings. It aims to help hiring teams understand demand, compensation, requested skills and hiring outlook.

> Project status: intake graph implemented. Try the offline CLI to see real LangGraph interrupts and resumption; live model inference, job retrieval, PostgreSQL, reports and deployment are not implemented yet.

## Planned architecture

- **Reflex** — web interface and server-side event handlers.
- **LangGraph** — typed state, conditional routing, interrupts and checkpointing.
- **LangChain + Groq** — model inference, structured extraction and jobs API tool calling.
- **Adzuna** — live job postings.
- **PostgreSQL (Neon)** — durable checkpoints and run history.
- **Pydantic** — schema validation; Python computes numerical statistics.

The agent will remain independent of Reflex so it can be tested and run from the CLI. Reports will distinguish sampled postings from market-wide estimates, disclose gaps in the evidence and avoid unsupported claims about candidate supply.

## Local development

Requirements: Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/). The default Python version is set in `.python-version`.

```bash
uv sync
cp .env.example .env
uv run reflex run
```

The first successful `uv sync` creates `uv.lock`; commit the lockfile to pin the resolved dependency set.

Open `http://localhost:3000`. The development preview does not require live API keys. For later features, populate `.env` with your own Groq, Adzuna and PostgreSQL credentials. Never commit `.env` or the assessment document.

### Try the intake graph (no credentials needed)

```bash
# Clear request — proceed to search readiness, with no interruption.
uv run python -m sonde.agent --role "Data Analyst" --location Bangalore

# Ambiguous request — answer targeted questions, then resume the same thread.
uv run python -m sonde.agent --role Engineer --location Texas
```

The CLI prints the validated request, status, questions/answers and run notes. At this milestone, `ready_for_search` means intake is done, not that a market search or report was performed. An unresolved request stops safely with `needs_input` after three clarification rounds. The deterministic clarification policy is a temporary offline implementation; it will be replaced by a model-backed assessor.

### Quality checks

```bash
uv run ruff check .
uv run pytest
```

## Repository layout

```text
sonde/             Reflex entry point and server-side Python package
  ui/              Web pages and components
  agent/           LangGraph intake, typed state and clarification
  services/        API, model and persistence adapters (planned)
  analytics/       Deterministic aggregation and normalization (planned)
tests/             Automated tests
samples/           Reproducible live-run artifacts (planned)
docs/              Architecture and deployment notes
```

## Build milestones

- [x] Repository scaffold, configuration and UI development preview
- [x] Typed agent state, graph skeleton and human-in-the-loop clarification
- [ ] Groq-backed assessment and structured model outputs
- [ ] Adzuna tool calling, filtering, deduplication and bounded search retries
- [ ] Batch analysis, evidence-backed structured reports and exports
- [ ] PostgreSQL persistence, dashboard integration and deployment
- [ ] Edge-case tests, two genuine sample runs and walkthrough

## Known limitations

The intake graph uses an in-memory checkpointer and conservative rules for ambiguous titles/locations. It does not gather live job postings, generate a market report, or connect to a database. Free infrastructure and model quotas will limit throughput when live processing is added.
