# Sonde

**Live Talent Market Intelligence**

Sonde is a human-in-the-loop AI agent designed to turn a hiring request into an evidence-backed market brief using real job postings. It aims to help hiring teams understand demand, compensation, requested skills and hiring outlook.

> Project status: Sonde runs in the CLI and a local Reflex workspace. Both use the same agent for clarification, Adzuna retrieval, batched Groq extraction, and PostgreSQL storage. Hosted deployment is planned.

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

Open `http://localhost:3000`. Set the Groq, Adzuna and direct PostgreSQL credentials in your ignored `.env` to run a scout through the workspace. Never commit `.env` or the assessment document.

### Use the Scout Workspace

1. Start a scout with a role and location. Optional preferences are available below them.
2. If Sonde asks for clarification, answer the questions and select **Continue scout**.
   You can refresh at this point or select the paused entry from **Run history**.
3. Open a finished brief in history to see its evidence links, search attempts, and
   limitations. Use **Download JSON** or **Download Markdown** to save a copy.

Use the same browser profile and origin to reopen your workspace after refresh or a
server restart. Clearing browser storage removes access to that workspace from the
browser. The local CLI can still inspect saved runs by ID, including runs started
before the dashboard existed.

The local workspace opens without a passcode. A hosted demo requires a shared
passcode and enforces a daily budget for live starts and clarification submissions.
See [deployment setup](docs/deployment.md) for configuration and verification.

### Try the intake graph (no credentials needed)

```bash
# Clear request — proceed to search readiness, with no interruption.
uv run python -m sonde.agent --role "Data Analyst" --location Bangalore

# Ambiguous request — answer targeted questions, then resume the same thread.
uv run python -m sonde.agent --role Engineer --location Texas
```

The CLI prints the validated request, status, questions/answers and run notes. At this milestone, `ready_for_search` means intake is done, not that a market search or report was performed. An unresolved request stops safely with `needs_input` after three clarification rounds. The deterministic clarification policy remains available for offline development.

### Try live Groq assessment

Create a key at [Groq Console](https://console.groq.com/keys), then set `GROQ_API_KEY` in your local `.env` (copy `.env.example` only if `.env` does not already exist). Never put the key in source code, a command-line argument, or a sample run. No key is required for offline tests.

```bash
# Clear request — no clarification expected.
uv run python -m sonde.agent --live --role "Data Analyst" --location Bangalore

# Ambiguous request — the model asks context-aware questions.
uv run python -m sonde.agent --live --role Engineer --location Texas
```

`--live` opts into sending the hiring request fields to Groq. Sonde uses the configured `SONDE_MODEL` (GPT-OSS 120B by default) and validates its structured response with Pydantic. If inference or validation fails, the configured distinct `SONDE_FALLBACK_MODEL` (GPT-OSS 20B by default) is attempted once. Authentication/permission errors are not retried; exhaustion ends with `assessment_failed`, a sanitized note, and no search. Live model behavior can vary. A small deterministic guard ensures known vague or broad terms such as `Engineer` and `Texas` still require clarification even when the model reports no questions. Explicit scopes such as `Entire state of Texas` pass this guard; the model can identify additional ambiguities. Even a valid response is not proof that the search scope is semantically correct. The model is never allowed to modify the request directly.

### Retrieve live job postings (Groq + Adzuna)

Set `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` in the ignored local `.env` alongside the Groq key. See the [Adzuna API dashboard](https://developer.adzuna.com/) for your account-specific trial and usage limits. `--search` implies `--live` and actually consumes jobs API calls. The ordinary `--live` command only assesses intake.

```bash
# Clear request: up to three Adzuna calls; no credentials are printed.
uv run python -m sonde.agent --search --role "Data Analyst" --location Bangalore

# Ambiguous request: no retrieval until clarification is complete.
uv run python -m sonde.agent --search --role Engineer --location Texas
```

The search planner resolves a supported country and suggests closely related titles. The model chooses the title and page using a LangChain `search_jobs` tool; the graph fixes geography and the request budget. Each run has a target of 25 relevant unique postings, requests at most 50 ads per page, and makes at most three Adzuna calls (initial 30-day lookback, then 60 and 90 days if necessary). There are no hidden network retries. API errors stop the run and preserve already collected evidence. `retrieval_complete` means the sample target was met; `retrieval_partial` means limited evidence; `retrieval_failed` means planning or retrieval failed before collecting evidence. These are not market briefs.

The CLI displays the plan, per-call counts, unique sample size, run notes and five traceable source links. Full normalized records remain in graph state for later analysis. `provider_total` is the provider's estimate for that individual query; do not sum these counts across overlapping searches. Title filtering is lexical and geography is primarily provider-filtered (local searches use a 25 km radius); missing or contradictory locations are rejected where possible. Optional seniority/work-mode constraints are retained but not hard filters. Raw salary values are in local currency; unknown pay periods and prediction status are not invented.

Data source: [The Adzuna API](https://www.adzuna.co.uk/). Use this prototype for personal/academic evaluation only; review [Adzuna API terms](https://developer.adzuna.com/docs/terms_of_service) and attribution/licensing requirements before publishing job ads, salary estimates, or data, or using the app commercially. Do not commit credentials, raw API responses, or credential-bearing URLs. Do not enable verbose HTTP request logging with live Adzuna credentials, because its authentication parameters are in the URL.

### Generate a complete market brief

With both provider credentials configured, run:

```bash
uv run python -m sonde.agent --report --role "Data Analyst" --location Bangalore \
  --output-dir .sonde-runs/bangalore
```

For an ambiguous request:

```bash
uv run python -m sonde.agent --report --role Engineer --location Texas \
  --output-dir .sonde-runs/texas
```

`--report` implies live assessment and retrieval, so each run consumes up to three Adzuna calls. It sends small batches of posting titles and snippets to Groq for explicit skill/pay extraction (at most 12 ads and approximately 12,000 characters per batch); model responses with incorrect IDs are rejected, and unsupported mentions are discarded. All numerical statistics are calculated locally in Python. Batches run sequentially to respect provider quotas. Failed extraction batches are disclosed and do not trigger another Adzuna search. A report can still be produced with partial evidence; `report_complete` means retrieval and extraction completed, not that all ads disclosed comparable pay.

The same validated `MarketBrief` Pydantic object generates `brief.json` and `brief.md`. A brief includes demand and recency, named employer rankings, disclosure percentage, comparable annualized median and middle 50%, alias-normalized skill counts, recommendations, confidence tags, a directional outlook, evidence IDs/links, and the clarification exchange and run notes. The JSON includes per-skill, employer and annualized salary evidence. No raw job text is exported. Output directories are never overwritten; the suggested `.sonde-runs/` directory is ignored by Git. For public submission review the provider terms, attribution and source URLs before selecting sample briefs.

Pay is compared in local currency only. Explicit text amounts or non-predicted complete provider ranges with a known period are eligible. Range midpoints are annualized using 2,080 hours, 260 working days, 52 weeks or 12 months. Part-time pay, unknown period, unmatched currencies, open-ended ranges and provider predictions without actual disclosure are excluded from comparable statistics. A salary band requires at least five comparable postings; otherwise the report says it is unavailable.

Confidence is relative to the observed sample: High at 25+ supporting ads and 70%+ coverage, Medium at 10+ and 35%+, Low otherwise. These thresholds are conservative heuristics, not population-level confidence intervals. Hiring outlook uses limited demand-pressure signals, always Low confidence: neither candidate supply nor time-to-fill is known.

### Resume a run and view saved reports

Set `DATABASE_URL` in the ignored `.env` file to a direct PostgreSQL connection string
for a Sonde database. If you linked the project with the Neon CLI, Sonde uses the
`DATABASE_URL_UNPOOLED` entry it provides for migrations and session advisory locks.
If you set only `DATABASE_URL`, it must be a direct connection. Sonde rejects recognized
Neon transaction-pooler endpoints before connecting.
Use TLS for a hosted instance. The first run creates LangGraph's
checkpoint tables and the `sonde_runs` table, so the database role needs permission to
create tables and indexes in its schema. When both URLs are blank, runs use in-memory checkpoints.

```bash
# The CLI prints a run ID. Press Ctrl+C at a clarification prompt to pause.
uv run python -m sonde.agent --role Engineer --location Bangalore
uv run python -m sonde.agent --resume <run-id>

uv run python -m sonde.agent --history
uv run python -m sonde.agent --show-report <report-run-id>
```

Resume uses the original mode and saved request. Live runs still need their provider
credentials when resumed. History lists the 50 newest runs and shows the final request,
outcome, sample count and search attempts when the run finishes. An unset completion time
means there is no archived result yet. Complete and partial briefs are stored as JSON and
Markdown. Each run has one history row, so reopening a completed run does not duplicate
it or repeat provider calls. A completed CLI report can also be re-exported via
`--resume <run-id> --output-dir <new-directory>`.

Checkpoints can contain hiring requests, clarification answers and job snippets. Restrict
database access accordingly. Restart recovery is supported at a clarification prompt.

### Quality checks

```bash
uv run ruff check .
uv run pytest
```

Set `SONDE_TEST_DATABASE_URL` to a disposable PostgreSQL database to include the database
integration test. The test creates checkpoint tables and writes a test run with simulated
provider responses.

## Repository layout

```text
sonde/             Reflex entry point and server-side Python package
  ui/              Web pages and components
  agent/           LangGraph intake, retrieval and analysis nodes
  services/        Groq inference and Adzuna retrieval adapters
  analytics/       Grounded extraction, salary normalization and brief rendering
tests/             Automated tests
samples/           Reproducible live-run artifacts (planned)
docs/              Architecture and deployment notes
```

## Build milestones

- [x] Repository scaffold, configuration and UI development preview
- [x] Typed agent state, graph skeleton and human-in-the-loop clarification
- [x] Groq-backed assessment and structured model outputs
- [x] Adzuna tool calling, filtering, deduplication and bounded search retries
- [x] Batch analysis, evidence-backed structured reports and exports
- [x] PostgreSQL checkpoints, saved reports and search history
- [x] Reflex workspace, clarification, report evidence and run history
- [x] Private demo access, live usage limits, and deployment configuration
- [ ] Hosted release verification
- [ ] Edge-case tests, two genuine sample runs and walkthrough

## Known limitations

Offline mode uses conservative rules for ambiguous titles and locations. Live mode requires a valid Groq key and access to the configured models. Market coverage, geographic precision, and title relevance are limited to the provider and current filtering policy. Free infrastructure and model quotas can limit retrieval and extraction throughput. Missing or truncated pay and skill evidence can make some recommendations unavailable.
