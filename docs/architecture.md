# Architecture decisions

## Separation of responsibilities

Reflex presents the interface and routes user events to a Python application service. LangGraph owns the workflow and state. The model interprets requests, selects tools and extracts structured evidence; deterministic Python code owns deduplication, counts, salary normalization and statistics. Reports are validated via Pydantic.

## Implemented intake graph (milestones 02–03)

```mermaid
flowchart TD
    S([START]) --> I[Intake]
    I --> A[Assess request]
    A -->|Clear| R([Ready for search])
    A -->|Questions needed| C[Clarify: interrupt]
    C -->|Command resume with answers| A
    A -->|Unresolved after 3 rounds| N([Needs input])
    A -->|Provider failure| F([Assessment failed])
```

`ScoutState` is a typed dictionary with the following checkpointed channels:

| Channel | Responsibility |
| --- | --- |
| `request` | Validated role, location and optional seniority, work mode, currency |
| `status` | Intake, awaiting clarification, ready for search, needs input, or assessment failed |
| `questions` | Up to three targeted, unique field questions from the latest assessment |
| `clarification_rounds` | Number of completed clarification rounds (maximum three) |
| `clarification_history` | Each round's questions, accepted answers and validation issues |
| `run_notes` | Non-fatal validation issues and unresolved request warnings |

Pydantic validates inputs and assessment results; only plain JSON-safe values enter the checkpoint. `build_graph` accepts an injected `RequestClarifier` and checkpointer. The default `RuleBasedClarifier` is a deliberately limited offline assessor. The CLI can explicitly select `GroqClarifier` for live inference. A unique thread ID is passed by the caller; cross-thread tests verify isolation. `InMemorySaver` enables pause and resume in one process, and PostgreSQL supports durable resumption.

On interruption, the payload contains the normalized request, round and questions. On resumption, the node validates the answers, updates only requested fields, records the turn, and routes back to assessment. All writes happen after `interrupt()` because the interrupted node re-enters on resume. If the user remains vague, the graph exits without starting retrieval. Ready-for-search ends the intake-only graph; when retrieval is enabled it routes to the planning node.

## Groq assessment (milestone 03)

`sonde.services.groq.GroqClarifier` implements the existing `RequestClarifier` contract using `ChatGroq.with_structured_output(RequestAssessment, method="json_schema", strict=True)`. The default GPT-OSS models support [Groq structured outputs](https://console.groq.com/docs/structured-outputs). A fixed system prompt describes the scope and constraints; the user's field values are serialized to JSON as a separate data message. Pydantic validates the response, including the maximum of three questions and unique, allowed fields. The graph independently requires clarification for missing, vague, or known underspecified role/location values (for example `Engineer` and `Texas`), even if the model asks no questions. A valid targeted model question takes priority over generic wording. Explicitly scoped geographic regions are accepted by this limited guard.

Each assessment attempts the primary model once, with a 20-second client timeout and no SDK retries. A distinct configured fallback receives at most one attempt if a provider or validation error occurs. Authentication and permission failures skip the fallback. The graph records a safe `assessment_failed` status if inference cannot complete, never silently switches to offline rules, and preserves any previously clarified answers. The three-round clarification limit remains enforced; at most four assessments can occur in a run (initial plus three resumed rounds).

The key stays server-side and raw provider exceptions are not written into state or normal warning logs. Automated tests exercise the real Groq SDK request/response path with a mock HTTP transport, not live credentials. Live model availability and semantic performance still require an authenticated smoke test.

## Bounded retrieval graph (milestone 04)

```mermaid
flowchart TD
    R([Ready for search]) --> P[Plan search: Groq structured output]
    P -->|Valid| T[Model selects bound search_jobs tool]
    P -->|Invalid/unsupported market| E([Retrieval failed])
    T --> A[Adzuna: one request]
    A -->|Valid page| D[Normalize, filter, deduplicate]
    A -->|API failure| F([Preserve partial evidence or fail safely])
    D -->|Target met or budget exhausted| Z([Retrieval complete or partial])
    D -->|Too few, retry budget remains| B[Broaden date window]
    B --> T
```

Additional checkpointed channels: `search_plan` (country, normalized location, scope, titles, target and current date window), `search_attempts` (one record per attempted Adzuna call including its query, provider count, malformed/irrelevant/duplicate/added counts and sanitized error), `search_retries` (0–2), and `postings` (deduplicated, normalized records with source ID/URL and local currency).

`GroqSearchController.plan` validates the country/title proposal with Pydantic, and `build_plan` retains the user's geographic scope and original role. Country heuristics cover explicit markets and the assessment examples; other locations rely on the model. Unsupported or conflicting country decisions stop before retrieval. The actual `@tool` named `search_jobs` is bound with `ChatGroq.bind_tools`; a model response must contain one valid call selecting a preplanned title and page. LangGraph validates then invokes it locally. The model sees prior attempt summaries when choosing a later query, never credentials, raw provider exceptions, or fabricated tool outputs.

The conditional edge after `fetch_postings` routes to `broaden_search` only while fewer than 25 unique relevant ads have been collected and the three-call cap has not been reached. Each broaden step increases the lookback without changing geography. Failed HTTP calls stop immediately to protect trial quota. In-memory checkpoints retain evidence even after a later failure. Provider counts are query-specific and overlapping; the unique sample count is distinct from market-wide demand. Missing salary values, unknown periods and prediction flags remain explicit so later compensation analysis can handle them correctly.

Provider contract: [Adzuna search documentation](https://developer.adzuna.com/docs/search). Deterministic tests use HTTP mock transports and cover actual LangChain tool binding, the request budget, missing data, provider failures and title/location filtering. Live API functionality still needs a user-authenticated smoke test. The relevance heuristic cannot guarantee semantic matches, and the provider's location hierarchy may vary across countries.

## Market analysis and structured briefs (milestone 05)

```mermaid
flowchart TD
    R([Retrieval complete or partial]) --> E[Analyse snippets in bounded batches]
    E --> V[Validate posting IDs and literal evidence]
    V --> M[Aggregate market metrics in Python]
    M --> B[Construct validated MarketBrief]
    B --> J[JSON export]
    B --> MD[Markdown rendering]
```

The optional `AnalysisWorkflow` adds `analyse_postings`, `aggregate_market`, and `write_brief` nodes. Retrieval failures before evidence collection stop without a fabricated brief; a successful but empty/partial sample can yield an explicitly low-evidence report. Earlier intake-only and retrieval-only modes stay available. New JSON-safe graph channels are `retrieval_status`, `analysis_extractions`, `analysis_batches`, `analysis_as_of`, `market_metrics`, `report`, and `report_markdown`. Each batch audit records requested/analysed count, discarded mentions and sanitized errors.

The model receives only posting IDs, titles and snippets. `GroqMarketExtractor` uses strict Pydantic structured output for up to 12 ads per batch and approximately 12,000 characters of inputs, with one distinct fallback model. The graph matches exact IDs, verifies literal evidence, canonicalizes skill aliases (e.g. Postgres/PostgreSQL) and retains at most one occurrence per posting. Batches are sequential and the aggregator works for arbitrary collection sizes; the test suite includes 205 postings. API access failures stop further model calls and preserve earlier extraction; validation failures omit only the affected batch. Adzuna is never called again merely because analysis failed.

All counts, employer rankings, recent postings, salary normalization, percentiles and evidence IDs come from Python, not model arithmetic. Salary disclosure and comparable salary coverage are separate: a non-predicted provider amount can count as disclosed while being excluded from numerical comparisons if its period is unknown. Explicit text ranges are parsed conservatively and normalized to annualized local-currency midpoints; predicted amounts, unverified periods, mismatched currencies and part-time amounts are excluded. Per-posting normalized amounts, source periods and basis are retained for reproducibility. Percentiles are inclusive linear interpolations over sorted midpoints. A recommendation uses the middle 50% only when at least five comparable values exist. No FX rate or missing salary is invented.

Confidence thresholds: High requires >=25 supporting distinct ads and >=70% evidence coverage, Medium >=10 and >=35%, otherwise Low. These are sample-strength tags, not statistical confidence intervals. The three-label hiring outlook is always Low: `Hard to fill` is a demand-pressure proxy for >=40 sampled ads, >=10 employers, >=70% date coverage and >=60% recent dated ads; `Favourable` requires >=15 ads, >=70% employer coverage, <=3 employers and an initial provider count <=25; otherwise `Competitive` is the conservative default, explicitly noting insufficient evidence for small samples. Candidate supply and fill time are not measured.

`MarketBrief` is validated with Pydantic, including evidence IDs and support counts, then rendered deterministically into both JSON and readable Markdown; this avoids a final LLM hallucinating metrics. Actual data is attributed to [The Adzuna API](https://www.adzuna.co.uk/) with traceable source links. Raw snippets and API credentials are not exported. See the README for limitations and provider terms.

## PostgreSQL persistence (milestone 06)

The CLI opens a direct PostgreSQL connection using `DATABASE_URL_UNPOOLED` when set
or `DATABASE_URL` otherwise, and compiles
the graph with LangGraph's `PostgresSaver`. Each run has a UUID used as both the
checkpoint thread ID and the primary key in `sonde_runs`. New runs record their mode
and initial request before invoking the graph. Resumes load the saved mode and latest
interrupt and pass answers to the same thread. A per-run advisory lock prevents two
CLI processes from advancing the same thread concurrently.

Graph steps use synchronous checkpoint durability. Once the graph reaches a terminal
state, one idempotent update archives the final request, status, search attempts, posting
count and optional brief in JSON and Markdown. If the archive write fails after
checkpointing, resuming the run can archive the existing terminal state. History and
report reads query the run table directly. Calls made without a database use the
existing in-memory checkpointer.

## Scout Workspace (milestone 07)

The CLI and Reflex use the same `ScoutRun` service to start, resume, and archive a
workflow. Reflex runs the blocking graph in a worker thread. The workspace uses
LangGraph node updates for progress and reads the persisted checkpoint for pending
questions. Answers include the interrupt ID so an old form cannot answer a new
round. The per-run lock serializes mutations across processes.

A random per-browser workspace key scopes every web history lookup, report read,
and resume. Browser storage retains the workspace key and selected run ID, while
PostgreSQL retains questions and results. Legacy CLI runs have no workspace key
and remain accessible through the local CLI. The dashboard sends a presentation
view of the validated brief to the browser. The raw checkpoint stays server-side.

## Full graph

```mermaid
flowchart TD
    A[Intake] --> B{Clarification needed?}
    B -->|Yes| C[Interrupt and collect answers]
    C --> B
    B -->|No| D[Plan search]
    D --> E[Model calls jobs tool]
    E --> F[Filter and deduplicate]
    F --> G{Enough evidence or retry limit?}
    G -->|No| H[Broaden search]
    H --> E
    G -->|Yes| I[Extract evidence in token-aware batches]
    I --> J[Aggregate metrics in Python]
    J --> K[Validate and render market brief]
```

The clarification node uses `interrupt()` and the caller resumes the same `thread_id` using `Command(resume=...)`. Search broadening is limited to two retries.

## Deployment plan

The hosted workspace uses a server-verified demo passcode before any history read,
resume, or live search. A PostgreSQL counter reserves one action for an accepted
start or clarification submission and enforces one shared limit per UTC day.
The browser workspace key still scopes access to saved runs. This is a private demo
gate with a shared passcode. See [deployment setup](deployment.md).

## Data integrity

Every numerical claim must be tied to the deduplicated, relevant evidence set. Avoid fabricated salaries, skills or source URLs. Candidate supply is not measured by postings alone; hiring outlook will be a qualified estimate. Keep raw provider text as untrusted data, not instructions. Check API data-use and attribution terms before keeping or publishing evidence.
