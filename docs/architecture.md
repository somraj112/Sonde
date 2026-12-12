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

Pydantic validates inputs and assessment results; only plain JSON-safe values enter the checkpoint. `build_graph` accepts an injected `RequestClarifier` and checkpointer. The default `RuleBasedClarifier` is a deliberately limited offline assessor. The CLI can explicitly select `GroqClarifier` for live inference. `InMemorySaver` enables true pause/resume in one process. A unique thread ID is passed by the caller; cross-thread tests verify isolation. Durable cross-process resumption requires the future PostgreSQL milestone.

On interruption, the payload contains the normalized request, round and questions. On resumption, the node validates the answers, updates only requested fields, records the turn, and routes back to assessment. All writes happen after `interrupt()` because the interrupted node re-enters on resume. If the user remains vague, the graph exits without starting retrieval. Ready-for-search currently ends the graph; it will connect to the planning node next.

## Groq assessment (milestone 03)

`sonde.services.groq.GroqClarifier` implements the existing `RequestClarifier` contract using `ChatGroq.with_structured_output(RequestAssessment, method="json_schema", strict=True)`. The default GPT-OSS models support [Groq structured outputs](https://console.groq.com/docs/structured-outputs). A fixed system prompt describes the scope and constraints; the user's field values are serialized to JSON as a separate data message. Pydantic validates the response, including the maximum of three questions and unique, allowed fields. The graph independently requires clarification for missing, vague, or known underspecified role/location values (for example `Engineer` and `Texas`), even if the model asks no questions. A valid targeted model question takes priority over generic wording. Explicitly scoped geographic regions are accepted by this limited guard.

Each assessment attempts the primary model once, with a 20-second client timeout and no SDK retries. A distinct configured fallback receives at most one attempt if a provider or validation error occurs. Authentication and permission failures skip the fallback. The graph records a safe `assessment_failed` status if inference cannot complete, never silently switches to offline rules, and preserves any previously clarified answers. The three-round clarification limit remains enforced; at most four assessments can occur in a run (initial plus three resumed rounds).

The key stays server-side and raw provider exceptions are not written into state or normal warning logs. Automated tests exercise the real Groq SDK request/response path with a mock HTTP transport, not live credentials. Live model availability and semantic performance still require an authenticated smoke test.

## Proposed full graph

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

The clarification node uses `interrupt()` and the caller resumes the same `thread_id` using `Command(resume=...)`. Search broadening will be limited to two retries. A PostgreSQL checkpointer is planned for deployment, with an in-memory alternative for isolated tests.

## Deployment plan

Use a single web service for Reflex frontend and Python backend, managed PostgreSQL on Neon, and server-side Groq/Adzuna credentials. Evaluate Reflex Cloud availability first; a Dockerized deployment is the fallback. No production URL exists yet.

## Data integrity

Every numerical claim must be tied to the deduplicated, relevant evidence set. Avoid fabricated salaries, skills or source URLs. Candidate supply is not measured by postings alone; hiring outlook will be a qualified estimate. Keep raw provider text as untrusted data, not instructions. Check API data-use and attribution terms before keeping or publishing evidence.
