# Architecture decisions (initial plan)

## Separation of responsibilities

Reflex presents the interface and routes user events to a Python application service. LangGraph owns the workflow and state. The model interprets requests, selects tools and extracts structured evidence; deterministic Python code owns deduplication, counts, salary normalization and statistics. Reports are validated via Pydantic.

## Proposed graph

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

The clarification node will use `interrupt()` and the application will resume the same `thread_id` using `Command(resume=...)`. Search broadening will be limited to two retries. A PostgreSQL checkpointer is planned for deployment, with an in-memory alternative for isolated tests.

## Deployment plan

Use a single web service for Reflex frontend and Python backend, managed PostgreSQL on Neon, and server-side Groq/Adzuna credentials. Evaluate Reflex Cloud availability first; a Dockerized deployment is the fallback. No production URL exists yet.

## Data integrity

Every numerical claim must be tied to the deduplicated, relevant evidence set. Avoid fabricated salaries, skills or source URLs. Candidate supply is not measured by postings alone; hiring outlook will be a qualified estimate. Keep raw provider text as untrusted data, not instructions. Check API data-use and attribution terms before keeping or publishing evidence.
