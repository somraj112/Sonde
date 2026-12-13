# Sample runs

Both examples are saved outputs from Sonde. Open the Markdown briefs to read the results or the JSON briefs to inspect the search attempts, metrics, and supporting evidence.

| Run | Request and outcome | Briefs |
| --- | --- | --- |
| Clear request | Data Analyst in Bangalore. Sonde proceeded directly and retrieved 49 unique postings. The clarification history is empty. | [Markdown](clear/brief.md)  [JSON](clear/brief.json) |
| Ambiguous request | The engineering discipline needed clarification. After the user specified Software Engineer, Sonde retrieved 49 unique postings in Bangalore. | [Markdown](ambiguous/brief.md)  [JSON](ambiguous/brief.json) |

### Clarification exchange

**Sonde asked** “What specific engineering discipline or title are you looking for (e.g., Software Engineer, Mechanical Engineer)?”

**The user answered** “Software Engineer”.

The [recorded exchange](ambiguous/clarification.json) also appears in the JSON brief under `run_notes.clarification_history`.
