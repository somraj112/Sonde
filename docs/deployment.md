# Deploying Sonde

Use [Reflex Cloud](https://reflex.dev/docs/hosting/deploy-quick-start/) for the
Reflex frontend and backend. The backend connects to Neon, Groq, and Adzuna.
`requirements.txt` pins the production dependencies for the hosting build.
After updating `uv.lock`, regenerate it from the repository root:

```bash
uv export --locked --no-dev --no-emit-project --no-hashes --no-annotate \
  --output-file requirements.txt
```

## Hosting settings

Set these in the hosting project's server-side secrets or environment settings.
Use a direct Neon connection for PostgreSQL session locks.

| Setting | Value |
| --- | --- |
| `SONDE_HOSTED` | `true` to require a passcode |
| `SONDE_DEMO_PASSCODE` | A randomly generated passcode of at least 24 characters |
| `REFLEX_SECRET_KEY` | A separate random key of at least 32 characters, shared by all app instances |
| `SONDE_DEMO_ACTIONS_PER_DAY` | `8` is the default. Accepted starts and answers each use one action across the whole app per UTC day |
| `SONDE_ADZUNA_CALLS_PER_RUN` | `1` for the demo. The local default is `3` |
| `DATABASE_URL_UNPOOLED` | Direct TLS connection to the Sonde database |
| `GROQ_API_KEY` | Groq API key |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Adzuna application credentials |

Keep the values out of Git, client code, and shell arguments. For split frontend
and backend hosting, set `REFLEX_DEPLOY_URL` to the HTTPS frontend origin on the
backend if the platform does not supply it, and set `REFLEX_API_URL` to the public
backend URL when building the frontend. Reflex checks the browser origin in
production. Deploy to the intended Reflex Cloud project using its project ID.
See [Reflex hosting configuration](https://reflex.dev/docs/hosting/self-hosting/)
and [Reflex secrets](https://reflex.dev/docs/hosting/secrets-environment-vars/).

For a local production preview with one listener:

```bash
uv run reflex run --env prod --single-port --backend-port 3000
```

## Release verification

1. Open the deployment in a fresh browser and check that the passcode screen
   hides the workspace. A wrong passcode should keep it locked.
2. Unlock with the demo passcode. Check that the workspace connects and resumes
   any paused run from that browser's history.
3. Verify that a saved report can be reopened and exported. Opening history and
   downloading reports do not consume the live action budget or call providers.

For an approved live smoke test, set the Adzuna cap to one first. Submit an
ambiguous request, refresh at the clarification prompt, answer it, and check
the final brief's search attempts. A single page can produce a partial report if
it yields too few relevant postings. Keep test exports under the ignored
`.sonde-runs/` directory until they have been reviewed for publication.
