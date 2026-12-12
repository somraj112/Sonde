"""PostgreSQL storage for graph checkpoints and the CLI's durable run records."""

from collections.abc import Iterator
from contextlib import contextmanager
from uuid import UUID

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import Connection
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import DictRow, dict_row
from psycopg.types.json import Jsonb

from sonde.agent.state import HiringRequestData, ScoutState


class PooledConnectionError(ValueError):
    """A recognized Neon transaction pooler cannot provide session locks."""


class RunStore:
    def __init__(self, connection: Connection[DictRow]) -> None:
        self.connection = connection
        self.checkpointer = PostgresSaver(connection)

    def setup(self) -> None:
        # LangGraph migrations include statements that must run outside a transaction.
        # Serialize setup across processes using a session lock on this direct connection.
        self.connection.execute("SELECT pg_advisory_lock(41401, 6)")
        try:
            self.checkpointer.setup()
            self.connection.execute("""
                CREATE TABLE IF NOT EXISTS sonde_runs (
                    thread_id uuid PRIMARY KEY,
                    mode text NOT NULL CHECK (mode IN ('intake', 'live', 'search', 'report')),
                    started_at timestamptz NOT NULL DEFAULT now(),
                    completed_at timestamptz,
                    status text,
                    request jsonb NOT NULL,
                    search_attempts jsonb NOT NULL DEFAULT '[]',
                    postings_count integer NOT NULL DEFAULT 0,
                    report jsonb,
                    report_markdown text,
                    CHECK ((report IS NULL) = (report_markdown IS NULL))
                )
            """)
            self.connection.execute("""
                CREATE INDEX IF NOT EXISTS sonde_runs_started_idx
                ON sonde_runs (started_at DESC, thread_id DESC)
            """)
        finally:
            self.connection.execute("SELECT pg_advisory_unlock(41401, 6)")

    @contextmanager
    def lock_run(self, thread_id: UUID) -> Iterator[bool]:
        row = self.connection.execute(
            "SELECT pg_try_advisory_lock(hashtextextended(%s, 41401)) AS acquired",
            (str(thread_id),),
        ).fetchone()
        assert row is not None
        acquired = row["acquired"]
        try:
            yield acquired
        finally:
            if acquired:
                self.connection.execute(
                    "SELECT pg_advisory_unlock(hashtextextended(%s, 41401))",
                    (str(thread_id),),
                )

    def start(self, thread_id: UUID, mode: str, request: HiringRequestData) -> None:
        self.connection.execute(
            "INSERT INTO sonde_runs (thread_id, mode, request) VALUES (%s, %s, %s)",
            (thread_id, mode, Jsonb(request)),
        )

    def mode(self, thread_id: UUID) -> str | None:
        row = self.connection.execute(
            "SELECT mode FROM sonde_runs WHERE thread_id = %s", (thread_id,)
        ).fetchone()
        return row["mode"] if row else None

    def complete(self, thread_id: UUID, state: ScoutState) -> None:
        # The terminal checkpoint is already durable. This single update publishes
        # the history and report together and can be retried from that checkpoint.
        report = state.get("report")
        self.connection.execute(
            """
            UPDATE sonde_runs
            SET completed_at = now(), status = %s, request = %s, search_attempts = %s,
                postings_count = %s, report = %s, report_markdown = %s
            WHERE thread_id = %s AND completed_at IS NULL
            """,
            (
                state["status"],
                Jsonb(state["request"]),
                Jsonb(state.get("search_attempts", [])),
                len(state.get("postings", [])),
                Jsonb(report) if report is not None else None,
                state.get("report_markdown"),
                thread_id,
            ),
        )

    def history(self) -> list[DictRow]:
        return self.connection.execute("""
            SELECT thread_id, mode, started_at, completed_at, status, request,
                   search_attempts, postings_count, report IS NOT NULL AS has_report
            FROM sonde_runs
            ORDER BY started_at DESC, thread_id DESC
            LIMIT 50
        """).fetchall()

    def report(self, thread_id: UUID) -> DictRow | None:
        return self.connection.execute(
            """
            SELECT status, report, report_markdown FROM sonde_runs
            WHERE thread_id = %s AND report IS NOT NULL
            """,
            (thread_id,),
        ).fetchone()


@contextmanager
def open_store(database_url: str) -> Iterator[RunStore]:
    hosts = conninfo_to_dict(database_url).get("host", "").split(",")
    for host in hosts:
        host = host.lower().rstrip(".")
        if host.endswith(".neon.tech") and host.split(".", 1)[0].endswith("-pooler"):
            raise PooledConnectionError(
                "Neon's transaction pooler cannot provide Sonde's session-level advisory locks. "
                "Set DATABASE_URL_UNPOOLED to a direct connection, "
                "or set DATABASE_URL to a direct connection."
            )

    with Connection.connect(
        database_url,
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
        connect_timeout=10,
    ) as connection:
        store = RunStore(connection)
        store.setup()
        yield store
