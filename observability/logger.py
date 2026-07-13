"""
observability/logger.py — Prompt Logging & Observability
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

WHY THIS FILE EXISTS:
  In production AI apps, you WILL have bugs that only reproduce with specific
  prompts. Without logging, you're debugging blindfolded. With prompt logging,
  every call is traceable, reproducible, and auditable.
  This is also where you catch model regressions, cost spikes, and latency issues.

ENGINEER MINDSET:
  "You can't fix what you can't see. Observe everything."
  Production engineering is 20% writing code and 80% understanding what
  the running code is doing. Logging is your window into production.

WHAT THIS TEACHES:
  - Structured logging (JSON logs, not print statements)
  - The observer pattern (decouple logging from business logic)
  - SQLite for lightweight local persistence
  - Log rotation and retention policies
  - How to build a searchable prompt history
  - Decorator pattern for transparent logging
"""

import json
import time
import uuid
import logging
import sqlite3
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Any, Callable
from dataclasses import dataclass, field, asdict
from functools import wraps

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# LOG ENTRY — The data structure for a single LLM interaction
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PromptLogEntry:
    """
    A complete record of one LLM interaction.

    WHY LOG ALL OF THIS:
      - prompt_hash: detect duplicate prompts (cache opportunities)
      - session_id: group related calls together
      - tags: filter logs by feature/user/experiment
      - error: understand failure patterns
      - latency_ms: track performance regressions
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    session_id: str = ""
    model: str = ""
    system_prompt: str = ""
    user_prompt: str = ""
    response: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    stop_reason: str = ""
    error: str = ""
    tags: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def prompt_hash(self) -> str:
        """Fingerprint of the prompt — useful for detecting cache hits."""
        content = f"{self.model}|{self.system_prompt}|{self.user_prompt}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    @property
    def is_error(self) -> bool:
        return bool(self.error)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["prompt_hash"] = self.prompt_hash
        d["is_error"] = self.is_error
        d["tags"] = json.dumps(self.tags)
        d["metadata"] = json.dumps(self.metadata)
        return d


# ─────────────────────────────────────────────────────────────────────────────
# SQLITE STORAGE — Persistent, queryable, zero-dependency local storage
#
# ENGINEER TIP: SQLite is massively underused by Python developers.
# For single-server apps, it's often better than Postgres:
# - Zero setup, zero maintenance
# - ACID compliant
# - Supports full SQL
# - File-based — easily backed up, committed to git (small logs)
# ─────────────────────────────────────────────────────────────────────────────

class PromptLogStorage:
    """
    Persistent SQLite-based storage for prompt logs.
    Thread-safe using connection-per-operation pattern.
    """

    def __init__(self, db_path: str = "prompt_logs.db"):
        self.db_path = Path(db_path)
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        """
        Why not store a single connection?
        SQLite connections are NOT thread-safe by default.
        Creating a new connection per operation is safer for multi-threaded apps.
        """
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row  # access columns by name
        return conn

    def _init_db(self):
        """Create tables if they don't exist."""
        with self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS prompt_logs (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    session_id TEXT,
                    model TEXT,
                    prompt_hash TEXT,
                    system_prompt TEXT,
                    user_prompt TEXT,
                    response TEXT,
                    input_tokens INTEGER DEFAULT 0,
                    output_tokens INTEGER DEFAULT 0,
                    cost_usd REAL DEFAULT 0.0,
                    latency_ms REAL DEFAULT 0.0,
                    stop_reason TEXT,
                    error TEXT,
                    tags TEXT DEFAULT '[]',
                    metadata TEXT DEFAULT '{}'
                )
            """)
            # Index for common queries
            conn.execute("CREATE INDEX IF NOT EXISTS idx_session ON prompt_logs(session_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON prompt_logs(timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_model ON prompt_logs(model)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_hash ON prompt_logs(prompt_hash)")

    def save(self, entry: PromptLogEntry):
        """Save a log entry to the database."""
        d = entry.to_dict()
        with self._get_conn() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO prompt_logs
                (id, timestamp, session_id, model, prompt_hash, system_prompt,
                 user_prompt, response, input_tokens, output_tokens, cost_usd,
                 latency_ms, stop_reason, error, tags, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                d["id"], d["timestamp"], d["session_id"], d["model"],
                d["prompt_hash"], d["system_prompt"], d["user_prompt"],
                d["response"], d["input_tokens"], d["output_tokens"],
                d["cost_usd"], d["latency_ms"], d["stop_reason"],
                d["error"], d["tags"], d["metadata"]
            ))

    def query(
        self,
        session_id: Optional[str] = None,
        model: Optional[str] = None,
        tag: Optional[str] = None,
        errors_only: bool = False,
        since_hours: Optional[int] = None,
        limit: int = 100,
    ) -> list[dict]:
        """Flexible query interface for log analysis."""
        conditions = []
        params = []

        if session_id:
            conditions.append("session_id = ?")
            params.append(session_id)
        if model:
            conditions.append("model = ?")
            params.append(model)
        if tag:
            conditions.append("tags LIKE ?")
            params.append(f'%"{tag}"%')
        if errors_only:
            conditions.append("error != ''")
        if since_hours:
            since = (datetime.utcnow() - timedelta(hours=since_hours)).isoformat()
            conditions.append("timestamp >= ?")
            params.append(since)

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = f"SELECT * FROM prompt_logs {where} ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        with self._get_conn() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(row) for row in rows]

    def cost_report(self, since_hours: int = 24) -> dict:
        """Aggregate cost report for a time window."""
        since = (datetime.utcnow() - timedelta(hours=since_hours)).isoformat()
        with self._get_conn() as conn:
            row = conn.execute("""
                SELECT
                    COUNT(*) as calls,
                    SUM(input_tokens) as total_input,
                    SUM(output_tokens) as total_output,
                    SUM(cost_usd) as total_cost,
                    AVG(latency_ms) as avg_latency,
                    SUM(CASE WHEN error != '' THEN 1 ELSE 0 END) as errors,
                    model
                FROM prompt_logs
                WHERE timestamp >= ?
                GROUP BY model
            """, (since,)).fetchall()
            return {
                "window_hours": since_hours,
                "by_model": [dict(r) for r in row],
                "total_cost": sum(r["total_cost"] or 0 for r in row),
            }

    def delete_old_logs(self, older_than_days: int = 30):
        """
        Retention policy — delete logs older than N days.
        ENGINEER TIP: Always have a retention policy. Logs grow forever otherwise.
        """
        cutoff = (datetime.utcnow() - timedelta(days=older_than_days)).isoformat()
        with self._get_conn() as conn:
            cursor = conn.execute("DELETE FROM prompt_logs WHERE timestamp < ?", (cutoff,))
            deleted = cursor.rowcount
        logger.info(f"[PromptLog] Deleted {deleted} logs older than {older_than_days} days")
        return deleted

    def get_duplicate_prompts(self, limit: int = 20) -> list[dict]:
        """Find prompts sent multiple times — cache opportunities."""
        with self._get_conn() as conn:
            rows = conn.execute("""
                SELECT prompt_hash, COUNT(*) as count,
                       SUM(cost_usd) as wasted_cost,
                       MAX(user_prompt) as example_prompt
                FROM prompt_logs
                GROUP BY prompt_hash
                HAVING count > 1
                ORDER BY count DESC
                LIMIT ?
            """, (limit,)).fetchall()
            return [dict(r) for r in rows]


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT LOGGER — High-level interface with observer pattern
#
# ENGINEER TIP: The decorator pattern (@log_prompt) is the cleanest way
# to add cross-cutting concerns (logging, auth, caching) without
# cluttering your business logic functions.
# ─────────────────────────────────────────────────────────────────────────────

class PromptLogger:
    """
    High-level prompt logging with observer pattern.

    The observer pattern: multiple handlers can react to the same event.
    Here: SQLite storage + console logging + custom handlers all receive
    the same log entry independently.

    USAGE:
      logger = PromptLogger(storage=PromptLogStorage())
      # Manually log
      logger.log(entry)
      # Or use as decorator on your LLM client methods
    """

    def __init__(
        self,
        storage: Optional[PromptLogStorage] = None,
        console_output: bool = True,
        session_id: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ):
        self.storage = storage
        self.console_output = console_output
        self.session_id = session_id or str(uuid.uuid4())[:8]
        self.default_tags = tags or []
        self._handlers: list[Callable[[PromptLogEntry], None]] = []

        if console_output:
            self._handlers.append(self._console_handler)
        if storage:
            self._handlers.append(lambda e: storage.save(e))

    def add_handler(self, handler: Callable[[PromptLogEntry], None]):
        """Add a custom handler. Observers added here get every log entry."""
        self._handlers.append(handler)

    def log(self, entry: PromptLogEntry):
        """Dispatch log entry to all registered handlers."""
        entry.session_id = entry.session_id or self.session_id
        entry.tags = list(set(entry.tags + self.default_tags))
        for handler in self._handlers:
            try:
                handler(entry)
            except Exception as e:
                logger.error(f"[PromptLogger] Handler failed: {e}")

    def _console_handler(self, entry: PromptLogEntry):
        """Pretty console output for development."""
        icon = "✓" if not entry.is_error else "✗"
        print(
            f"[{entry.timestamp[:19]}] {icon} {entry.model} "
            f"| {entry.input_tokens}in {entry.output_tokens}out "
            f"| ${entry.cost_usd:.6f} | {entry.latency_ms:.0f}ms"
            + (f" | ERROR: {entry.error[:50]}" if entry.is_error else "")
        )

    def wrap_client(self, llm_client) -> "LoggingLLMClient":
        """
        Wrap an LLMClient so all calls are automatically logged.

        WHY WRAPPING NOT INHERITANCE:
          We don't know the exact class of llm_client. Wrapping (composition)
          is more flexible than inheritance — it works with any client object
          that has a .complete() method. This is the Liskov principle in action.
        """
        return LoggingLLMClient(llm_client, self)


class LoggingLLMClient:
    """
    Transparent wrapper that logs every LLM call.

    WHY TRANSPARENT: The API is identical to LLMClient. Callers don't need
    to know they're using a logging wrapper. This is the Decorator pattern.
    """

    def __init__(self, client, prompt_logger: PromptLogger):
        self._client = client
        self._logger = prompt_logger

    def complete(self, prompt: str, system: Optional[str] = None,
                 tags: Optional[list[str]] = None, **kwargs) -> str:
        entry = PromptLogEntry(
            session_id=self._logger.session_id,
            model=self._client.config.model,
            system_prompt=system or "",
            user_prompt=prompt,
            tags=tags or [],
        )

        start = time.perf_counter()
        try:
            response = self._client.complete(prompt, system=system, **kwargs)
            entry.response = response
            entry.latency_ms = (time.perf_counter() - start) * 1000

            # Get token counts from the cost tracker
            if self._client.cost_tracker.records:
                last = self._client.cost_tracker.records[-1]
                entry.input_tokens = last.input_tokens
                entry.output_tokens = last.output_tokens
                entry.cost_usd = last.cost_usd

            self._logger.log(entry)
            return response

        except Exception as e:
            entry.error = str(e)
            entry.latency_ms = (time.perf_counter() - start) * 1000
            self._logger.log(entry)
            raise

    # Delegate everything else to the wrapped client
    def __getattr__(self, name):
        return getattr(self._client, name)
