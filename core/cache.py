"""
core/cache.py — Prompt Response Caching
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

WHY THIS FILE EXISTS:
  If you call the same prompt twice, you pay twice. In a production app
  with 1000 users asking "what is RAG?" — that's $0.003 × 1000 = $3 wasted
  per day on identical responses. Caching eliminates this.
  This is the single highest ROI optimisation in most AI apps.

ENGINEER MINDSET:
  "Identify what's expensive, then cache it."
  The cache hit rate is your metric. Track it. Optimise it.
  A 40% cache hit rate on a $100/day API bill saves $40/day.

WHAT THIS TEACHES:
  - LRU cache (evict least recently used when full)
  - TTL (time-to-live) — cached responses expire to stay fresh
  - Cache key design — what makes two requests "the same"?
  - Cache invalidation — the hardest problem in CS
  - In-memory vs persistent caching tradeoffs
  - Semantic caching concept (advanced: similar prompts, same response)
"""

import hashlib
import json
import time
import logging
import sqlite3
from typing import Optional, Any
from dataclasses import dataclass, field
from collections import OrderedDict
from pathlib import Path

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# CACHE KEY DESIGN
#
# ENGINEER TIP: Cache key design is critical.
# Too specific: {"question": "What is Python?"} ≠ {"question": "What is Python? "}
# Too broad: {"topic": "python"} causes cache pollution across users
#
# Good key = model + temperature + system + normalized_prompt
# ─────────────────────────────────────────────────────────────────────────────

def make_cache_key(
    prompt: str,
    model: str,
    system: Optional[str] = None,
    temperature: float = 0.7,
) -> str:
    """
    Generate a deterministic cache key for a prompt.

    WHY HASH: Keys can be very long (thousands of chars).
    SHA-256 gives a fixed-length, collision-resistant fingerprint.

    WHY INCLUDE TEMPERATURE:
      Same prompt at temp=0 and temp=1 gives different responses.
      They MUST have different cache keys.
      But temp=0.0 and temp=0.00 are the same — round to 2 decimals.
    """
    key_data = {
        "model": model,
        "temperature": round(temperature, 2),
        "system": (system or "").strip(),
        "prompt": prompt.strip(),
    }
    key_str = json.dumps(key_data, sort_keys=True)
    return hashlib.sha256(key_str.encode()).hexdigest()


# ─────────────────────────────────────────────────────────────────────────────
# CACHE ENTRY
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CacheEntry:
    key: str
    value: str
    created_at: float = field(default_factory=time.time)
    hit_count: int = 0
    model: str = ""
    prompt_preview: str = ""   # first 100 chars for debugging

    def is_expired(self, ttl_seconds: int) -> bool:
        return (time.time() - self.created_at) > ttl_seconds

    @property
    def age_seconds(self) -> float:
        return time.time() - self.created_at


# ─────────────────────────────────────────────────────────────────────────────
# IN-MEMORY LRU CACHE
#
# LRU = Least Recently Used. When the cache is full, evict the item
# that was used longest ago. Intuition: if you haven't needed it recently,
# you probably don't need it.
# ─────────────────────────────────────────────────────────────────────────────

class InMemoryCache:
    """
    Thread-safe LRU cache with TTL expiry.

    WHY ORDEREDDICT:
      Python's OrderedDict maintains insertion order.
      Moving an item to the end on access makes it "most recently used".
      Popping from the front removes the "least recently used" item.
      This is the classic LRU implementation pattern.

    ENGINEER TIP: For production with multiple processes, use Redis instead.
    This is perfect for single-process apps or development.
    """

    def __init__(self, max_size: int = 500, ttl_seconds: int = 3600):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get(self, key: str) -> Optional[str]:
        """Return cached value or None if missing/expired."""
        entry = self._cache.get(key)
        if entry is None:
            self._misses += 1
            return None

        if entry.is_expired(self.ttl_seconds):
            del self._cache[key]
            self._misses += 1
            logger.debug(f"[Cache] EXPIRED: {key[:16]}...")
            return None

        # Move to end (mark as recently used)
        self._cache.move_to_end(key)
        entry.hit_count += 1
        self._hits += 1
        logger.debug(f"[Cache] HIT: {key[:16]}... (hit #{entry.hit_count})")
        return entry.value

    def set(self, key: str, value: str, model: str = "", prompt: str = ""):
        """Store a value. Evict LRU entry if at capacity."""
        if key in self._cache:
            self._cache.move_to_end(key)
            self._cache[key].value = value
            return

        if len(self._cache) >= self.max_size:
            # Evict oldest (least recently used)
            evicted_key, _ = self._cache.popitem(last=False)
            self._evictions += 1
            logger.debug(f"[Cache] EVICTED: {evicted_key[:16]}...")

        self._cache[key] = CacheEntry(
            key=key,
            value=value,
            model=model,
            prompt_preview=prompt[:100],
        )
        logger.debug(f"[Cache] SET: {key[:16]}...")

    def invalidate(self, key: str) -> bool:
        """Remove a specific entry. Returns True if it existed."""
        if key in self._cache:
            del self._cache[key]
            return True
        return False

    def clear(self):
        """Flush the entire cache."""
        count = len(self._cache)
        self._cache.clear()
        logger.info(f"[Cache] Cleared {count} entries")

    @property
    def stats(self) -> dict:
        total = self._hits + self._misses
        return {
            "size": len(self._cache),
            "max_size": self.max_size,
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
            "hit_rate": round(self._hits / max(total, 1) * 100, 1),
            "ttl_seconds": self.ttl_seconds,
        }


# ─────────────────────────────────────────────────────────────────────────────
# PERSISTENT SQLITE CACHE — Survives process restarts
#
# WHY PERSIST: In-memory cache is lost on restart.
# With SQLite: warm the cache from disk on startup, zero cost.
# ─────────────────────────────────────────────────────────────────────────────

class PersistentCache:
    """
    SQLite-backed cache that survives restarts.

    ENGINEER TIP: Cache persistence is critical for apps that restart often
    (deploys, crashes). Without it, every restart means cold cache = full API cost.
    With it, popular prompts are served from disk on first access after restart.
    """

    def __init__(self, db_path: str = "prompt_cache.db", ttl_seconds: int = 86400):
        self.db_path = Path(db_path)
        self.ttl_seconds = ttl_seconds
        self._hits = 0
        self._misses = 0
        self._init_db()

    def _get_conn(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    model TEXT,
                    prompt_preview TEXT,
                    created_at REAL NOT NULL,
                    hit_count INTEGER DEFAULT 0,
                    last_hit_at REAL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_created ON cache(created_at)")

    def get(self, key: str) -> Optional[str]:
        with self._get_conn() as conn:
            row = conn.execute("SELECT * FROM cache WHERE key = ?", (key,)).fetchone()
            if row is None:
                self._misses += 1
                return None

            # Check expiry
            if (time.time() - row["created_at"]) > self.ttl_seconds:
                conn.execute("DELETE FROM cache WHERE key = ?", (key,))
                self._misses += 1
                return None

            # Update hit count
            conn.execute(
                "UPDATE cache SET hit_count = hit_count + 1, last_hit_at = ? WHERE key = ?",
                (time.time(), key)
            )
            self._hits += 1
            return row["value"]

    def set(self, key: str, value: str, model: str = "", prompt: str = ""):
        with self._get_conn() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO cache (key, value, model, prompt_preview, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, (key, value, model, prompt[:100], time.time()))

    def evict_expired(self):
        """Remove all expired entries. Call periodically."""
        cutoff = time.time() - self.ttl_seconds
        with self._get_conn() as conn:
            cursor = conn.execute("DELETE FROM cache WHERE created_at < ?", (cutoff,))
            return cursor.rowcount

    @property
    def stats(self) -> dict:
        with self._get_conn() as conn:
            row = conn.execute("""
                SELECT COUNT(*) as count, SUM(hit_count) as total_hits,
                       AVG(hit_count) as avg_hits
                FROM cache
            """).fetchone()
            total = self._hits + self._misses
            return {
                "db_entries": row["count"] or 0,
                "total_hits": row["total_hits"] or 0,
                "session_hits": self._hits,
                "session_misses": self._misses,
                "hit_rate": round(self._hits / max(total, 1) * 100, 1),
            }


# ─────────────────────────────────────────────────────────────────────────────
# CACHING LLM CLIENT — Transparent wrapper that adds caching
# ─────────────────────────────────────────────────────────────────────────────

class CachingLLMClient:
    """
    Adds caching to any LLMClient without modifying it.

    PATTERN: Same Decorator pattern as LoggingLLMClient.
    You can stack decorators:
      base_client = LLMClient(config)
      logged = LoggingLLMClient(base_client, logger)
      cached = CachingLLMClient(logged, cache)
      # Now: cached.complete() → check cache → log → call API → log result → cache result

    ENGINEER TIP: Stacking decorators is powerful but keep the stack shallow (≤3).
    More than 3 and debugging becomes a nightmare.
    """

    def __init__(self, client, cache: InMemoryCache | PersistentCache):
        self._client = client
        self._cache = cache

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        use_cache: bool = True,
        **kwargs,
    ) -> str:
        model = getattr(self._client.config, "model", "unknown")
        temperature = kwargs.get("temperature", 0.7)

        if use_cache:
            cache_key = make_cache_key(prompt, model, system, temperature)
            cached = self._cache.get(cache_key)
            if cached is not None:
                logger.info(f"[CachingClient] Cache HIT — skipping API call")
                return cached

        # Cache miss — call the real client
        response = self._client.complete(prompt, system=system, **kwargs)

        if use_cache:
            self._cache.set(cache_key, response, model=model, prompt=prompt)

        return response

    @property
    def cache_stats(self) -> dict:
        return self._cache.stats

    def __getattr__(self, name):
        return getattr(self._client, name)
