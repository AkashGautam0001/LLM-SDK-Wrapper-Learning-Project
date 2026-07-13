"""
core/client.py — The Brain of Your SDK
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

WHY THIS FILE EXISTS:
  Every AI project you ever build will call an LLM. If you call the Anthropic SDK
  directly everywhere, you repeat retry logic, token tracking, and error handling
  in every project. This wrapper does it ONCE and every future project inherits it.

ENGINEER MINDSET:
  "Never write the same code twice. If you'll need it in 3 projects, abstract it now."
  Think in layers: raw SDK → this wrapper → your app. Each layer has ONE job.

WHAT THIS TEACHES:
  - Exponential backoff retry (production standard)
  - Pydantic for validated, typed configs (not raw dicts)
  - Context managers for resource safety
  - Token cost tracking (real money saved)
  - Structured logging (not print statements)
  - Rate limit handling with jitter
"""

import time
import random
import logging
import asyncio
from typing import Optional, Generator, AsyncGenerator, Any
from contextlib import contextmanager, asynccontextmanager
from dataclasses import dataclass, field

import anthropic
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION — Pydantic enforces types and validates at import time
# ENGINEER TIP: Always validate config at startup, not mid-request
# ─────────────────────────────────────────────────────────────────────────────

class LLMConfig(BaseModel):
    """
    WHY PYDANTIC: Raw dicts have no type safety. If someone passes
    temperature="high" instead of 0.7, you catch it immediately at
    config time — not in production at 2am when a customer is watching.
    """
    model: str = Field(default="claude-sonnet-4-6", description="Model identifier")
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=1.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    top_k: Optional[int] = Field(default=None, ge=1)
    timeout: float = Field(default=60.0, description="Request timeout in seconds")

    # Retry configuration
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_base_delay: float = Field(default=1.0, description="Base delay for exponential backoff")
    retry_max_delay: float = Field(default=60.0, description="Max delay between retries")
    retry_jitter: bool = Field(default=True, description="Add randomness to prevent thundering herd")

    # Cost tracking
    track_costs: bool = Field(default=True)

    @field_validator("model")
    @classmethod
    def validate_model(cls, v):
        known_models = {
            "claude-haiku-4-5-20251001",
            "claude-sonnet-4-6",
            "claude-opus-4-6",
        }
        if v not in known_models:
            logger.warning(f"Unknown model '{v}' — proceeding anyway (may be a new model)")
        return v


# ─────────────────────────────────────────────────────────────────────────────
# TOKEN COST TRACKING
# ENGINEER TIP: Always track costs. "It's just an API call" adds up to $1000/month.
# ─────────────────────────────────────────────────────────────────────────────

# Pricing per million tokens (update as Anthropic changes pricing)
TOKEN_COSTS_PER_MILLION = {
    "claude-haiku-4-5-20251001":  {"input": 0.80,  "output": 4.00},
    "claude-sonnet-4-6":          {"input": 3.00,  "output": 15.00},
    "claude-opus-4-6":            {"input": 15.00, "output": 75.00},
}


@dataclass
class UsageRecord:
    """Records token usage and cost for a single API call."""
    model: str
    input_tokens: int
    output_tokens: int
    request_id: str = ""
    duration_ms: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cost_usd(self) -> float:
        rates = TOKEN_COSTS_PER_MILLION.get(self.model, {"input": 0, "output": 0})
        input_cost = (self.input_tokens / 1_000_000) * rates["input"]
        output_cost = (self.output_tokens / 1_000_000) * rates["output"]
        return round(input_cost + output_cost, 8)

    def __repr__(self):
        return (f"UsageRecord(model={self.model}, "
                f"in={self.input_tokens}, out={self.output_tokens}, "
                f"cost=${self.cost_usd:.6f}, dur={self.duration_ms:.0f}ms)")


@dataclass
class CostTracker:
    """
    Accumulates usage across all calls in a session.

    WHY: In production, you need to know your total spend per session,
    per user, per feature. This is the foundation for billing and budget alerts.
    """
    records: list[UsageRecord] = field(default_factory=list)

    def add(self, record: UsageRecord):
        self.records.append(record)
        logger.debug(f"[Cost] {record}")

    @property
    def total_input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.records)

    @property
    def total_output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.records)

    @property
    def total_cost_usd(self) -> float:
        return round(sum(r.cost_usd for r in self.records), 8)

    @property
    def call_count(self) -> int:
        return len(self.records)

    def summary(self) -> dict:
        return {
            "calls": self.call_count,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "total_cost_usd": self.total_cost_usd,
            "avg_cost_per_call": round(self.total_cost_usd / max(self.call_count, 1), 8),
        }

    def reset(self):
        self.records.clear()


# ─────────────────────────────────────────────────────────────────────────────
# RETRY LOGIC — Exponential backoff with jitter
# ENGINEER TIP: All external API calls will fail sometimes. Plan for it.
# Never use a fixed sleep between retries (thundering herd problem).
# ─────────────────────────────────────────────────────────────────────────────

class RetryableError(Exception):
    """Errors worth retrying (transient)."""
    pass

class FatalError(Exception):
    """Errors NOT worth retrying (auth failures, invalid requests)."""
    pass


def classify_error(exc: Exception) -> str:
    """
    Classify an API error as retryable or fatal.

    WHY: Not all errors should be retried. Retrying a 401 wastes time.
    Retrying a 529 (overloaded) makes sense. Know the difference.
    """
    if isinstance(exc, anthropic.RateLimitError):
        return "retryable"
    if isinstance(exc, anthropic.APIStatusError):
        if exc.status_code in (429, 500, 502, 503, 504, 529):
            return "retryable"
        return "fatal"
    if isinstance(exc, (anthropic.APIConnectionError, anthropic.APITimeoutError)):
        return "retryable"
    return "fatal"


def calculate_backoff(attempt: int, base: float, max_delay: float, jitter: bool) -> float:
    """
    Exponential backoff: delay = base * 2^attempt

    With jitter: multiply by a random factor in [0.5, 1.5]
    This prevents all retrying clients from hitting the server simultaneously.

    WHY JITTER MATTERS: Imagine 1000 clients all get a 503. Without jitter,
    they all retry after exactly 2 seconds — creating another spike.
    With jitter, they spread out. This is called the "thundering herd" problem.
    """
    delay = min(base * (2 ** attempt), max_delay)
    if jitter:
        delay *= random.uniform(0.5, 1.5)
    return delay


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CLIENT CLASS
# ─────────────────────────────────────────────────────────────────────────────

class LLMClient:
    """
    Production-grade wrapper around the Anthropic SDK.

    WHY A CLASS NOT A FUNCTION:
      A class can hold state: the cost tracker, the underlying client,
      the config. Functions can't share state cleanly across calls.
      A class is the right abstraction for "a thing that does related work".

    USAGE:
      client = LLMClient(config=LLMConfig(model="claude-sonnet-4-6"))
      response = client.complete("What is 2+2?")
      print(client.cost_tracker.summary())
    """

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        api_key: Optional[str] = None,
    ):
        self.config = config or LLMConfig()
        self._client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self._async_client = anthropic.AsyncAnthropic(api_key=api_key) if api_key else anthropic.AsyncAnthropic()
        self.cost_tracker = CostTracker()
        self._total_retries = 0
        logger.info(f"[LLMClient] Initialized with model={self.config.model}")

    # ── SYNCHRONOUS COMPLETE ─────────────────────────────────────────────────

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        messages: Optional[list[dict]] = None,
        **override_kwargs,
    ) -> str:
        """
        Send a prompt and return the response text.

        ENGINEER TIP: The **override_kwargs pattern lets callers override
        any config value for a single call without creating a new client.
        Use it for one-off temperature changes, not as the default.
        """
        response = self._complete_with_retry(prompt, system, messages, **override_kwargs)
        return response.content[0].text

    def complete_raw(
        self,
        prompt: str,
        system: Optional[str] = None,
        messages: Optional[list[dict]] = None,
        **override_kwargs,
    ) -> anthropic.types.Message:
        """Return the full Message object (not just text) for advanced use cases."""
        return self._complete_with_retry(prompt, system, messages, **override_kwargs)

    def _complete_with_retry(
        self,
        prompt: str,
        system: Optional[str],
        messages: Optional[list[dict]],
        **overrides,
    ) -> anthropic.types.Message:
        """
        Core retry loop with exponential backoff.

        WHY SEPARATE FROM complete():
          Separation of concerns. complete() is the public API.
          This is the implementation detail. If you later add async retry,
          you only change this internal method.
        """
        cfg = self.config
        msgs = messages or [{"role": "user", "content": prompt}]

        api_kwargs = {
            "model": overrides.get("model", cfg.model),
            "max_tokens": overrides.get("max_tokens", cfg.max_tokens),
            "temperature": overrides.get("temperature", cfg.temperature),
            "messages": msgs,
        }
        if system:
            api_kwargs["system"] = system
        if cfg.top_p is not None:
            api_kwargs["top_p"] = overrides.get("top_p", cfg.top_p)
        if cfg.top_k is not None:
            api_kwargs["top_k"] = overrides.get("top_k", cfg.top_k)

        last_exc = None
        for attempt in range(cfg.max_retries + 1):
            try:
                start = time.perf_counter()
                response = self._client.messages.create(**api_kwargs)
                duration_ms = (time.perf_counter() - start) * 1000

                if cfg.track_costs:
                    self.cost_tracker.add(UsageRecord(
                        model=api_kwargs["model"],
                        input_tokens=response.usage.input_tokens,
                        output_tokens=response.usage.output_tokens,
                        duration_ms=duration_ms,
                    ))

                logger.info(f"[LLMClient] OK — {response.usage.input_tokens}in "
                           f"{response.usage.output_tokens}out {duration_ms:.0f}ms")
                return response

            except Exception as exc:
                last_exc = exc
                error_class = classify_error(exc)

                if error_class == "fatal":
                    logger.error(f"[LLMClient] Fatal error (not retrying): {exc}")
                    raise FatalError(str(exc)) from exc

                if attempt < cfg.max_retries:
                    delay = calculate_backoff(attempt, cfg.retry_base_delay,
                                             cfg.retry_max_delay, cfg.retry_jitter)
                    self._total_retries += 1
                    logger.warning(f"[LLMClient] Retry {attempt + 1}/{cfg.max_retries} "
                                  f"after {delay:.1f}s — {exc}")
                    time.sleep(delay)
                else:
                    logger.error(f"[LLMClient] All {cfg.max_retries} retries exhausted")

        raise RetryableError(f"Failed after {cfg.max_retries} retries") from last_exc

    # ── ASYNC COMPLETE ───────────────────────────────────────────────────────

    async def acomplete(
        self,
        prompt: str,
        system: Optional[str] = None,
        messages: Optional[list[dict]] = None,
        **override_kwargs,
    ) -> str:
        """
        Async version of complete(). Use when running many calls concurrently.

        ENGINEER TIP: async/await doesn't make a single call faster.
        It makes running 50 calls concurrently much faster than 50 sequential calls.
        Use asyncio.gather() to parallelise independent LLM calls.
        """
        response = await self._acomplete_with_retry(prompt, system, messages, **override_kwargs)
        return response.content[0].text

    async def _acomplete_with_retry(self, prompt, system, messages, **overrides):
        cfg = self.config
        msgs = messages or [{"role": "user", "content": prompt}]

        api_kwargs = {
            "model": overrides.get("model", cfg.model),
            "max_tokens": overrides.get("max_tokens", cfg.max_tokens),
            "temperature": overrides.get("temperature", cfg.temperature),
            "messages": msgs,
        }
        if system:
            api_kwargs["system"] = system

        last_exc = None
        for attempt in range(cfg.max_retries + 1):
            try:
                start = time.perf_counter()
                response = await self._async_client.messages.create(**api_kwargs)
                duration_ms = (time.perf_counter() - start) * 1000

                if cfg.track_costs:
                    self.cost_tracker.add(UsageRecord(
                        model=api_kwargs["model"],
                        input_tokens=response.usage.input_tokens,
                        output_tokens=response.usage.output_tokens,
                        duration_ms=duration_ms,
                    ))
                return response

            except Exception as exc:
                last_exc = exc
                if classify_error(exc) == "fatal":
                    raise FatalError(str(exc)) from exc
                if attempt < cfg.max_retries:
                    delay = calculate_backoff(attempt, cfg.retry_base_delay,
                                             cfg.retry_max_delay, cfg.retry_jitter)
                    self._total_retries += 1
                    await asyncio.sleep(delay)

        raise RetryableError(f"Failed after {cfg.max_retries} retries") from last_exc

    # ── CONTEXT MANAGERS ─────────────────────────────────────────────────────

    @contextmanager
    def tracked_session(self, session_name: str = ""):
        """
        Context manager that resets cost tracking and reports at the end.

        WHY CONTEXT MANAGERS:
          They guarantee cleanup even if an exception occurs.
          The `with` block is the Pythonic way to express "setup → work → teardown".

        USAGE:
          with client.tracked_session("user_query_123") as tracker:
              client.complete("Tell me about Python")
          # tracker.summary() printed automatically
        """
        self.cost_tracker.reset()
        logger.info(f"[Session] Starting: {session_name or 'unnamed'}")
        try:
            yield self.cost_tracker
        finally:
            summary = self.cost_tracker.summary()
            logger.info(f"[Session] End: {session_name} | {summary}")

    @asynccontextmanager
    async def async_tracked_session(self, session_name: str = ""):
        self.cost_tracker.reset()
        try:
            yield self.cost_tracker
        finally:
            logger.info(f"[AsyncSession] End: {session_name} | {self.cost_tracker.summary()}")

    # ── BATCH PROCESSING ─────────────────────────────────────────────────────

    async def batch_complete(
        self,
        prompts: list[str],
        system: Optional[str] = None,
        max_concurrent: int = 5,
    ) -> list[str | Exception]:
        """
        Process multiple prompts concurrently with rate limit control.

        WHY SEMAPHORE:
          asyncio.gather() with 100 prompts fires all 100 at once — hitting
          the rate limit immediately. A semaphore limits active concurrent
          requests to max_concurrent. It's a gate, not a queue.

        ENGINEER TIP: Always limit concurrency when calling external APIs.
        """
        semaphore = asyncio.Semaphore(max_concurrent)

        async def bounded_call(prompt: str) -> str | Exception:
            async with semaphore:
                try:
                    return await self.acomplete(prompt, system=system)
                except Exception as e:
                    logger.warning(f"[Batch] Failed: {e}")
                    return e

        results = await asyncio.gather(*[bounded_call(p) for p in prompts])
        return list(results)

    # ── DIAGNOSTICS ──────────────────────────────────────────────────────────

    def health_check(self) -> dict:
        """Quick sanity check — useful in startup scripts and monitoring."""
        try:
            start = time.perf_counter()
            self._client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=5,
                messages=[{"role": "user", "content": "Hi"}],
            )
            latency = (time.perf_counter() - start) * 1000
            return {"status": "ok", "latency_ms": round(latency, 1), "model": self.config.model}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    @property
    def stats(self) -> dict:
        return {
            **self.cost_tracker.summary(),
            "total_retries": self._total_retries,
            "model": self.config.model,
        }
