"""
examples/engineer_mindset.py — How to Think Like a Senior AI Engineer
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

This file is NOT just code. It's a thinking framework.
Read every comment carefully. The code is secondary.
The mindset is what makes you dangerous as an engineer.
"""

# ─────────────────────────────────────────────────────────────────────────────
# MENTAL MODEL 1: LAYERS OF ABSTRACTION
#
# JUNIOR MINDSET:  "I'll call the API and get the response"
# SENIOR MINDSET:  "I'll build a layer that handles retries, costs,
#                   logging, and caching — then EVERY feature uses it"
#
# Think in layers:
#   Layer 0: Raw Anthropic SDK (you never touch this directly)
#   Layer 1: LLMClient (retry, cost, async) ← you built this
#   Layer 2: CachingClient + LoggingClient (decorators)
#   Layer 3: StructuredParser, Streamer, Memory (features)
#   Layer 4: Your application (business logic)
#
# Each layer ONLY knows about the layer below it.
# This is called "separation of concerns" and it's the most important
# design principle in software engineering.
# ─────────────────────────────────────────────────────────────────────────────

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
import time


# ─────────────────────────────────────────────────────────────────────────────
# MENTAL MODEL 2: MEASURE BEFORE OPTIMISING
#
# Wrong order: optimise → measure → realise you optimised the wrong thing
# Right order:  measure → identify bottleneck → optimise → measure again
# ─────────────────────────────────────────────────────────────────────────────

def demonstrate_cost_awareness():
    """
    ENGINEER TIP: Before writing a single line of LLM code, ask:
    1. How many times will this run per day?
    2. How many tokens per call?
    3. What's the monthly cost at scale?

    Example math:
      1000 users/day × 500 tokens/call × $3/1M tokens = $1.50/day = $45/month
      With 40% cache hit rate: $27/month
      With Haiku instead of Sonnet: $5.40/month

    This math takes 2 minutes and saves thousands of dollars.
    """
    from core.client import TOKEN_COSTS_PER_MILLION

    print("\n" + "="*60)
    print("COST AWARENESS CALCULATOR")
    print("="*60)

    scenarios = [
        {"model": "claude-haiku-4-5-20251001", "calls_per_day": 1000, "avg_input": 500, "avg_output": 200},
        {"model": "claude-sonnet-4-6",          "calls_per_day": 1000, "avg_input": 500, "avg_output": 200},
        {"model": "claude-opus-4-6",            "calls_per_day": 1000, "avg_input": 500, "avg_output": 200},
    ]

    for s in scenarios:
        rates = TOKEN_COSTS_PER_MILLION.get(s["model"], {"input": 0, "output": 0})
        daily_input_cost  = (s["calls_per_day"] * s["avg_input"]  / 1_000_000) * rates["input"]
        daily_output_cost = (s["calls_per_day"] * s["avg_output"] / 1_000_000) * rates["output"]
        daily_total = daily_input_cost + daily_output_cost
        monthly = daily_total * 30

        print(f"\n  Model: {s['model'].split('-')[1].capitalize()}")
        print(f"  Daily cost:   ${daily_total:.4f}")
        print(f"  Monthly cost: ${monthly:.2f}")
        print(f"  With 40% cache: ${monthly * 0.6:.2f}/month")


# ─────────────────────────────────────────────────────────────────────────────
# MENTAL MODEL 3: ASYNC IS NOT MAGIC, IT'S A TOOL
#
# WHEN TO USE ASYNC:
#   ✅ Fetching from multiple APIs simultaneously
#   ✅ Handling many concurrent web requests
#   ✅ Processing a batch of LLM calls in parallel
#
# WHEN NOT TO USE ASYNC:
#   ❌ A single LLM call in a script
#   ❌ CPU-bound work (use multiprocessing instead)
#   ❌ Simple sequential scripts
# ─────────────────────────────────────────────────────────────────────────────

def demonstrate_async_advantage_concept():
    """
    Shows WHY parallel matters — without making real API calls.

    Sequential: 5 calls × 2s each = 10 seconds
    Parallel:   5 calls × 2s each = 2 seconds (all run at once)

    The math: asyncio.gather() turns O(n) into O(1) for I/O-bound work.
    """
    print("\n" + "="*60)
    print("SEQUENTIAL vs PARALLEL — CONCEPT DEMO")
    print("="*60)

    async def fake_llm_call(prompt: str, delay: float = 0.1) -> str:
        """Simulates a 100ms LLM call."""
        await asyncio.sleep(delay)
        return f"Response to: {prompt[:30]}"

    async def sequential_demo():
        prompts = [f"Question {i}" for i in range(5)]
        start = time.perf_counter()
        results = []
        for p in prompts:
            result = await fake_llm_call(p)
            results.append(result)
        elapsed = time.perf_counter() - start
        print(f"\n  Sequential: {len(results)} calls in {elapsed:.3f}s")
        return elapsed

    async def parallel_demo():
        prompts = [f"Question {i}" for i in range(5)]
        start = time.perf_counter()
        results = await asyncio.gather(*[fake_llm_call(p) for p in prompts])
        elapsed = time.perf_counter() - start
        print(f"  Parallel:   {len(results)} calls in {elapsed:.3f}s")
        print(f"  Speedup:    {0.5/elapsed:.1f}x faster")
        return elapsed

    asyncio.run(sequential_demo())
    asyncio.run(parallel_demo())


# ─────────────────────────────────────────────────────────────────────────────
# MENTAL MODEL 4: DESIGN PATTERNS YOU'LL USE DAILY
# ─────────────────────────────────────────────────────────────────────────────

def demonstrate_decorator_pattern():
    """
    The Decorator Pattern: Add behaviour without changing the original class.

    In this SDK: LLMClient → add logging → add caching → add metrics
    Each decorator wraps the previous one. The caller sees one interface.

    WHY THIS MATTERS: Open/Closed Principle
    "Open for extension, closed for modification"
    You extend behaviour by wrapping, not by editing existing code.
    Editing existing code breaks things. Wrapping is safe.
    """
    print("\n" + "="*60)
    print("DECORATOR PATTERN DEMO")
    print("="*60)

    # Simulate the decoration chain
    class BaseClient:
        def complete(self, prompt): return f"[BASE] Response to: {prompt}"

    class LoggingDecorator:
        def __init__(self, client):
            self._client = client
        def complete(self, prompt):
            print(f"  [LOG] Calling with: {prompt[:20]}...")
            result = self._client.complete(prompt)
            print(f"  [LOG] Got: {result[:30]}...")
            return result
        def __getattr__(self, name):
            return getattr(self._client, name)

    class CachingDecorator:
        def __init__(self, client):
            self._client = client
            self._cache = {}
        def complete(self, prompt):
            if prompt in self._cache:
                print(f"  [CACHE] HIT!")
                return self._cache[prompt]
            result = self._client.complete(prompt)
            self._cache[prompt] = result
            return result
        def __getattr__(self, name):
            return getattr(self._client, name)

    # Stack the decorators
    base = BaseClient()
    logged = LoggingDecorator(base)
    cached = CachingDecorator(logged)

    print("\n  First call (cache miss):")
    cached.complete("What is Python?")
    print("\n  Second call (cache hit):")
    cached.complete("What is Python?")


# ─────────────────────────────────────────────────────────────────────────────
# MENTAL MODEL 5: ERROR HANDLING PHILOSOPHY
#
# JUNIOR: try/except Exception: pass  ← NEVER DO THIS
# SENIOR: catch specific exceptions, handle each appropriately
#
# Three categories of errors:
# 1. EXPECTED errors: handle gracefully (rate limits, timeouts)
# 2. UNEXPECTED errors: log with full context, re-raise or alert
# 3. FATAL errors: crash loudly (startup config errors)
#
# "Fail fast and loudly on startup. Fail gracefully at runtime."
# ─────────────────────────────────────────────────────────────────────────────

def demonstrate_error_handling_philosophy():
    print("\n" + "="*60)
    print("ERROR HANDLING PHILOSOPHY")
    print("="*60)

    # BAD: swallows all errors silently
    def bad_llm_call_handler(response_text):
        try:
            return response_text.split(":")[1].strip()
        except:  # noqa - this is the BAD example
            return None  # silent failure - debugging nightmare

    # GOOD: specific, informative, recoverable
    def good_llm_call_handler(response_text: str) -> str:
        try:
            parts = response_text.split(":", maxsplit=1)
            if len(parts) < 2:
                raise ValueError(
                    f"Expected 'key: value' format, got: '{response_text[:50]}'"
                )
            return parts[1].strip()
        except ValueError as e:
            # Log with context, return a safe default
            print(f"  [WARN] Parse error (returning empty): {e}")
            return ""
        except AttributeError:
            raise TypeError(f"response_text must be a string, got {type(response_text)}")

    print("\n  Bad handler (silently fails):")
    result = bad_llm_call_handler("malformed response")
    print(f"  Result: {result!r}  ← None, no idea what went wrong")

    print("\n  Good handler (informative):")
    result = good_llm_call_handler("malformed response")
    print(f"  Result: {result!r}  ← Empty string, clear warning logged")


# ─────────────────────────────────────────────────────────────────────────────
# MENTAL MODEL 6: HOW TO READ A NEW CODEBASE
#
# When you join a new AI project, read in this order:
# 1. README — what does this do and why?
# 2. requirements.txt — what depends on what?
# 3. Main entry point — how does it start?
# 4. Data models / schemas — what is the shape of the data?
# 5. Tests — what does correct behaviour look like?
# 6. Core business logic — how does the main flow work?
#
# Do NOT start by reading utility functions or helpers.
# Do NOT dive into the deepest file first.
# Top-down, not bottom-up.
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# MENTAL MODEL 7: THE 80/20 RULE FOR AI ENGINEERING
#
# 80% of GenAI engineering value comes from:
#   1. Prompt design (system prompts, few-shot examples)
#   2. Output parsing and validation
#   3. Cost and latency optimisation
#   4. Error handling and retry logic
#   5. Observability (logging, tracing, monitoring)
#
# 20% comes from:
#   - Choosing the "right" model (Sonnet vs GPT-4o)
#   - Fine-tuning (rarely needed, often overused)
#   - Fancy architectures (usually overkill)
#
# "Make it work. Make it right. Make it fast." — Kent Beck
# In that order. Always.
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# MENTAL MODEL 8: THE CAREER GROWTH LADDER
#
# L1 (Beginner):   Can call an API and get a response
# L2 (Junior):     Can build a feature using an LLM
# L3 (Mid):        Can build a system (multiple LLMs, tools, memory)
# L4 (Senior):     Can design the architecture, reason about trade-offs
# L5 (Staff):      Can see the entire technical + business picture
#                  Can mentor others to L3-L4
#
# What separates each level:
# L1 → L2: Learn to handle errors, parse output, write tests
# L2 → L3: Learn system design, async, caching, observability
# L3 → L4: Learn to say NO to bad ideas. Reason about cost/risk/complexity
# L4 → L5: Learn to communicate. Write docs. Make others faster.
#
# This SDK teaches L2 → L3 skills. The mindset comments teach L3 → L4.
# ─────────────────────────────────────────────────────────────────────────────

def demonstrate_structured_thinking():
    """
    ENGINEER TIP: When faced with any technical problem, structure your thinking:

    1. WHAT is the problem? (not the symptom, the root cause)
    2. WHAT are the constraints? (time, cost, reliability, complexity)
    3. WHAT are the options? (always at least 3)
    4. WHAT are the tradeoffs? (every option has downsides)
    5. WHAT would you choose and WHY?

    Example: "Our LLM responses are too slow (3s average)"

    Options:
      A. Switch to Haiku (faster, cheaper, lower quality)
      B. Add streaming (feels faster, same latency)
      C. Add caching (same speed on miss, instant on hit)
      D. Parallel calls (split the prompt into smaller pieces)

    Tradeoffs:
      A: Quality drops — acceptable for simple classification, not for complex generation
      B: No real speed improvement — better for UX, not throughput
      C: Only helps repeated prompts — great if 40%+ are duplicates
      D: Complex to implement — only if prompts are naturally parallelisable

    Decision: Start with B (streaming) for immediate UX win, then add C (caching).
    Measure. If still slow, revisit A and D.
    """
    print("\n" + "="*60)
    print("STRUCTURED PROBLEM SOLVING FRAMEWORK")
    print("="*60)
    print("""
  Problem: LLM responses are slow (3s average)

  Options:
    A. Haiku model    → Faster, cheaper, lower quality
    B. Streaming      → Feels faster (UX win), same real latency
    C. Caching        → Instant on hit, same on miss
    D. Parallel calls → Complex, only works for independent sub-tasks

  Analysis:
    If duplicate prompts > 30%: START with C
    If UX is the complaint:     START with B
    If quality is acceptable:   Try A for classification tasks
    If prompts are modular:     Try D for research/summarisation

  ALWAYS MEASURE FIRST. "It feels slow" ≠ "it IS slow in the way you think"
    """)


if __name__ == "__main__":
    print("\n" + "🧠 " * 20)
    print("ENGINEER MINDSET — DEVMIND AI COURSE")
    print("🧠 " * 20)

    demonstrate_cost_awareness()
    demonstrate_async_advantage_concept()
    demonstrate_decorator_pattern()
    demonstrate_error_handling_philosophy()
    demonstrate_structured_thinking()

    print("\n" + "="*60)
    print("KEY TAKEAWAYS FOR YOUR CAREER:")
    print("="*60)
    print("""
  1. Think in layers. Build once, use everywhere.
  2. Measure cost before writing code. Know the math.
  3. Async for parallel I/O, not for single calls.
  4. Decorate, don't modify. Open/Closed Principle.
  5. Fail fast on startup. Fail gracefully at runtime.
  6. Read top-down: README → models → tests → logic.
  7. 80% of value comes from prompts, parsing, cost, errors, observability.
  8. Make it work → right → fast. Always in this order.
  9. Structure every technical decision: what/constraints/options/tradeoffs.
 10. The best code is code you don't have to write. Cache, reuse, abstract.
    """)
