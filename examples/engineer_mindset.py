"""
examples/usage_examples.py — Real Usage of Every SDK Feature
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Run individual examples:
  python examples/usage_examples.py basic
  python examples/usage_examples.py streaming
  python examples/usage_examples.py structured
  python examples/usage_examples.py caching
  python examples/usage_examples.py memory
  python examples/usage_examples.py async
  python examples/usage_examples.py batch
  python examples/usage_examples.py logging
  python examples/usage_examples.py mindset  ← no API key needed
  python examples/usage_examples.py all
"""

import sys
import os
import asyncio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE 1: Basic Completion with Cost Tracking
# ─────────────────────────────────────────────────────────────────────────────

def example_basic():
    """
    Most basic usage. Shows: config validation, cost tracking, session context.

    WHAT TO NOTICE:
    - LLMConfig validates at creation time (fail fast)
    - tracked_session() resets cost counter and reports at end
    - stats property gives you the full picture
    """
    from core.client import LLMClient, LLMConfig

    print("\n=== EXAMPLE 1: Basic Completion ===")

    config = LLMConfig(
        model="claude-haiku-4-5-20251001",
        max_tokens=300,
        temperature=0.7,
        max_retries=2,
    )
    client = LLMClient(config=config)

    with client.tracked_session("basic_demo") as tracker:
        response = client.complete(
            prompt="What are the 3 most important principles of software engineering? Be concise.",
            system="You are a senior software engineer. Give direct, practical answers."
        )
        print(f"\nResponse:\n{response}")

    print(f"\nSession stats: {tracker.summary()}")
    print(f"Total retries: {client.stats['total_retries']}")


# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE 2: Streaming
# ─────────────────────────────────────────────────────────────────────────────

def example_streaming():
    """
    Shows all three streaming patterns: generator, callback, collect.

    WHAT TO NOTICE:
    - Generator: you control the loop, get each token instantly
    - Callback: useful for WebSockets — push each token to a client
    - Collect: streaming internally, returns full result with metadata
    """
    import anthropic
    from streaming.streamer import Streamer

    print("\n=== EXAMPLE 2: Streaming ===")

    client = anthropic.Anthropic()
    streamer = Streamer(client, model="claude-haiku-4-5-20251001", max_tokens=200)

    # Pattern A: Generator — most flexible
    print("\nPattern A: Generator (token by token):")
    print("-" * 40)
    chunks = 0
    for chunk in streamer.stream("Write one paragraph about Python in 3 sentences."):
        print(chunk, end="", flush=True)
        chunks += 1
    print(f"\n[{chunks} chunks received]")

    # Pattern B: Collect — streaming internally, full result at end
    print("\nPattern B: Collect with metadata:")
    print("-" * 40)
    result = streamer.collect(
        "Name 3 Python design patterns in one word each.",
        print_live=True,
    )
    print(f"\nMetadata: {result.chunks_received} chunks, "
          f"{result.input_tokens}in/{result.output_tokens}out, "
          f"${result.cost_usd:.6f}, {result.duration_ms:.0f}ms")


# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE 3: Structured Output
# ─────────────────────────────────────────────────────────────────────────────

def example_structured():
    """
    Parse LLM output into validated Pydantic models.

    WHAT TO NOTICE:
    - You get a typed Python object back, not raw text
    - Pydantic validates field types automatically
    - Parser retries if the LLM produces malformed output
    - Generic: works with ANY Pydantic model you define
    """
    from core.client import LLMClient, LLMConfig
    from core.structured import StructuredOutputParser, SentimentResult, EntityExtraction

    print("\n=== EXAMPLE 3: Structured Output ===")

    client = LLMClient(config=LLMConfig(model="claude-haiku-4-5-20251001", max_tokens=400))
    parser = StructuredOutputParser(client, max_parse_retries=2)

    # Example A: Sentiment analysis
    print("\nA: Sentiment Analysis:")
    result = parser.parse(
        prompt="Analyse the sentiment of: 'I absolutely love using Claude! It saves me hours every day. Though sometimes it can be a bit slow.'",
        output_model=SentimentResult,
    )
    print(f"   Sentiment:   {result.sentiment}")
    print(f"   Confidence:  {result.confidence}")
    print(f"   Key phrases: {result.key_phrases}")
    print(f"   Summary:     {result.summary}")

    # Example B: Entity extraction
    print("\nB: Entity Extraction:")
    result2 = parser.parse(
        prompt="Extract entities from: 'Elon Musk's company SpaceX launched from Cape Canaveral in Florida on January 15, 2024.'",
        output_model=EntityExtraction,
    )
    print(f"   People:        {result2.people}")
    print(f"   Organizations: {result2.organizations}")
    print(f"   Locations:     {result2.locations}")
    print(f"   Dates:         {result2.dates}")


# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE 4: Caching
# ─────────────────────────────────────────────────────────────────────────────

def example_caching():
    """
    Shows in-memory and persistent caching, plus the CachingLLMClient.

    WHAT TO NOTICE:
    - First call hits the API (cache miss)
    - Second identical call is instant (cache hit)
    - Hit rate metric tells you how much you're saving
    - Persistent cache survives process restarts
    """
    from core.client import LLMClient, LLMConfig
    from core.cache import InMemoryCache, CachingLLMClient, make_cache_key
    import time

    print("\n=== EXAMPLE 4: Caching ===")

    base_client = LLMClient(config=LLMConfig(
        model="claude-haiku-4-5-20251001", max_tokens=200
    ))
    cache = InMemoryCache(max_size=100, ttl_seconds=3600)
    cached_client = CachingLLMClient(base_client, cache)

    prompt = "What is the capital of France? Answer in one word."

    # First call — cache miss, hits API
    print("\nCall 1 (cache miss):")
    t1 = time.perf_counter()
    r1 = cached_client.complete(prompt, temperature=0.0)
    t1 = (time.perf_counter() - t1) * 1000
    print(f"  Response: {r1.strip()}")
    print(f"  Time: {t1:.0f}ms (API call)")

    # Second call — cache hit, instant
    print("\nCall 2 (cache hit):")
    t2 = time.perf_counter()
    r2 = cached_client.complete(prompt, temperature=0.0)
    t2 = (time.perf_counter() - t2) * 1000
    print(f"  Response: {r2.strip()}")
    print(f"  Time: {t2:.2f}ms (from cache!)")
    print(f"  Speedup: {t1/max(t2,0.01):.0f}x faster")

    print(f"\nCache stats: {cache.stats}")


# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE 5: Conversation Memory
# ─────────────────────────────────────────────────────────────────────────────

def example_conversation_memory():
    """
    Multi-turn conversation where the LLM remembers previous messages.

    WHAT TO NOTICE:
    - Each .chat() call includes full history automatically
    - The LLM builds on previous answers (asks "And what about X?" — it knows X)
    - Export/load lets you persist and resume conversations
    - Token count shows you when you're approaching limits
    """
    from core.client import LLMClient, LLMConfig
    from memory.conversation import ConversationMemory

    print("\n=== EXAMPLE 5: Conversation Memory ===")

    client = LLMClient(config=LLMConfig(
        model="claude-haiku-4-5-20251001", max_tokens=200, temperature=0.7
    ))

    memory = ConversationMemory(
        system_prompt="You are a concise Python tutor. Keep answers under 3 sentences.",
        max_history_tokens=10_000,
    )

    questions = [
        "What is a Python decorator?",
        "Can you show me a simple example of one?",
        "What's the difference between @staticmethod and @classmethod?",
    ]

    print()
    for q in questions:
        print(f"User: {q}")
        response = memory.chat(q, llm_client=client)
        print(f"AI:   {response}\n")

    print(f"Conversation stats: {memory.summary()}")

    # Show export/load
    exported = memory.export()
    print(f"\nExported {len(exported)} messages (saveable to database)")

    from memory.conversation import ConversationMemory as CM
    resumed = CM(system_prompt="You are a concise Python tutor.")
    resumed.load(exported)
    print(f"Resumed with {resumed.message_count} messages loaded from export")


# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE 6: Async Batch Processing
# ─────────────────────────────────────────────────────────────────────────────

async def example_async_batch():
    """
    Process many prompts concurrently with rate limiting.

    WHAT TO NOTICE:
    - asyncio.gather() runs all calls concurrently
    - Semaphore prevents hitting rate limits
    - Failed calls return Exception objects (not crashes)
    - Time savings are dramatic at scale
    """
    from core.client import LLMClient, LLMConfig
    import time

    print("\n=== EXAMPLE 6: Async Batch Processing ===")

    client = LLMClient(config=LLMConfig(
        model="claude-haiku-4-5-20251001", max_tokens=50
    ))

    prompts = [
        "Capital of India?",
        "Capital of France?",
        "Capital of Japan?",
        "Capital of Brazil?",
        "Capital of Australia?",
    ]

    print(f"\nProcessing {len(prompts)} prompts concurrently (max 3 at a time)...")
    start = time.perf_counter()

    results = await client.batch_complete(
        prompts=prompts,
        system="Answer in one word only.",
        max_concurrent=3,
    )

    elapsed = (time.perf_counter() - start) * 1000
    print(f"Completed in {elapsed:.0f}ms\n")

    for prompt, result in zip(prompts, results):
        if isinstance(result, Exception):
            print(f"  ❌ '{prompt}' → Error: {result}")
        else:
            print(f"  ✓  '{prompt}' → {result.strip()}")

    print(f"\nCost summary: {client.cost_tracker.summary()}")


# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE 7: Full Logging Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def example_logging():
    """
    Shows prompt logging, cost reports, and duplicate detection.

    WHAT TO NOTICE:
    - Every call is transparently logged (you don't change your code)
    - SQLite storage persists logs across sessions
    - Cost report aggregates by model
    - Duplicate detection shows cache opportunities
    """
    import tempfile, os
    from core.client import LLMClient, LLMConfig
    from observability.logger import PromptLogger, PromptLogStorage

    print("\n=== EXAMPLE 7: Full Logging Pipeline ===")

    # Use a temp DB for the demo
    tmpdb = tempfile.mktemp(suffix=".db")
    storage = PromptLogStorage(db_path=tmpdb)
    prompt_logger = PromptLogger(
        storage=storage,
        console_output=True,
        session_id="demo_session_001",
        tags=["example", "demo"],
    )

    base_client = LLMClient(config=LLMConfig(
        model="claude-haiku-4-5-20251001", max_tokens=100
    ))
    logged_client = prompt_logger.wrap_client(base_client)

    print("\nMaking 3 API calls (all logged automatically):")
    logged_client.complete("What is 2+2?", tags=["math"])
    logged_client.complete("What is the speed of light?", tags=["physics"])
    logged_client.complete("What is 2+2?", tags=["math"])   # duplicate!

    print("\nCost report (last 24h):")
    report = storage.cost_report(since_hours=24)
    for model_data in report["by_model"]:
        print(f"  {model_data['model']}: {model_data['calls']} calls, "
              f"${model_data['total_cost']:.6f}")

    print("\nDuplicate prompts (cache opportunities):")
    dupes = storage.get_duplicate_prompts()
    for d in dupes:
        print(f"  '{d['example_prompt'][:40]}...' — sent {d['count']}x "
              f"(${d['wasted_cost']:.6f} wasted)")

    # Cleanup
    os.remove(tmpdb)


# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE 8: No-API Engineer Mindset Demo
# ─────────────────────────────────────────────────────────────────────────────

def example_mindset():
    """
    Runs the engineer mindset demonstrations without any API key.
    Pure Python — teaches patterns and thinking.
    """
    from examples.engineer_mindset import (
        demonstrate_cost_awareness,
        demonstrate_async_advantage_concept,
        demonstrate_decorator_pattern,
        demonstrate_error_handling_philosophy,
        demonstrate_structured_thinking,
    )

    demonstrate_cost_awareness()
    demonstrate_async_advantage_concept()
    demonstrate_decorator_pattern()
    demonstrate_error_handling_philosophy()
    demonstrate_structured_thinking()


# ─────────────────────────────────────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────────────────────────────────────

EXAMPLES = {
    "basic":      example_basic,
    "streaming":  example_streaming,
    "structured": example_structured,
    "caching":    example_caching,
    "memory":     example_conversation_memory,
    "async":      lambda: asyncio.run(example_async_batch()),
    "logging":    example_logging,
    "mindset":    example_mindset,
}


def run_all():
    for name, fn in EXAMPLES.items():
        print(f"\n{'='*60}")
        print(f"RUNNING: {name.upper()}")
        print('='*60)
        try:
            fn()
        except Exception as e:
            print(f"[SKIPPED] {name}: {e}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "mindset"

    if mode == "all":
        run_all()
    elif mode in EXAMPLES:
        EXAMPLES[mode]()
    else:
        print(f"Unknown example: {mode}")
        print(f"Available: {', '.join(EXAMPLES.keys())}, all")
        sys.exit(1)
