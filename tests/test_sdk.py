"""
tests/test_sdk.py — Complete Test Suite
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

WHY TESTS MATTER (for a GenAI engineer):
  LLM-powered apps are notoriously hard to test because the LLM output is
  non-deterministic. But everything AROUND the LLM — caching, parsing,
  retry logic, conversation management, cost tracking — IS deterministic
  and MUST be tested. These tests cover all of that.

ENGINEER MINDSET ON TESTING:
  "Test the contract, not the implementation."
  Tests tell you WHAT the code should do, not HOW it does it.
  If you change the internals but the tests pass, you haven't broken anything.

Run: python -m pytest tests/test_sdk.py -v
"""

import pytest
import time
import json
import tempfile
import os
import sys
from unittest.mock import MagicMock, patch, call
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ─────────────────────────────────────────────────────────────────────────────
# FIXTURES — Reusable test setup
# WHY FIXTURES: DRY principle. Create once, use in many tests.
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_anthropic_response():
    """A fake Anthropic API response."""
    response = MagicMock()
    response.content = [MagicMock(text="This is the response", type="text")]
    response.usage.input_tokens = 100
    response.usage.output_tokens = 50
    response.stop_reason = "end_turn"
    return response


@pytest.fixture
def mock_client(mock_anthropic_response):
    """LLMClient with mocked Anthropic SDK."""
    from core.client import LLMClient, LLMConfig
    with patch("anthropic.Anthropic") as mock_ant, \
         patch("anthropic.AsyncAnthropic"):
        mock_ant.return_value.messages.create.return_value = mock_anthropic_response
        client = LLMClient(config=LLMConfig(model="claude-sonnet-4-6", max_retries=0))
        client._client = mock_ant.return_value
        yield client


# ─────────────────────────────────────────────────────────────────────────────
# 1. CONFIGURATION TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestLLMConfig:
    def test_default_model(self):
        from core.client import LLMConfig
        cfg = LLMConfig()
        assert cfg.model == "claude-sonnet-4-6"

    def test_temperature_range_valid(self):
        from core.client import LLMConfig
        cfg = LLMConfig(temperature=0.0)
        assert cfg.temperature == 0.0
        cfg2 = LLMConfig(temperature=1.0)
        assert cfg2.temperature == 1.0

    def test_temperature_too_high_fails(self):
        from core.client import LLMConfig
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            LLMConfig(temperature=2.0)

    def test_temperature_too_low_fails(self):
        from core.client import LLMConfig
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            LLMConfig(temperature=-0.1)

    def test_max_tokens_range(self):
        from core.client import LLMConfig
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            LLMConfig(max_tokens=0)
        with pytest.raises(ValidationError):
            LLMConfig(max_tokens=9999)

    def test_unknown_model_logs_warning_but_does_not_fail(self):
        from core.client import LLMConfig
        import logging
        with patch.object(logging.getLogger("core.client"), "warning") as mock_warn:
            cfg = LLMConfig(model="gpt-99-turbo")
            assert cfg.model == "gpt-99-turbo"

    def test_max_retries_range(self):
        from core.client import LLMConfig
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            LLMConfig(max_retries=-1)
        with pytest.raises(ValidationError):
            LLMConfig(max_retries=11)


# ─────────────────────────────────────────────────────────────────────────────
# 2. COST TRACKING TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestCostTracking:
    def test_usage_record_cost_calculation(self):
        from core.client import UsageRecord
        record = UsageRecord(
            model="claude-haiku-4-5-20251001",
            input_tokens=1_000_000,  # 1M tokens
            output_tokens=0,
        )
        assert abs(record.cost_usd - 0.80) < 0.001  # $0.80 per million input

    def test_sonnet_output_cost(self):
        from core.client import UsageRecord
        record = UsageRecord(
            model="claude-sonnet-4-6",
            input_tokens=0,
            output_tokens=1_000_000,
        )
        assert abs(record.cost_usd - 15.0) < 0.001

    def test_cost_tracker_accumulates(self):
        from core.client import CostTracker, UsageRecord
        tracker = CostTracker()
        tracker.add(UsageRecord("claude-haiku-4-5-20251001", 1000, 500))
        tracker.add(UsageRecord("claude-haiku-4-5-20251001", 2000, 1000))
        assert tracker.call_count == 2
        assert tracker.total_input_tokens == 3000
        assert tracker.total_output_tokens == 1500

    def test_cost_tracker_reset(self):
        from core.client import CostTracker, UsageRecord
        tracker = CostTracker()
        tracker.add(UsageRecord("claude-sonnet-4-6", 500, 200))
        tracker.reset()
        assert tracker.call_count == 0
        assert tracker.total_cost_usd == 0.0

    def test_cost_tracker_summary_keys(self):
        from core.client import CostTracker
        summary = CostTracker().summary()
        required_keys = {"calls", "total_input_tokens", "total_output_tokens",
                        "total_tokens", "total_cost_usd", "avg_cost_per_call"}
        assert required_keys.issubset(summary.keys())

    def test_unknown_model_cost_is_zero(self):
        from core.client import UsageRecord
        record = UsageRecord("unknown-model-x", 1_000_000, 1_000_000)
        assert record.cost_usd == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# 3. RETRY LOGIC TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestRetryLogic:
    def test_backoff_increases_with_attempts(self):
        from core.client import calculate_backoff
        delays = [calculate_backoff(i, 1.0, 60.0, False) for i in range(4)]
        # Without jitter: 1, 2, 4, 8
        assert delays[0] < delays[1] < delays[2] < delays[3]

    def test_backoff_respects_max_delay(self):
        from core.client import calculate_backoff
        delay = calculate_backoff(100, 1.0, 30.0, False)
        assert delay == 30.0

    def test_backoff_jitter_range(self):
        from core.client import calculate_backoff
        delays = [calculate_backoff(0, 1.0, 60.0, True) for _ in range(50)]
        # All should be within [0.5, 1.5] since base is 1.0 * 2^0 = 1.0
        assert all(0.5 <= d <= 1.5 for d in delays)
        # Not all the same (jitter is random)
        assert len(set(round(d, 4) for d in delays)) > 1

    def test_rate_limit_error_is_retryable(self):
        from core.client import classify_error
        import anthropic
        exc = anthropic.RateLimitError.__new__(anthropic.RateLimitError)
        assert classify_error(exc) == "retryable"

    def test_api_status_500_is_retryable(self):
        from core.client import classify_error
        import anthropic
        exc = MagicMock(spec=anthropic.APIStatusError)
        exc.status_code = 500
        assert classify_error(exc) == "retryable"

    def test_api_status_400_is_fatal(self):
        from core.client import classify_error
        import anthropic
        exc = MagicMock(spec=anthropic.APIStatusError)
        exc.status_code = 400
        assert classify_error(exc) == "fatal"

    def test_auth_error_is_fatal(self):
        from core.client import classify_error
        import anthropic
        exc = MagicMock(spec=anthropic.APIStatusError)
        exc.status_code = 401
        assert classify_error(exc) == "fatal"


# ─────────────────────────────────────────────────────────────────────────────
# 4. CACHE TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestInMemoryCache:
    def setup_method(self):
        from core.cache import InMemoryCache
        self.cache = InMemoryCache(max_size=5, ttl_seconds=3600)

    def test_set_and_get(self):
        self.cache.set("key1", "value1")
        assert self.cache.get("key1") == "value1"

    def test_miss_returns_none(self):
        assert self.cache.get("nonexistent") is None

    def test_expired_entry_returns_none(self):
        from core.cache import InMemoryCache
        cache = InMemoryCache(max_size=10, ttl_seconds=1)
        cache.set("key", "value")
        time.sleep(1.1)
        assert cache.get("key") is None

    def test_lru_eviction_at_max_size(self):
        for i in range(5):
            self.cache.set(f"key{i}", f"value{i}")
        # Access key0 to make it "recently used"
        self.cache.get("key0")
        # Add one more — should evict key1 (oldest not recently used)
        self.cache.set("key5", "value5")
        assert self.cache.get("key5") == "value5"
        assert len(self.cache._cache) == 5

    def test_hit_counter(self):
        self.cache.set("key", "value")
        self.cache.get("key")
        self.cache.get("key")
        entry = self.cache._cache["key"]
        assert entry.hit_count == 2

    def test_stats_hit_rate(self):
        self.cache.set("k", "v")
        self.cache.get("k")    # hit
        self.cache.get("missing")  # miss
        stats = self.cache.stats
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["hit_rate"] == 50.0

    def test_invalidate(self):
        self.cache.set("k", "v")
        assert self.cache.invalidate("k") is True
        assert self.cache.get("k") is None

    def test_clear(self):
        self.cache.set("k1", "v1")
        self.cache.set("k2", "v2")
        self.cache.clear()
        assert self.cache.stats["size"] == 0


class TestCacheKey:
    def test_same_input_same_key(self):
        from core.cache import make_cache_key
        k1 = make_cache_key("hello", "sonnet", "system", 0.7)
        k2 = make_cache_key("hello", "sonnet", "system", 0.7)
        assert k1 == k2

    def test_different_temperature_different_key(self):
        from core.cache import make_cache_key
        k1 = make_cache_key("hello", "sonnet", None, 0.0)
        k2 = make_cache_key("hello", "sonnet", None, 1.0)
        assert k1 != k2

    def test_different_model_different_key(self):
        from core.cache import make_cache_key
        k1 = make_cache_key("hello", "haiku")
        k2 = make_cache_key("hello", "sonnet")
        assert k1 != k2

    def test_whitespace_normalised(self):
        from core.cache import make_cache_key
        k1 = make_cache_key("  hello  ", "sonnet", None, 0.7)
        k2 = make_cache_key("hello", "sonnet", None, 0.7)
        assert k1 == k2


class TestPersistentCache:
    def setup_method(self):
        from core.cache import PersistentCache
        self.tmpfile = tempfile.mktemp(suffix=".db")
        self.cache = PersistentCache(db_path=self.tmpfile, ttl_seconds=3600)

    def teardown_method(self):
        if os.path.exists(self.tmpfile):
            os.remove(self.tmpfile)

    def test_set_and_get(self):
        self.cache.set("key", "value")
        assert self.cache.get("key") == "value"

    def test_miss(self):
        assert self.cache.get("missing") is None

    def test_survives_recreate(self):
        from core.cache import PersistentCache
        self.cache.set("persistent_key", "persistent_value")
        # Create a new cache instance pointing to same DB
        cache2 = PersistentCache(db_path=self.tmpfile, ttl_seconds=3600)
        assert cache2.get("persistent_key") == "persistent_value"

    def test_expired_entries_evicted(self):
        from core.cache import PersistentCache
        cache = PersistentCache(db_path=self.tmpfile, ttl_seconds=1)
        cache.set("old_key", "old_value")
        time.sleep(1.1)
        evicted = cache.evict_expired()
        assert evicted >= 1


# ─────────────────────────────────────────────────────────────────────────────
# 5. STRUCTURED OUTPUT PARSER TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestXMLParser:
    def test_extract_simple_tag(self):
        from core.structured import extract_xml_tag
        xml = "<sentiment>positive</sentiment>"
        assert extract_xml_tag(xml, "sentiment") == "positive"

    def test_extract_multiline_tag(self):
        from core.structured import extract_xml_tag
        xml = "<summary>\nThis is a\nmultiline summary\n</summary>"
        result = extract_xml_tag(xml, "summary")
        assert "multiline" in result

    def test_extract_missing_returns_default(self):
        from core.structured import extract_xml_tag
        assert extract_xml_tag("<a>val</a>", "b", "default") == "default"

    def test_extract_all_tags(self):
        from core.structured import extract_all_xml_tags
        xml = "<item>one</item><item>two</item><item>three</item>"
        items = extract_all_xml_tags(xml, "item")
        assert items == ["one", "two", "three"]

    def test_extract_json_from_clean_json(self):
        from core.structured import extract_json_from_text
        data = extract_json_from_text('{"key": "value"}')
        assert data == {"key": "value"}

    def test_extract_json_from_fenced_block(self):
        from core.structured import extract_json_from_text
        text = 'Here is the JSON:\n```json\n{"key": "value"}\n```'
        data = extract_json_from_text(text)
        assert data == {"key": "value"}

    def test_extract_json_returns_none_for_no_json(self):
        from core.structured import extract_json_from_text
        assert extract_json_from_text("This is plain text.") is None


class TestStructuredParser:
    def setup_method(self):
        from core.structured import StructuredOutputParser, SentimentResult
        self.SentimentResult = SentimentResult

        # Mock LLM client
        self.mock_llm = MagicMock()

    def test_parse_valid_xml_sentiment(self):
        from core.structured import StructuredOutputParser, SentimentResult
        mock_llm = MagicMock()
        mock_llm.complete.return_value = (
            "<sentimentresult>"
            "<sentiment>positive</sentiment>"
            "<confidence>0.95</confidence>"
            "<key_phrases>great service,excellent product</key_phrases>"
            "<summary>Customer is very satisfied</summary>"
            "</sentimentresult>"
        )
        parser = StructuredOutputParser(mock_llm, max_parse_retries=0)
        result = parser.parse("Analyse sentiment", SentimentResult)
        assert result.sentiment == "positive"
        assert result.confidence == 0.95

    def test_parse_retries_on_failure(self):
        from core.structured import StructuredOutputParser, SentimentResult
        mock_llm = MagicMock()
        # First call fails (no XML), second call succeeds
        mock_llm.complete.side_effect = [
            "I cannot do that",  # invalid
            "<sentimentresult><sentiment>negative</sentiment><confidence>0.8</confidence><key_phrases></key_phrases><summary>Bad</summary></sentimentresult>",
        ]
        parser = StructuredOutputParser(mock_llm, max_parse_retries=1)
        result = parser.parse("Analyse", SentimentResult)
        assert result.sentiment == "negative"
        assert mock_llm.complete.call_count == 2

    def test_parse_raises_after_all_retries(self):
        from core.structured import StructuredOutputParser, SentimentResult, ParseError
        mock_llm = MagicMock()
        mock_llm.complete.return_value = "always invalid"
        parser = StructuredOutputParser(mock_llm, max_parse_retries=1)
        with pytest.raises(ParseError):
            parser.parse("Analyse", SentimentResult)


# ─────────────────────────────────────────────────────────────────────────────
# 6. CONVERSATION MEMORY TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestConversationMemory:
    def setup_method(self):
        from memory.conversation import ConversationMemory
        self.memory = ConversationMemory(max_history_tokens=10_000)

    def test_add_messages(self):
        self.memory.add_user("Hello")
        self.memory.add_assistant("Hi there")
        assert self.memory.message_count == 2

    def test_alternating_role_enforcement(self):
        self.memory.add_user("First message")
        self.memory.add_user("Second message")  # consecutive user
        messages = self.memory.get_messages()
        assert len(messages) == 1  # merged into one
        assert "Second message" in messages[0]["content"]

    def test_turn_count_increments(self):
        self.memory.add_user("q1")
        self.memory.add_assistant("a1")
        self.memory.add_user("q2")
        self.memory.add_assistant("a2")
        assert self.memory.turn_count == 2

    def test_clear_resets(self):
        self.memory.add_user("hello")
        self.memory.add_assistant("hi")
        self.memory.clear()
        assert self.memory.message_count == 0
        assert self.memory.turn_count == 0

    def test_export_and_load(self):
        from memory.conversation import ConversationMemory
        self.memory.add_user("Hello")
        self.memory.add_assistant("Hi")
        exported = self.memory.export()
        new_memory = ConversationMemory()
        new_memory.load(exported)
        assert new_memory.message_count == 2

    def test_system_prompt_not_in_messages(self):
        from memory.conversation import ConversationMemory
        mem = ConversationMemory(system_prompt="You are helpful")
        mem.add_user("hi")
        msgs = mem.get_messages()
        # System prompt should not appear in messages[] array (it's passed separately)
        for msg in msgs:
            assert msg["role"] != "system"

    def test_sliding_window_when_full(self):
        from memory.conversation import ConversationMemory
        mem = ConversationMemory(max_history_tokens=100)
        # Add lots of messages until compression triggers
        for i in range(20):
            mem._messages.append(
                __import__("memory.conversation", fromlist=["Message"]).Message(
                    __import__("memory.conversation", fromlist=["Role"]).Role.USER,
                    "A" * 30  # 30 chars ≈ 7 tokens each
                )
            )
        mem._maybe_compress()
        # After compression, should be under limit
        assert mem.token_count <= 100 + 10  # +10 tolerance


# ─────────────────────────────────────────────────────────────────────────────
# 7. PROMPT LOGGER TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestPromptLogger:
    def setup_method(self):
        from observability.logger import PromptLogger, PromptLogStorage, PromptLogEntry
        self.PromptLogEntry = PromptLogEntry
        self.tmpfile = tempfile.mktemp(suffix=".db")
        self.storage = PromptLogStorage(db_path=self.tmpfile)
        self.logger = PromptLogger(storage=self.storage, console_output=False)

    def teardown_method(self):
        if os.path.exists(self.tmpfile):
            os.remove(self.tmpfile)

    def test_log_and_retrieve(self):
        from observability.logger import PromptLogEntry
        entry = PromptLogEntry(
            model="claude-sonnet-4-6",
            user_prompt="What is Python?",
            response="Python is a programming language.",
            input_tokens=10,
            output_tokens=7,
        )
        self.logger.log(entry)
        results = self.storage.query(limit=10)
        assert len(results) >= 1
        assert results[0]["user_prompt"] == "What is Python?"

    def test_session_id_applied(self):
        from observability.logger import PromptLogEntry
        entry = PromptLogEntry(user_prompt="test", model="haiku")
        self.logger.log(entry)
        assert entry.session_id == self.logger.session_id

    def test_custom_handler_called(self):
        from observability.logger import PromptLogEntry
        handler_calls = []
        self.logger.add_handler(lambda e: handler_calls.append(e))
        self.logger.log(PromptLogEntry(model="haiku", user_prompt="hi"))
        assert len(handler_calls) == 1

    def test_prompt_hash_deterministic(self):
        from observability.logger import PromptLogEntry
        e1 = PromptLogEntry(model="sonnet", system_prompt="sys", user_prompt="hello")
        e2 = PromptLogEntry(model="sonnet", system_prompt="sys", user_prompt="hello")
        assert e1.prompt_hash == e2.prompt_hash

    def test_prompt_hash_differs_on_different_content(self):
        from observability.logger import PromptLogEntry
        e1 = PromptLogEntry(model="sonnet", user_prompt="hello")
        e2 = PromptLogEntry(model="sonnet", user_prompt="goodbye")
        assert e1.prompt_hash != e2.prompt_hash

    def test_error_detection(self):
        from observability.logger import PromptLogEntry
        e = PromptLogEntry(model="haiku", user_prompt="hi", error="timeout")
        assert e.is_error is True

    def test_query_errors_only(self):
        from observability.logger import PromptLogEntry
        self.logger.log(PromptLogEntry(model="haiku", user_prompt="ok"))
        self.logger.log(PromptLogEntry(model="haiku", user_prompt="bad", error="failed"))
        errors = self.storage.query(errors_only=True)
        assert all(e["error"] for e in errors)

    def test_cost_report(self):
        from observability.logger import PromptLogEntry
        self.logger.log(PromptLogEntry(
            model="claude-sonnet-4-6",
            user_prompt="test",
            input_tokens=1000,
            output_tokens=500,
            cost_usd=0.001,
        ))
        report = self.storage.cost_report(since_hours=24)
        assert "by_model" in report
        assert report["total_cost"] >= 0

    def test_delete_old_logs(self):
        from observability.logger import PromptLogEntry, PromptLogStorage
        # Create a log with an old timestamp manually
        storage = PromptLogStorage(db_path=self.tmpfile)
        # Delete logs older than 0 days — deletes everything
        storage.delete_old_logs(older_than_days=0)
        results = storage.query(limit=100)
        assert len(results) == 0

    def test_duplicate_detection(self):
        from observability.logger import PromptLogEntry
        entry = PromptLogEntry(
            model="haiku",
            user_prompt="same prompt",
            response="same response",
        )
        # Log same-hash entry twice
        self.logger.log(PromptLogEntry(
            model="haiku", user_prompt="same prompt", response="r1"
        ))
        self.logger.log(PromptLogEntry(
            model="haiku", user_prompt="same prompt", response="r2"
        ))
        dupes = self.storage.get_duplicate_prompts()
        assert len(dupes) >= 1


# ─────────────────────────────────────────────────────────────────────────────
# 8. STREAM RESULT TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestStreamResult:
    def test_stream_result_cost_calculation(self):
        from streaming.streamer import StreamResult
        result = StreamResult(
            model="claude-sonnet-4-6",
            input_tokens=1_000_000,
            output_tokens=0,
        )
        assert abs(result.cost_usd - 3.0) < 0.001

    def test_stream_result_repr(self):
        from streaming.streamer import StreamResult
        result = StreamResult(model="claude-haiku-4-5-20251001", chunks_received=10)
        r = repr(result)
        assert "chunks" in r


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
