"""
memory/conversation.py — Conversation Memory
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

WHY THIS FILE EXISTS:
  LLMs are stateless. Every API call is independent.
  Building a multi-turn chatbot means YOU manage the conversation history.
  This module does that — correctly, with token budgets and summarisation.

ENGINEER MINDSET:
  "State is the enemy of scalability. But chatbots need state.
  The answer: manage state explicitly, not implicitly."

WHAT THIS TEACHES:
  - Multi-turn conversation construction
  - Token budget allocation (how much history can we keep?)
  - Sliding window vs summarise-and-compress strategies
  - The message array format for the Anthropic API
  - How to build a chatbot that "remembers" despite LLM statelessness
"""

import logging
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

logger = logging.getLogger(__name__)


class Role(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


@dataclass
class Message:
    """A single message in a conversation."""
    role: Role
    content: str

    @property
    def token_estimate(self) -> int:
        """Rough token count: ~4 chars per token for English."""
        return max(1, len(self.content) // 4)

    def to_api_dict(self) -> dict:
        """Convert to the format Anthropic API expects."""
        return {"role": self.role.value, "content": self.content}


class ConversationMemory:
    """
    Manages multi-turn conversation history with automatic token management.

    STRATEGIES when context fills up:
    1. SLIDING_WINDOW: Drop oldest messages. Fast but loses early context.
    2. SUMMARISE: Compress old messages into a summary. Preserves semantic content.
    3. TRIM_OLDEST: Like sliding window but removes user+assistant pairs together.

    ENGINEER TIP: Choose based on your use case:
    - Customer support: sliding window (each query is independent)
    - Research assistant: summarise (early context matters)
    - Code assistant: keep system + last 5 turns (recent context is most relevant)
    """

    def __init__(
        self,
        max_history_tokens: int = 50_000,
        system_prompt: Optional[str] = None,
        summarise_when_full: bool = False,
        llm_client=None,  # needed for summarisation
    ):
        self.max_history_tokens = max_history_tokens
        self.system_prompt = system_prompt
        self.summarise_when_full = summarise_when_full
        self._client = llm_client
        self._messages: list[Message] = []
        self._summaries: list[str] = []
        self._turn_count = 0

    def add_user(self, content: str) -> "ConversationMemory":
        """Add a user message. Returns self for chaining."""
        self._messages.append(Message(Role.USER, content))
        self._maybe_compress()
        return self

    def add_assistant(self, content: str) -> "ConversationMemory":
        """Add an assistant message. Returns self for chaining."""
        self._messages.append(Message(Role.ASSISTANT, content))
        self._turn_count += 1
        return self

    def get_messages(self) -> list[dict]:
        """
        Return messages in Anthropic API format.

        ENFORCES ALTERNATING ROLES:
        The API requires user → assistant → user → ... alternation.
        If something is broken, this method fixes it before sending.
        """
        messages = [m.to_api_dict() for m in self._messages]

        # Inject summaries as a system-level note if we have them
        if self._summaries and messages:
            summary_context = "Prior conversation summary: " + " | ".join(self._summaries[-2:])
            if messages[0]["role"] == "user":
                # Prepend to first user message
                messages[0] = {
                    "role": "user",
                    "content": f"[Context: {summary_context}]\n\n{messages[0]['content']}"
                }

        return self._enforce_alternating(messages)

    def _enforce_alternating(self, messages: list[dict]) -> list[dict]:
        """
        Fix consecutive same-role messages by merging them.
        The API will reject [user, user, assistant] — must be [user, assistant, user].
        """
        if not messages:
            return messages

        result = [messages[0]]
        for msg in messages[1:]:
            if msg["role"] == result[-1]["role"]:
                # Merge with previous message
                result[-1]["content"] += "\n\n" + msg["content"]
            else:
                result.append(msg)
        return result

    def _current_tokens(self) -> int:
        return sum(m.token_estimate for m in self._messages)

    def _maybe_compress(self):
        """Compress history if we're approaching the token budget."""
        current = self._current_tokens()
        if current <= self.max_history_tokens:
            return

        logger.info(f"[Memory] Token budget reached ({current} > {self.max_history_tokens}). Compressing.")

        if self.summarise_when_full and self._client:
            self._summarise_old_messages()
        else:
            self._sliding_window()

    def _sliding_window(self, keep_last_n: int = 10):
        """
        Keep only the last N messages.
        Simple but lossy — early context is permanently lost.
        """
        if len(self._messages) > keep_last_n:
            dropped = len(self._messages) - keep_last_n
            self._messages = self._messages[-keep_last_n:]
            logger.info(f"[Memory] Sliding window: dropped {dropped} messages")

    def _summarise_old_messages(self, keep_recent: int = 4):
        """
        Summarise all but the last N messages using the LLM.
        More expensive (one extra API call) but preserves semantic content.
        """
        if len(self._messages) <= keep_recent:
            return

        to_summarise = self._messages[:-keep_recent]
        to_keep = self._messages[-keep_recent:]

        history_text = "\n".join(
            f"{m.role.value.upper()}: {m.content[:200]}"
            for m in to_summarise
        )

        try:
            summary = self._client.complete(
                f"Summarise this conversation in 3-5 sentences, preserving key facts and decisions:\n\n{history_text}",
                temperature=0.3,
            )
            self._summaries.append(summary)
            self._messages = to_keep
            logger.info(f"[Memory] Summarised {len(to_summarise)} messages into {len(summary)} chars")
        except Exception as e:
            logger.warning(f"[Memory] Summarisation failed, falling back to sliding window: {e}")
            self._sliding_window(keep_recent)

    def chat(self, user_message: str, llm_client=None) -> str:
        """
        One-line chat interface. Handles history automatically.

        USAGE:
          memory = ConversationMemory(system_prompt="You are a helpful assistant")
          print(memory.chat("What is Python?"))
          print(memory.chat("And what is async/await?"))  # LLM knows the context
        """
        client = llm_client or self._client
        if not client:
            raise ValueError("No LLM client provided. Pass one to ConversationMemory or chat().")

        self.add_user(user_message)
        messages = self.get_messages()

        response = client.complete(
            prompt="",  # message is in the messages array
            system=self.system_prompt,
            messages=messages,
        )

        self.add_assistant(response)
        return response

    def clear(self):
        """Reset the conversation."""
        self._messages = []
        self._summaries = []
        self._turn_count = 0

    @property
    def turn_count(self) -> int:
        return self._turn_count

    @property
    def token_count(self) -> int:
        return self._current_tokens()

    @property
    def message_count(self) -> int:
        return len(self._messages)

    def export(self) -> list[dict]:
        """Export conversation as a list of dicts (for saving/serialising)."""
        return [{"role": m.role.value, "content": m.content} for m in self._messages]

    def load(self, messages: list[dict]):
        """
        Load a previously exported conversation.

        WHY: Persist conversations to a database and resume them.
        This is how you build "continue your conversation" features.
        """
        self._messages = [
            Message(Role(m["role"]), m["content"])
            for m in messages
            if m["role"] in ("user", "assistant")
        ]
        self._turn_count = sum(1 for m in self._messages if m.role == Role.ASSISTANT)

    def summary(self) -> dict:
        return {
            "turns": self._turn_count,
            "messages": self.message_count,
            "estimated_tokens": self.token_count,
            "has_summaries": len(self._summaries),
        }
