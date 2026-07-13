"""
streaming/streamer.py — Real-Time Token Streaming
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

WHY THIS FILE EXISTS:
  Streaming is not optional for production AI apps. Users stare at a blank
  screen for 10 seconds while waiting for a 500-token response, then leave.
  With streaming they see the first word in <500ms and stay engaged.
  This module makes streaming as easy as calling .stream() instead of .complete().

ENGINEER MINDSET:
  "Perceived performance matters as much as real performance."
  A 10s response that streams feels faster than a 3s response that blocks.
  This is a UX insight that backend engineers often miss.

WHAT THIS TEACHES:
  - Generator pattern (yield) for memory-efficient streaming
  - Async generators (async for) for non-blocking streams
  - Event-driven architecture (callbacks for each token)
  - How to accumulate streamed output for logging/cost tracking
  - How to handle stream interruptions gracefully
"""

import time
import logging
from typing import Generator, AsyncGenerator, Callable, Optional
from dataclasses import dataclass, field

import anthropic

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# STREAM RESULT — Accumulates the full response while streaming
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class StreamResult:
    """
    Holds the complete result after a stream finishes.

    WHY COLLECT AFTER STREAMING:
      You need the final text for logging, the usage for cost tracking,
      and the stop_reason for error detection — but you only get these
      after the stream completes. This object accumulates them.
    """
    text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = ""
    duration_ms: float = 0.0
    model: str = ""
    chunks_received: int = 0

    @property
    def cost_usd(self) -> float:
        from core.client import TOKEN_COSTS_PER_MILLION
        rates = TOKEN_COSTS_PER_MILLION.get(self.model, {"input": 0, "output": 0})
        return round(
            (self.input_tokens / 1_000_000) * rates["input"] +
            (self.output_tokens / 1_000_000) * rates["output"],
            8
        )

    def __repr__(self):
        return (f"StreamResult({len(self.text)} chars, "
                f"{self.chunks_received} chunks, "
                f"${self.cost_usd:.6f}, {self.duration_ms:.0f}ms)")


# ─────────────────────────────────────────────────────────────────────────────
# TOKEN CALLBACK TYPE
# WHY: Callbacks let callers react to each token however they want —
# print it, send over WebSocket, update a UI — without changing this module.
# ─────────────────────────────────────────────────────────────────────────────

TokenCallback = Callable[[str], None]


# ─────────────────────────────────────────────────────────────────────────────
# SYNC STREAMER
# ─────────────────────────────────────────────────────────────────────────────

class Streamer:
    """
    Synchronous streaming wrapper.

    USAGE (generator pattern — most flexible):
      for chunk in streamer.stream("Write me a poem"):
          print(chunk, end="", flush=True)

    USAGE (callback pattern — useful for WebSockets):
      streamer.stream_with_callback("Write a poem", on_token=send_to_websocket)

    USAGE (simple collect — streaming but you want the full text):
      result = streamer.collect("Write a poem")
      print(result.text)
    """

    def __init__(self, client: anthropic.Anthropic, model: str, max_tokens: int = 1024):
        self._client = client
        self.model = model
        self.max_tokens = max_tokens

    def stream(
        self,
        prompt: str,
        system: Optional[str] = None,
        messages: Optional[list[dict]] = None,
        temperature: float = 0.7,
    ) -> Generator[str, None, StreamResult]:
        """
        Yields text chunks as they arrive from the API.

        WHY GENERATOR NOT A LIST:
          A list would buffer the entire response in memory before returning.
          A generator yields each chunk immediately as it arrives.
          For streaming, generators are always the right choice.

        YIELD VALUE: each chunk of text (a few characters typically)
        RETURN VALUE: the full StreamResult (accessible via .send(None) or after loop)
        """
        msgs = messages or [{"role": "user", "content": prompt}]
        kwargs = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": temperature,
            "messages": msgs,
        }
        if system:
            kwargs["system"] = system

        result = StreamResult(model=self.model)
        start = time.perf_counter()

        try:
            with self._client.messages.stream(**kwargs) as stream:
                for chunk in stream.text_stream:
                    result.text += chunk
                    result.chunks_received += 1
                    yield chunk

                # Collect final metadata after stream ends
                final = stream.get_final_message()
                result.input_tokens = final.usage.input_tokens
                result.output_tokens = final.usage.output_tokens
                result.stop_reason = final.stop_reason or ""
                result.duration_ms = (time.perf_counter() - start) * 1000

                logger.info(f"[Streamer] Complete: {result.chunks_received} chunks, "
                           f"{result.input_tokens}in {result.output_tokens}out, "
                           f"{result.duration_ms:.0f}ms")

        except anthropic.APIStatusError as e:
            logger.error(f"[Streamer] API error during stream: {e}")
            raise
        except Exception as e:
            logger.error(f"[Streamer] Unexpected stream error: {e}")
            raise

        return result

    def stream_with_callback(
        self,
        prompt: str,
        on_token: TokenCallback,
        on_complete: Optional[Callable[[StreamResult], None]] = None,
        system: Optional[str] = None,
        temperature: float = 0.7,
    ) -> StreamResult:
        """
        Stream with a callback for each token.

        WHY CALLBACKS:
          Generators require the caller to drive the loop (for chunk in ...).
          Callbacks let this class drive the loop — more useful when
          you're sending tokens to a WebSocket or updating a UI reactively.

        PATTERN: Strategy pattern — the caller provides the strategy for
        handling tokens; this class provides the mechanism.
        """
        result = StreamResult(model=self.model)
        msgs = [{"role": "user", "content": prompt}]
        kwargs = {"model": self.model, "max_tokens": self.max_tokens,
                  "temperature": temperature, "messages": msgs}
        if system:
            kwargs["system"] = system

        start = time.perf_counter()

        with self._client.messages.stream(**kwargs) as stream:
            for chunk in stream.text_stream:
                result.text += chunk
                result.chunks_received += 1
                on_token(chunk)

            final = stream.get_final_message()
            result.input_tokens = final.usage.input_tokens
            result.output_tokens = final.usage.output_tokens
            result.stop_reason = final.stop_reason or ""
            result.duration_ms = (time.perf_counter() - start) * 1000

        if on_complete:
            on_complete(result)

        return result

    def collect(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.7,
        print_live: bool = False,
    ) -> StreamResult:
        """
        Stream internally but return the complete text at the end.

        USE WHEN: You want streaming for speed (lower time-to-first-token)
        but your code only needs the final text.

        WHY STREAM AT ALL IF YOU COLLECT:
          Streaming reduces latency on the API side — tokens generate faster
          when not buffered. Also, if the stream fails halfway, you get
          partial text instead of nothing.
        """
        chunks = []

        gen = self.stream(prompt, system=system, temperature=temperature)
        result = StreamResult(model=self.model)

        try:
            while True:
                chunk = next(gen)
                chunks.append(chunk)
                if print_live:
                    print(chunk, end="", flush=True)
        except StopIteration as e:
            if e.value:
                result = e.value
                result.text = "".join(chunks)

        if print_live:
            print()  # newline after streaming

        return result


# ─────────────────────────────────────────────────────────────────────────────
# ASYNC STREAMER
# ENGINEER TIP: Async streaming is what you use in FastAPI/Starlette
# to send Server-Sent Events (SSE) to the browser in real time.
# ─────────────────────────────────────────────────────────────────────────────

class AsyncStreamer:
    """
    Async streaming for use in async web frameworks (FastAPI, Starlette, etc.)

    USAGE in FastAPI:
      from fastapi.responses import StreamingResponse

      @app.get("/stream")
      async def stream_endpoint():
          async def generator():
              async for chunk in async_streamer.stream("Write a story"):
                  yield f"data: {chunk}\\n\\n"
          return StreamingResponse(generator(), media_type="text/event-stream")
    """

    def __init__(self, client: anthropic.AsyncAnthropic, model: str, max_tokens: int = 1024):
        self._client = client
        self.model = model
        self.max_tokens = max_tokens

    async def stream(
        self,
        prompt: str,
        system: Optional[str] = None,
        messages: Optional[list[dict]] = None,
        temperature: float = 0.7,
    ) -> AsyncGenerator[str, None]:
        """
        Async generator that yields text chunks.

        ASYNC GENERATOR PATTERN:
          async def my_func():
              async for chunk in async_streamer.stream("..."):
                  await websocket.send_text(chunk)
        """
        msgs = messages or [{"role": "user", "content": prompt}]
        kwargs = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": temperature,
            "messages": msgs,
        }
        if system:
            kwargs["system"] = system

        async with self._client.messages.stream(**kwargs) as stream:
            async for chunk in stream.text_stream:
                yield chunk

    async def collect(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.7,
    ) -> StreamResult:
        """Async version of collect — streams internally, returns full result."""
        result = StreamResult(model=self.model)
        chunks = []
        start = time.perf_counter()

        msgs = [{"role": "user", "content": prompt}]
        kwargs = {
            "model": self.model, "max_tokens": self.max_tokens,
            "temperature": temperature, "messages": msgs,
        }
        if system:
            kwargs["system"] = system

        async with self._client.messages.stream(**kwargs) as stream:
            async for chunk in stream.text_stream:
                chunks.append(chunk)
                result.chunks_received += 1

            final = await stream.get_final_message()
            result.text = "".join(chunks)
            result.input_tokens = final.usage.input_tokens
            result.output_tokens = final.usage.output_tokens
            result.stop_reason = final.stop_reason or ""
            result.duration_ms = (time.perf_counter() - start) * 1000

        return result
