"""
core/structured.py — Structured Output Parsing
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

WHY THIS FILE EXISTS:
  LLMs return text. Your app needs typed data objects.
  Bridging this gap — reliably, with retries and fallbacks — is one of
  the most important engineering skills in AI development.

ENGINEER MINDSET:
  "Always validate data at the boundary between systems."
  The LLM is an external system. Treat its output like untrusted API data —
  parse and validate it before letting it touch your business logic.

WHAT THIS TEACHES:
  - Pydantic for runtime type validation (not just type hints)
  - XML-based structured output (more reliable than JSON for LLMs)
  - Retry-on-parse-failure (the LLM can fix its own mistakes)
  - Generic programming with TypeVar (reusable across any model type)
  - The difference between type hints (static) and Pydantic (runtime)
"""

import re
import json
import logging
from typing import TypeVar, Type, Optional, Any
from pydantic import BaseModel, ValidationError, Field, field_validator

logger = logging.getLogger(__name__)

# TypeVar means "any class that inherits from BaseModel"
# This makes our parser generic — works with ANY Pydantic model
T = TypeVar("T", bound=BaseModel)


# ─────────────────────────────────────────────────────────────────────────────
# XML PARSER — Why XML over JSON?
#
# JSON parsing fails on:  {"name": "O'Brien"}  ← apostrophe breaks naive parsing
# JSON parsing fails on:  {"text": "Use "quotes" here"} ← unescaped quotes
# JSON parsing fails on:  trailing commas, missing brackets
#
# XML parsing is more forgiving and LLMs (especially Claude) are
# trained to produce valid XML in structured outputs.
# ─────────────────────────────────────────────────────────────────────────────

def extract_xml_tag(text: str, tag: str, default: Any = None) -> Any:
    """
    Extract content from an XML tag. Handles:
    - Multiline content
    - Nested tags (returns outer content)
    - Missing tags (returns default)
    - Whitespace trimming
    """
    pattern = rf"<{re.escape(tag)}(?:\s[^>]*)?>\s*(.*?)\s*</{re.escape(tag)}>"
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return default


def extract_all_xml_tags(text: str, tag: str) -> list[str]:
    """Extract all occurrences of a repeating tag (for lists)."""
    pattern = rf"<{re.escape(tag)}(?:\s[^>]*)?>\s*(.*?)\s*</{re.escape(tag)}>"
    return [m.strip() for m in re.findall(pattern, text, re.DOTALL | re.IGNORECASE)]


def extract_json_from_text(text: str) -> Optional[dict]:
    """
    Extract JSON from text that may have surrounding prose.

    WHY: LLMs sometimes say "Here is the JSON: {...}" instead of just "{...}".
    We need to find the JSON block even when wrapped in text.
    """
    # Try parsing the whole thing first
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Look for a JSON block in markdown code fences
    fence_pattern = r"```(?:json)?\s*(\{.*?\})\s*```"
    match = re.search(fence_pattern, text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Look for any {...} block
    brace_pattern = r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)?\}"
    for match in re.finditer(brace_pattern, text, re.DOTALL):
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            continue

    return None


# ─────────────────────────────────────────────────────────────────────────────
# STRUCTURED OUTPUT PARSER
# ─────────────────────────────────────────────────────────────────────────────

class ParseError(Exception):
    """Raised when structured output cannot be parsed."""
    pass


class StructuredOutputParser:
    """
    Parse LLM text output into validated Pydantic models.

    STRATEGY:
      1. Ask LLM for XML-structured output (most reliable)
      2. Extract fields from XML tags
      3. Validate with Pydantic (catches type mismatches)
      4. If validation fails, retry with the error message as feedback
      5. If all retries fail, raise ParseError with full context

    WHY THIS IS HARDER THAN IT LOOKS:
      - LLMs hallucinate field names (name vs username)
      - LLMs return strings where you need ints ("42" not 42)
      - LLMs add extra fields that break strict parsers
      - LLMs occasionally return prose instead of structured data
    """

    def __init__(self, llm_client, max_parse_retries: int = 2):
        self.client = llm_client
        self.max_parse_retries = max_parse_retries

    def parse(
        self,
        prompt: str,
        output_model: Type[T],
        system: Optional[str] = None,
        method: str = "xml",  # "xml" | "json"
    ) -> T:
        """
        Get a structured, validated response from the LLM.

        GENERIC RETURN TYPE: The return type is T (whatever model you pass in).
        If you pass SentimentResult, you get back a SentimentResult — fully typed.

        USAGE:
          result = parser.parse(
              "Analyse this text: 'I love Python'",
              SentimentResult,
          )
          print(result.sentiment)  # "positive" — typed, validated
        """
        # Build the prompt with output format instructions
        format_instructions = self._build_format_instructions(output_model, method)
        full_prompt = f"{prompt}\n\n{format_instructions}"

        last_error = None
        raw_response = ""

        for attempt in range(self.max_parse_retries + 1):
            if attempt == 0:
                response_text = self.client.complete(full_prompt, system=system)
            else:
                # Retry with the parse error as feedback
                # ENGINEER TIP: LLMs can fix their own formatting mistakes
                # when shown the error. This is "self-correction via feedback".
                correction_prompt = (
                    f"Your previous response could not be parsed. Error: {last_error}\n\n"
                    f"Previous response:\n{raw_response}\n\n"
                    f"Please provide the response again in the exact format requested:\n"
                    f"{format_instructions}"
                )
                response_text = self.client.complete(correction_prompt, system=system)

            raw_response = response_text

            try:
                if method == "xml":
                    return self._parse_xml(response_text, output_model)
                else:
                    return self._parse_json(response_text, output_model)
            except (ParseError, ValidationError) as e:
                last_error = str(e)
                logger.warning(f"[Parser] Parse attempt {attempt + 1} failed: {e}")

        raise ParseError(
            f"Failed to parse {output_model.__name__} after {self.max_parse_retries + 1} attempts. "
            f"Last error: {last_error}\nLast response: {raw_response[:500]}"
        )

    def _parse_xml(self, text: str, model: Type[T]) -> T:
        """
        Extract fields from XML tags and build a Pydantic model.

        HOW IT WORKS:
          For each field in the Pydantic model, look for an XML tag
          with the same name. Extract the text content. Coerce types.
          Let Pydantic validate the final dict.
        """
        schema = model.model_json_schema()
        properties = schema.get("properties", {})
        data = {}

        for field_name, field_info in properties.items():
            field_type = field_info.get("type", "string")
            raw_value = extract_xml_tag(text, field_name)

            if raw_value is None:
                # Try underscore vs hyphen variants
                alt_name = field_name.replace("_", "-")
                raw_value = extract_xml_tag(text, alt_name)

            if raw_value is not None:
                # Type coercion
                try:
                    if field_type == "integer":
                        # Extract the first number from the string
                        num_match = re.search(r"-?\d+", raw_value)
                        data[field_name] = int(num_match.group()) if num_match else 0
                    elif field_type == "number":
                        num_match = re.search(r"-?\d+\.?\d*", raw_value)
                        data[field_name] = float(num_match.group()) if num_match else 0.0
                    elif field_type == "boolean":
                        data[field_name] = raw_value.lower() in ("true", "yes", "1")
                    elif field_type == "array":
                        # Try to parse as JSON array, fallback to comma-split
                        try:
                            data[field_name] = json.loads(raw_value)
                        except json.JSONDecodeError:
                            data[field_name] = [x.strip() for x in raw_value.split(",") if x.strip()]
                    else:
                        data[field_name] = raw_value
                except (ValueError, TypeError) as e:
                    logger.debug(f"[Parser] Type coercion failed for {field_name}: {e}")
                    data[field_name] = raw_value

        try:
            return model(**data)
        except ValidationError as e:
            raise ParseError(f"Pydantic validation failed: {e}") from e

    def _parse_json(self, text: str, model: Type[T]) -> T:
        data = extract_json_from_text(text)
        if data is None:
            raise ParseError("No valid JSON found in response")
        try:
            return model(**data)
        except ValidationError as e:
            raise ParseError(f"Pydantic validation failed: {e}") from e

    def _build_format_instructions(self, model: Type[T], method: str) -> str:
        """Build format instructions from the Pydantic model schema."""
        schema = model.model_json_schema()
        properties = schema.get("properties", {})
        required = schema.get("required", [])

        if method == "xml":
            def _get_placeholder(fi):
                return fi.get("description") or ("[" + fi.get("type", "string") + "]")
            fields = "\n".join(
                "  <" + name + ">" + _get_placeholder(fi) + "</" + name + ">"
                for name, fi in properties.items()
            )
            return (
                f"Respond ONLY in this exact XML format — no other text before or after:\n\n"
                f"<{model.__name__.lower()}>\n{fields}\n</{model.__name__.lower()}>"
            )
        else:
            example = {
                name: field.get("description", f"[{field.get('type', 'string')}]")
                for name, field in properties.items()
            }
            return (
                f"Respond ONLY with a valid JSON object — no prose, no markdown fences:\n\n"
                f"{json.dumps(example, indent=2)}"
            )


# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE PYDANTIC MODELS — Ready-to-use output schemas
# ─────────────────────────────────────────────────────────────────────────────

class SentimentResult(BaseModel):
    sentiment: str = Field(description="positive|negative|neutral|mixed")
    confidence: float = Field(description="0.0 to 1.0")
    key_phrases: list[str] = Field(default_factory=list, description="phrases driving the sentiment")
    summary: str = Field(description="one sentence explanation")

    @field_validator("sentiment")
    @classmethod
    def validate_sentiment(cls, v):
        valid = {"positive", "negative", "neutral", "mixed"}
        if v.lower() not in valid:
            raise ValueError(f"sentiment must be one of {valid}")
        return v.lower()

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v):
        return max(0.0, min(1.0, float(v)))


class EntityExtraction(BaseModel):
    people: list[str] = Field(default_factory=list, description="person names mentioned")
    organizations: list[str] = Field(default_factory=list, description="company/org names")
    locations: list[str] = Field(default_factory=list, description="places mentioned")
    dates: list[str] = Field(default_factory=list, description="dates or time references")
    topics: list[str] = Field(default_factory=list, description="main topics discussed")


class ContentClassification(BaseModel):
    category: str = Field(description="primary category of the content")
    subcategory: str = Field(default="", description="more specific subcategory")
    language: str = Field(default="english", description="detected language")
    is_safe: bool = Field(default=True, description="true if content is safe for all audiences")
    quality_score: int = Field(default=5, description="1-10 quality score")
    tags: list[str] = Field(default_factory=list, description="relevant tags")


# Fix forward references for validators
SentimentResult.model_rebuild()
EntityExtraction.model_rebuild()
ContentClassification.model_rebuild()
