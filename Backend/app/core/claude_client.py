"""Claude (Anthropic) extraction client — same public API as gemini_client.

Shared, provider-neutral helpers (pydantic model/prompt building, PDF
splitting, JSON parsing, MIME types) are reused from gemini_client.
"""
import asyncio
import base64
import io
import json
import logging
import time
from typing import Optional

import anthropic
import pydantic

from app.config import settings
from app.core.gemini_client import (  # noqa: F401  (re-exported via ai_client)
    _FIELD_GENERATION_SYSTEM_PROMPT,
    _count_pdf_pages,
    _parse_json,
    _pdf_to_page_images,
    _strip_fences,
    _strip_schema_keys,
    apply_exif_orientation,
    build_extraction_model,
    build_extraction_prompt,
    get_mime_type,
    split_pdf_pages,
)
from app.core.observability import record_llm_call
from app.core.thinking import default_thinking_budget, thinking_limits

logger = logging.getLogger(__name__)

_client: Optional[anthropic.AsyncAnthropic] = None


def _get_client() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        if not settings.ANTHROPIC_API_KEY:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        _client = anthropic.AsyncAnthropic(
            api_key=settings.ANTHROPIC_API_KEY,
            timeout=float(settings.GEMINI_TIMEOUT_SECONDS),
            max_retries=settings.MAX_RETRIES,
        )
    return _client


def _strict_schema(node):
    """Structured outputs require additionalProperties:false on every object."""
    node = _strip_schema_keys(node)

    def walk(n):
        if isinstance(n, dict):
            out = {k: walk(v) for k, v in n.items()}
            # Optional[X] → anyOf [X, null]; many unions trip "Schema is too complex".
            # Collapse simple scalars to a type array, and drop the null branch on
            # complex ones is unsafe, so only handle {type: T} | null here.
            any_of = out.get("anyOf")
            if isinstance(any_of, list) and len(any_of) == 2:
                non_null = [x for x in any_of if x.get("type") != "null"]
                if len(non_null) == 1 and isinstance(non_null[0].get("type"), str):
                    out.pop("anyOf")
                    out.update({**non_null[0], "type": [non_null[0]["type"], "null"]})
            if out.get("type") == "object" or "properties" in out:
                out["additionalProperties"] = False
            return out
        if isinstance(n, list):
            return [walk(i) for i in n]
        return n

    return walk(node)


# Structured outputs reject (or stall on) schemas with many optional fields.
# Schemas above this many properties go straight to prompt-only JSON, and any
# schema the API rejects is remembered so later pages skip the failing call.
_MAX_STRUCTURED_PROPS = 12
_STRUCTURED_TIMEOUT_S = 30.0
_too_complex: set = set()


def _count_props(node) -> int:
    if isinstance(node, dict):
        n = len(node["properties"]) if isinstance(node.get("properties"), dict) else 0
        return n + sum(_count_props(v) for v in node.values())
    if isinstance(node, list):
        return sum(_count_props(i) for i in node)
    return 0


def _thinking_params(thinking_budget: Optional[int]) -> dict:
    """Haiku 5.5: adaptive thinking on (budget -1), disabled at low effort when off.
    None = leave model defaults."""
    if thinking_budget is None or thinking_limits(settings.active_model) is None:
        return {}
    if thinking_budget == 0:
        return {"thinking": {"type": "disabled"}, "effort": "low"}
    return {"thinking": {"type": "adaptive"}, "effort": "medium"}


def _image_block(data: bytes, mime_type: str) -> dict:
    data, mime_type = apply_exif_orientation(data, mime_type)
    if mime_type == "image/heic":  # not supported by Claude — convert to JPEG
        from PIL import Image
        buf = io.BytesIO()
        Image.open(io.BytesIO(data)).convert("RGB").save(buf, "JPEG")
        data, mime_type = buf.getvalue(), "image/jpeg"
    return {"type": "image", "source": {
        "type": "base64", "media_type": mime_type, "data": base64.standard_b64encode(data).decode()}}


def _pdf_block(data: bytes) -> dict:
    return {"type": "document", "source": {
        "type": "base64", "media_type": "application/pdf", "data": base64.standard_b64encode(data).decode()}}


async def _generate(*, system, content, max_tokens, schema=None, thinking_budget=None,
                    attempt: int = 1, input_mode: Optional[str] = None, timeout: Optional[float] = None,
                    cache_system: bool = False):
    """messages.create, timed and logged to llm_calls. Exceptions re-raised unchanged.
    cache_system marks the system prompt cacheable: every page of a job sends the
    same blueprint prompt, so pages after the first read it from cache (10% price)."""
    model = settings.active_model
    if cache_system:
        system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    extra = _thinking_params(thinking_budget)
    output_config: dict = {}
    if schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": schema}
    if "effort" in extra:
        output_config["effort"] = extra.pop("effort")
    kwargs: dict = dict(
        model=model, max_tokens=max_tokens, system=system,
        messages=[{"role": "user", "content": content}], **extra,
    )
    if output_config:
        kwargs["output_config"] = output_config

    budget = thinking_budget if extra else default_thinking_budget(model)
    t0 = time.monotonic()
    try:
        c = _get_client()
        if timeout is not None:
            c = c.with_options(timeout=timeout, max_retries=0)
        response = await c.messages.create(**kwargs)
    except Exception as e:
        record_llm_call(
            model=model, latency_ms=(time.monotonic() - t0) * 1000, status="error",
            error=e, attempt=attempt, input_mode=input_mode, thinking_budget=budget,
        )
        raise
    record_llm_call(
        model=model, latency_ms=(time.monotonic() - t0) * 1000, status="success",
        response=response, attempt=attempt, input_mode=input_mode, thinking_budget=budget,
    )
    return response


def _text(response) -> str:
    return "".join(b.text for b in response.content if getattr(b, "type", None) == "text")


async def generate_fields(prompt: str, project_context: Optional[str] = None) -> list[dict]:
    """Text-only Claude call proposing a field list for a blueprint."""
    full_prompt = ""
    if project_context:
        full_prompt += f"=== PROJECT CONTEXT ===\n{project_context}\n"
    full_prompt += f"\n=== REQUEST ===\n{prompt}\n"

    response = await _generate(
        system=_FIELD_GENERATION_SYSTEM_PROMPT,
        content=[{"type": "text", "text": full_prompt}],
        max_tokens=8192, input_mode="text",
    )
    raw_text = _text(response)
    parsed = None
    try:
        parsed = json.loads(_strip_fences(raw_text))
    except json.JSONDecodeError:
        start, end = raw_text.find("["), raw_text.rfind("]")
        if start != -1 and end > start:
            try:
                parsed = json.loads(raw_text[start:end + 1])
            except json.JSONDecodeError:
                pass
    if not isinstance(parsed, list):
        raise RuntimeError(f"generate_fields: model did not return a JSON array — got: {raw_text[:200]!r}")

    filtered = []
    for f in parsed:
        if isinstance(f, dict) and f.get("field_key") == "confidence_score":
            logger.warning("generate_fields: dropped model-suggested 'confidence_score' field (reserved)")
            continue
        filtered.append(f)
    return filtered


async def extract_with_blueprint(
    file_bytes: bytes,
    filename: str,
    mime_type: str,
    model_cls: type,
    prompt_text: str,
    thinking_budget: Optional[int] = None,
) -> Optional[dict]:
    """Run one page/file through Claude against a blueprint-derived model.
    Returns the extracted dict (incl. confidence_score) or None on soft failure.
    prompt_text goes in `system`; only the page + filename go in the user turn."""
    is_pdf = mime_type == "application/pdf"
    if is_pdf:
        try:
            page_count = await asyncio.to_thread(_count_pdf_pages, file_bytes)
            logger.info(f"[{filename}] PDF — {page_count} page(s), {len(file_bytes) / 1024:.1f} KB")
        except Exception as e:
            logger.warning(f"[{filename}] Could not count PDF pages: {e}")

    schema = _strict_schema(model_cls.model_json_schema())
    strict_suffix = "\nIMPORTANT: Return ONLY the raw JSON object. No markdown. No explanation."
    attempt = 0
    schema_key = json.dumps(schema, sort_keys=True)
    use_schema = schema_key not in _too_complex and _count_props(schema) <= _MAX_STRUCTURED_PROPS

    def system_for(structured: bool) -> str:
        # Without structured outputs the schema goes in the system prompt, not the
        # page's message: it is the same for every page, so it is cached along with
        # the blueprint prompt instead of being resent after each image. Compact
        # separators drop the whitespace tokens.
        if structured:
            return prompt_text
        return (prompt_text + "\n\nReturn ONLY a JSON object matching this JSON Schema "
                "(null for missing values), on a single line with no indentation:\n"
                + json.dumps(schema, separators=(",", ":")))

    while True:
        try:
            text = f"Filename (context only, do not use to guess fields): {filename}"
            if attempt > 0:
                text += strict_suffix
            if is_pdf:
                doc = _pdf_block(file_bytes)
                input_mode = "native_pdf"
            else:
                doc = await asyncio.to_thread(_image_block, file_bytes, mime_type)
                input_mode = "image_direct"
            content = [doc, {"type": "text", "text": text}]

            logger.info(f"[{filename}] Attempt {attempt + 1}/{settings.MAX_RETRIES} | mode={input_mode}")
            response = await _generate(
                system=system_for(use_schema), cache_system=True,
                content=content, max_tokens=16384, schema=schema if use_schema else None,
                timeout=_STRUCTURED_TIMEOUT_S if use_schema else None,
                thinking_budget=thinking_budget, attempt=attempt + 1, input_mode=input_mode,
            )

            if response.stop_reason == "refusal":
                logger.error(f"[{filename}] Claude refused the request")
                return None
            if response.stop_reason == "max_tokens":
                logger.warning(f"[{filename}] response truncated at max_tokens")

            raw_text = _text(response)
            parsed = _parse_json(raw_text)
            if parsed is not None:
                try:
                    result = model_cls(**parsed)
                    logger.info(f"[{filename}] Extraction OK — confidence={result.confidence_score}")
                    return result.model_dump()
                except pydantic.ValidationError as ve:
                    logger.warning(f"[{filename}] schema mismatch: {ve}")
            else:
                logger.warning(f"[{filename}] JSON parse failed ({len(raw_text)} chars)")

            attempt += 1
            if attempt >= settings.MAX_RETRIES:
                break

        except anthropic.NotFoundError as e:
            raise RuntimeError(f"Model unavailable: {settings.active_model} — check CLAUDE_MODEL env var") from e
        except anthropic.AuthenticationError as e:
            raise RuntimeError("Anthropic authentication failed — check ANTHROPIC_API_KEY") from e
        except anthropic.RateLimitError as e:
            # SDK already retried with backoff
            raise RuntimeError("Rate limit exceeded — Claude API returned 429 after retries") from e
        except anthropic.BadRequestError as e:
            if use_schema and "too complex" in str(e).lower():
                logger.warning(f"[{filename}] schema too complex for structured outputs; using prompt-only JSON")
                use_schema = False
                _too_complex.add(schema_key)
                continue
            logger.error(f"[{filename}] Bad request: {e}")
            return None
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
            if use_schema and isinstance(e, anthropic.APITimeoutError):
                logger.warning(f"[{filename}] structured-output call timed out; using prompt-only JSON")
                use_schema = False
                _too_complex.add(schema_key)
                continue
            attempt += 1
            logger.error(f"[{filename}] Attempt {attempt} error: {e}")
            if attempt >= settings.MAX_RETRIES:
                break
            await asyncio.sleep(5)

    logger.error(f"[{filename}] All {settings.MAX_RETRIES} attempts failed")
    return None
