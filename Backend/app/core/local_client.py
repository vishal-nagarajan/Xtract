"""Local model extraction client (AI_PROVIDER=local) — same public API as
claude_client / gemini_client, talking to any OpenAI-compatible server
(built and tested against llama.cpp `llama-server` with a vision projector).

How the cloud features map onto a local vision model:
  * PDF input      → each page is rendered to PNG (LOCAL_PDF_DPI); for digital
                     PDFs the embedded text layer is sent alongside, so exact
                     characters/numbers don't depend on OCR.
  * Structured JSON→ `response_format: json_schema`; llama.cpp compiles the
                     schema to a grammar, so output is valid JSON of the right
                     shape by construction (no "schema too complex" fallback).
  * Thinking       → chat-template `enable_thinking`; reasoning is returned
                     separately and never parsed as the answer.
  * Observability  → usage is mapped onto the Gemini-style usage_metadata
                     shape that observability.usage_from_response already reads.

One GPU serves one request at a time: calls are serialised here, so the
batch processor's semaphore can stay at any value.
"""
import asyncio
import base64
import io
import json
import re
import logging
import time
from types import SimpleNamespace
from typing import Optional

import httpx
import pydantic

from app.config import settings
from app.core.gemini_client import (  # noqa: F401  (re-exported via ai_client)
    _FIELD_GENERATION_SYSTEM_PROMPT,
    _parse_json,
    _strip_fences,
    _strip_schema_keys,
    build_extraction_model,
    build_extraction_prompt,
    get_mime_type,
    split_pdf_pages,
)
from app.core.observability import record_llm_call
from app.core.thinking import thinking_limits

logger = logging.getLogger(__name__)

_MODEL_UNAVAILABLE = "Model unavailable:"
_lock: Optional[asyncio.Lock] = None
_client: Optional[httpx.AsyncClient] = None

_SCALAR_TYPES = ["string", "number", "date", "currency", "boolean"]
_FIELD_LIST_SCHEMA = {
    "type": "array",
    "minItems": 1,
    "items": {
        "type": "object",
        "properties": {
            "field_key": {"type": "string"},
            "display_label": {"type": "string"},
            "field_type": {"type": "string", "enum": _SCALAR_TYPES + ["enum", "table"]},
            "description": {"type": "string"},
            "example_value": {"type": ["string", "null"]},
            "table_columns": {
                "anyOf": [
                    {"type": "null"},
                    {"type": "array", "items": {
                        "type": "object",
                        "properties": {"key": {"type": "string"}, "type": {"type": "string", "enum": _SCALAR_TYPES}},
                        "required": ["key", "type"],
                    }},
                ]
            },
        },
        "required": ["field_key", "display_label", "field_type", "description", "example_value", "table_columns"],
    },
}


# ── Compact grammar ────────────────────────────────────────────────────────
# llama.cpp's own schema→grammar allows newlines and indentation between
# tokens; some models then spend thousands of tokens on blank space (measured:
# the same answer took 1,072 tokens in one run and 3,023 in the next). This
# grammar allows only single-line JSON (one space after ':' and ',', the form
# models are trained on; no spaces at all made one model put commas inside
# values), emits keys in schema order,
# and caps string length, so the answer is minified and cannot loop.
_GBNF_BASE = r'''
string ::= "\"" char{0,400} "\""
char ::= [^"\\\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
number ::= "-"? ([0-9] | [1-9] [0-9]{0,15}) ("." [0-9]{1,16})? ([eE] [-+]? [0-9]{1,8})?
integer ::= "-"? ([0-9] | [1-9] [0-9]{0,15})
boolean ::= "true" | "false"
null ::= "null"
'''


def _schema_to_compact_gbnf(schema: dict) -> str:
    defs = schema.get("$defs", {})
    rules: dict[str, str] = {}

    def resolve(node: dict) -> dict:
        while "$ref" in node:
            node = defs[node["$ref"].split("/")[-1]]
        return node

    def value_rule(node: dict, name: str) -> str:
        node = resolve(node)
        if "anyOf" in node:
            return "(" + " | ".join(value_rule(n, f"{name}-{i}") for i, n in enumerate(node["anyOf"])) + ")"
        t = node.get("type")
        if isinstance(t, list):
            return "(" + " | ".join(value_rule({**node, "type": x}, f"{name}-{x}") for x in t) + ")"
        if "enum" in node:
            return "(" + " | ".join(json.dumps(json.dumps(v)) for v in node["enum"]) + ")"
        if t == "object":
            props = node.get("properties", {})
            if not props:
                return '"{}"'
            parts = []
            for i, (k, v) in enumerate(props.items()):
                lit = json.dumps((", " if i else "") + json.dumps(k) + ": ")
                parts.append(f"{lit} {value_rule(v, name + '-' + re.sub('[^a-zA-Z0-9]', '', k))}")
            rules[name] = '"{" ' + " ".join(parts) + ' "}"'
            return name
        if t == "array":
            item = value_rule(node.get("items", {}), name + "-item")
            rules[name] = f'"[" ({item} (", " {item})*)? "]"'
            return name
        return {"string": "string", "number": "number", "integer": "integer",
                "boolean": "boolean", "null": "null"}.get(t, "string")

    root = value_rule(schema, "root")
    if root != "root":
        rules["root"] = root
    return "\n".join(f"{k} ::= {v}" for k, v in rules.items()) + _GBNF_BASE


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            base_url=settings.LOCAL_LLM_URL.rstrip("/"),
            timeout=httpx.Timeout(float(settings.GEMINI_TIMEOUT_SECONDS), connect=5.0),
        )
    return _client


def _get_lock() -> asyncio.Lock:
    global _lock
    if _lock is None:
        _lock = asyncio.Lock()
    return _lock


def _thinking_enabled(thinking_budget: Optional[int]) -> bool:
    if thinking_budget is None or thinking_limits(settings.LOCAL_MODEL) is None:
        return False
    return thinking_budget != 0


def _usage_shim(body: dict) -> SimpleNamespace:
    """llama.cpp OpenAI usage → the usage_metadata shape observability reads."""
    u = body.get("usage") or {}
    cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return SimpleNamespace(usage_metadata=SimpleNamespace(
        prompt_token_count=int(u.get("prompt_tokens") or 0),
        candidates_token_count=int(u.get("completion_tokens") or 0),
        thoughts_token_count=0,  # llama.cpp counts reasoning inside completion_tokens
        cached_content_token_count=cached,
        total_token_count=int(u.get("total_tokens") or 0),
    ))


async def _chat(*, system: str, user_content: list, schema: dict, schema_name: str,
                max_tokens: int, temperature: float, thinking: bool,
                attempt: int, input_mode: str) -> tuple[str, dict]:
    """One /chat/completions call, serialised and logged to llm_calls.
    Returns (answer_text, raw_body). Connection failures raise RuntimeError
    with the model-unavailable prefix so the batch processor logs them once."""
    payload = {
        "model": settings.LOCAL_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        **({"grammar": _schema_to_compact_gbnf(schema)} if settings.LOCAL_COMPACT_JSON else
           {"response_format": {"type": "json_schema",
                                "json_schema": {"name": schema_name, "schema": schema, "strict": True}}}),
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    t0 = time.monotonic()
    budget = -1 if thinking else 0
    try:
        async with _get_lock():
            t0 = time.monotonic()  # exclude queueing behind other pages
            res = await _get_client().post("/chat/completions", json=payload)
        if res.status_code >= 400:
            raise RuntimeError(f"local LLM HTTP {res.status_code}: {res.text[:500]}")
        body = res.json()
    except httpx.ConnectError as e:
        err = RuntimeError(f"{_MODEL_UNAVAILABLE} no local LLM server at {settings.LOCAL_LLM_URL} — start it first")
        record_llm_call(model=settings.LOCAL_MODEL, latency_ms=(time.monotonic() - t0) * 1000, status="error",
                        error=err, attempt=attempt, input_mode=input_mode, thinking_budget=budget)
        raise err from e
    except Exception as e:
        record_llm_call(model=settings.LOCAL_MODEL, latency_ms=(time.monotonic() - t0) * 1000, status="error",
                        error=e, attempt=attempt, input_mode=input_mode, thinking_budget=budget)
        raise
    record_llm_call(model=settings.LOCAL_MODEL, latency_ms=(time.monotonic() - t0) * 1000, status="success",
                    response=_usage_shim(body), attempt=attempt, input_mode=input_mode, thinking_budget=budget)

    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    t = body.get("timings") or {}
    logger.info(
        f"local LLM: {input_mode} prompt={t.get('prompt_n')} tok @ {t.get('prompt_per_second', 0):.0f} t/s, "
        f"gen={t.get('predicted_n')} tok @ {t.get('predicted_per_second', 0):.1f} t/s, "
        f"finish={choice.get('finish_reason')}, reasoning={len(msg.get('reasoning_content') or '')} chars"
    )
    if choice.get("finish_reason") == "length":
        logger.warning("local LLM: response truncated at max_tokens")
    return msg.get("content") or "", body


def _png_data_url(data: bytes) -> str:
    return "data:image/png;base64," + base64.standard_b64encode(data).decode()


def _render_page(file_bytes: bytes) -> tuple[bytes, str]:
    """Single-page PDF → (PNG bytes, embedded text layer or '')."""
    import fitz  # pymupdf
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        page = doc[0]
        zoom = settings.LOCAL_PDF_DPI / 72
        png = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).tobytes("png")
        text = page.get_text("text").strip() if settings.LOCAL_PDF_TEXT_LAYER else ""
    return png, text


def _image_to_png(data: bytes, mime_type: str) -> bytes:
    """Any supported image → PNG, with EXIF orientation applied."""
    from PIL import Image, ImageOps
    if mime_type == "image/heic":
        try:
            import pillow_heif  # optional
            pillow_heif.register_heif_opener()
        except ImportError:
            pass
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


# ── Orientation ────────────────────────────────────────────────────────────
# Phone photos of documents arrive sideways or upside down; the model reads
# rotated text markedly worse (measured: GSTIN/PAN/PO wrong sideways, exact
# upright). The photo's shape halves the question: a portrait photo of a page
# is upright or upside down, a landscape one is turned left or right. So one
# two-way question on a small thumbnail replaces a four-way vote over 2–4 calls
# (measured: an open four-way question confused 180° with 90° on one scan).
_ROTATE_CCW = {"top": 0, "left": 270, "bottom": 180, "right": 90}  # degrees CCW that bring the page upright
_ORIENT_PROMPT = ("This is a photo or scan of a document page. Which edge of the image is the TOP of the document "
                  "page (where the letterhead, company name or title is printed)? Answer with that image edge.")
_orientation_cache: dict[str, int] = {}


def _thumb_jpeg(png: bytes) -> tuple[bytes, bool]:
    from PIL import Image
    im = Image.open(io.BytesIO(png)).convert("RGB")
    landscape = im.width > im.height
    im.thumbnail((640, 640))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return buf.getvalue(), landscape


def _rotate_png(png: bytes, degrees_ccw: int) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.open(io.BytesIO(png)).rotate(degrees_ccw, expand=True).save(buf, "PNG")
    return buf.getvalue()


async def _upright_rotation(png: bytes) -> int:
    """Degrees CCW to rotate the page upright (0 if unsure)."""
    import hashlib
    key = hashlib.sha1(png).hexdigest()
    if key in _orientation_cache:
        return _orientation_cache[key]
    jpeg, landscape = await asyncio.to_thread(_thumb_jpeg, png)
    choices = ["left", "right"] if landscape else ["top", "bottom"]
    schema = {"type": "object", "required": ["document_top_edge"],
              "properties": {"document_top_edge": {"type": "string", "enum": choices}}}
    raw, _ = await _chat(
        system="You inspect document images.",
        user_content=[{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.standard_b64encode(jpeg).decode()}},
                      {"type": "text", "text": _ORIENT_PROMPT + f" ({' or '.join(choices)})"}],
        schema=schema, schema_name="orientation", max_tokens=32, temperature=0.0,
        thinking=False, attempt=1, input_mode="orientation",
    )
    try:
        edge = json.loads(raw)["document_top_edge"]
    except (json.JSONDecodeError, KeyError, TypeError):
        edge = "top"
    rotation = _ROTATE_CCW.get(edge, 0)
    logger.info(f"orientation: {'landscape' if landscape else 'portrait'} photo → page top at {edge!r}, rotate {rotation}° CCW")
    _orientation_cache[key] = rotation
    return rotation


async def generate_fields(prompt: str, project_context: Optional[str] = None) -> list[dict]:
    """Text-only call proposing a field list; the array shape is grammar-enforced."""
    full_prompt = ""
    if project_context:
        full_prompt += f"=== PROJECT CONTEXT ===\n{project_context}\n"
    full_prompt += f"\n=== REQUEST ===\n{prompt}\n"

    raw_text, _ = await _chat(
        system=_FIELD_GENERATION_SYSTEM_PROMPT.strip(),
        user_content=[{"type": "text", "text": full_prompt}],
        schema=_FIELD_LIST_SCHEMA, schema_name="field_list",
        max_tokens=8192, temperature=0.2, thinking=False, attempt=1, input_mode="text",
    )
    try:
        parsed = json.loads(_strip_fences(raw_text))
    except json.JSONDecodeError:
        parsed = None
    if not isinstance(parsed, list):
        raise RuntimeError(f"generate_fields: model did not return a JSON array — got: {raw_text[:200]!r}")

    filtered = []
    for f in parsed:
        if isinstance(f, dict) and f.get("field_key") == "confidence_score":
            logger.warning("generate_fields: dropped model-suggested 'confidence_score' field (reserved)")
            continue
        if isinstance(f, dict) and f.get("field_type") != "table":
            f["table_columns"] = None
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
    """One page/image against a blueprint-derived model. Returns the validated
    dict (incl. confidence_score) or None on soft failure."""
    if mime_type == "application/pdf":
        png, text_layer = await asyncio.to_thread(_render_page, file_bytes)
        input_mode = "pdf_render+text" if text_layer else "pdf_render"
    else:
        png, text_layer = await asyncio.to_thread(_image_to_png, file_bytes, mime_type), ""
        input_mode = "image_direct"

    if not text_layer and settings.LOCAL_AUTO_ORIENT:  # photos and scanned pages; digital PDFs are upright
        rotation = await _upright_rotation(png)
        if rotation:
            png = await asyncio.to_thread(_rotate_png, png, rotation)
            input_mode += f"+rot{rotation}"

    schema = _strip_schema_keys(model_cls.model_json_schema())
    # Grammar-enforced output only emits required keys reliably; confidence is always wanted.
    if "confidence_score" in schema.get("properties", {}) and "confidence_score" not in schema.get("required", []):
        schema["required"] = [*schema.get("required", []), "confidence_score"]
    thinking = _thinking_enabled(thinking_budget)

    text = f"Filename (context only, do not use to guess fields): {filename}"
    if text_layer:
        text += (
            "\n\n=== EMBEDDED PDF TEXT (exact characters from the file; prefer it for spelling, "
            "numbers and IDs, and use the image for layout and table structure) ===\n" + text_layer
        )
    text += "\n\nReturn the JSON object for this page."

    for attempt in range(1, settings.MAX_RETRIES + 1):
        user_content = [
            {"type": "image_url", "image_url": {"url": _png_data_url(png)}},
            {"type": "text", "text": text},
        ]
        try:
            raw_text, _ = await _chat(
                system=prompt_text, user_content=user_content, schema=schema, schema_name="extraction",
                max_tokens=16384, temperature=0.1, thinking=thinking, attempt=attempt, input_mode=input_mode,
            )
        except RuntimeError as e:
            if str(e).startswith(_MODEL_UNAVAILABLE):
                raise
            logger.error(f"[{filename}] attempt {attempt} error: {e}")
            await asyncio.sleep(2)
            continue
        except httpx.TimeoutException:
            logger.warning(f"[{filename}] attempt {attempt} timed out after {settings.GEMINI_TIMEOUT_SECONDS}s")
            continue
        except httpx.HTTPError as e:  # dropped connection, server restart mid-request
            logger.error(f"[{filename}] attempt {attempt} transport error: {e!r}")
            await asyncio.sleep(5)
            continue

        parsed = _parse_json(raw_text)
        if parsed is None:
            logger.warning(f"[{filename}] attempt {attempt}: JSON parse failed ({len(raw_text)} chars)")
            continue
        try:
            result = model_cls(**parsed)
            logger.info(f"[{filename}] Extraction OK — confidence={result.confidence_score}")
            return result.model_dump()
        except pydantic.ValidationError as ve:
            logger.warning(f"[{filename}] attempt {attempt}: schema mismatch: {ve}")

    logger.error(f"[{filename}] All {settings.MAX_RETRIES} attempts failed")
    return None
