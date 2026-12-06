"""
Provider-neutral extraction helpers: the schema sent to the model, and
phone-photo EXIF orientation.
"""
import io
from types import SimpleNamespace

from PIL import Image

from app.core.gemini_client import apply_exif_orientation, build_extraction_model


def _field(key, ftype="string"):
    return SimpleNamespace(field_key=key, field_type=ftype, table_columns=None)


def test_confidence_score_is_required_in_schema_but_defaults_on_validation():
    model = build_extraction_model("bp-1", [_field("invoice_number"), _field("total", "currency")])

    schema = model.model_json_schema()
    assert "confidence_score" in schema["required"]
    assert "invoice_number" not in schema.get("required", [])  # blueprint fields stay optional
    # A response that omits it still validates (soft-fail behaviour unchanged).
    assert model(invoice_number="A1").confidence_score == 0.0


def _jpeg(size, orientation=None):
    im = Image.new("RGB", size, "white")
    im.paste((0, 0, 0), (0, 0, 10, 10))  # mark the top-left corner
    buf = io.BytesIO()
    if orientation is None:
        im.save(buf, "JPEG")
    else:
        exif = Image.Exif()
        exif[0x0112] = orientation
        im.save(buf, "JPEG", exif=exif.tobytes())
    return buf.getvalue()


def test_exif_rotation_is_baked_into_pixels():
    data = _jpeg((40, 20), orientation=6)  # stored landscape, "rotate 90° CW to view"

    out, mime = apply_exif_orientation(data, "image/jpeg")

    assert mime == "image/jpeg"
    assert Image.open(io.BytesIO(out)).size == (20, 40)  # now portrait


def test_image_without_rotation_flag_is_untouched():
    data = _jpeg((40, 20))
    assert apply_exif_orientation(data, "image/jpeg") == (data, "image/jpeg")


def test_unreadable_image_is_passed_through():
    assert apply_exif_orientation(b"not an image", "image/jpeg") == (b"not an image", "image/jpeg")


# ── Claude request shape: cached blueprint prompt, schema out of the per-page message ──

import json

import app.core.claude_client as claude_client


class _FakeMessages:
    def __init__(self):
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text='{"invoice_number":"A1","confidence_score":0.9}')],
            usage=None,
        )


def _fake_client(monkeypatch):
    messages = _FakeMessages()
    client = SimpleNamespace(messages=messages, with_options=lambda **k: client)
    monkeypatch.setattr(claude_client, "_get_client", lambda: client)
    monkeypatch.setattr(claude_client, "record_llm_call", lambda **k: None)
    return messages


async def _extract(n_fields, monkeypatch):
    messages = _fake_client(monkeypatch)
    fields = [_field("invoice_number")] + [_field(f"f{i}") for i in range(n_fields - 1)]
    model = build_extraction_model(f"bp-{n_fields}", fields)
    out = await claude_client.extract_with_blueprint(
        _jpeg((40, 20)), "page.jpg", "image/jpeg", model, "BLUEPRINT PROMPT")
    assert out["invoice_number"] == "A1"
    return messages.calls[0]


async def test_claude_caches_blueprint_prompt(monkeypatch):
    call = await _extract(3, monkeypatch)  # small schema → structured outputs
    assert call["system"] == [{"type": "text", "text": "BLUEPRINT PROMPT", "cache_control": {"type": "ephemeral"}}]
    assert "output_config" in call


async def test_claude_large_schema_goes_compact_into_cached_system(monkeypatch):
    call = await _extract(30, monkeypatch)  # > _MAX_STRUCTURED_PROPS → prompt-only JSON
    system = call["system"][0]
    assert system["cache_control"] == {"type": "ephemeral"}
    assert system["text"].startswith("BLUEPRINT PROMPT")
    assert '"properties":{' in system["text"]  # compact separators
    page_text = call["messages"][0]["content"][-1]["text"]
    assert "properties" not in page_text  # schema no longer resent after each image
