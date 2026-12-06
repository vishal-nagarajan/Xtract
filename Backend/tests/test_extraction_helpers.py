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
