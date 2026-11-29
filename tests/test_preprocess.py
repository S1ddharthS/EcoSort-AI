"""Tests for the image preprocessing shared by the app and training."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from ml.preprocess import (
    ImageValidationError,
    build_tta_views,
    inspect_image_bytes,
    load_rgb,
    make_preview_jpeg,
    normalise_rgb,
    preprocess_image,
    resize_rgb,
)


def test_inspect_accepts_jpeg_png_and_webp(jpeg_bytes, png_bytes, webp_bytes):
    assert inspect_image_bytes(jpeg_bytes) == "JPEG"
    assert inspect_image_bytes(png_bytes) == "PNG"
    assert inspect_image_bytes(webp_bytes) == "WEBP"


def test_inspect_rejects_empty_bytes():
    with pytest.raises(ImageValidationError, match="empty"):
        inspect_image_bytes(b"")


def test_inspect_rejects_non_image_bytes():
    with pytest.raises(ImageValidationError, match="supported image"):
        inspect_image_bytes(b"this is not an image, just plain text")


def test_inspect_rejects_gif():
    buffer = io.BytesIO()
    Image.new("P", (64, 64)).save(buffer, format="GIF")
    with pytest.raises(ImageValidationError, match="type isn't supported"):
        inspect_image_bytes(buffer.getvalue())


def test_inspect_rejects_tiny_images():
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), "red").save(buffer, format="JPEG")
    with pytest.raises(ImageValidationError, match="too small"):
        inspect_image_bytes(buffer.getvalue())


def test_inspect_enforces_byte_limit(jpeg_bytes):
    with pytest.raises(ImageValidationError, match="larger than 5 MB"):
        inspect_image_bytes(jpeg_bytes, max_bytes=10)


def test_inspect_enforces_pixel_limit():
    buffer = io.BytesIO()
    Image.new("RGB", (300, 300), "green").save(buffer, format="PNG")
    with pytest.raises(ImageValidationError, match="too many pixels"):
        inspect_image_bytes(buffer.getvalue(), max_pixels=10_000)


def test_load_rgb_converts_bgr_to_rgb(png_bytes):
    # OpenCV stores colour images as BGR. A pure-red PNG must still arrive as
    # red in the RGB array the model receives.
    rgb = load_rgb(png_bytes)
    assert rgb.shape == (64, 64, 3)
    assert int(rgb[0, 0, 0]) == 20
    assert int(rgb[0, 0, 1]) == 90
    assert int(rgb[0, 0, 2]) == 60


def test_preprocess_image_has_expected_shape_and_range(jpeg_bytes):
    image = preprocess_image(jpeg_bytes)
    assert image.shape == (224, 224, 3)
    assert image.dtype == np.float32
    assert float(image.min()) >= 0.0
    assert float(image.max()) <= 1.0


def test_resize_and_normalise_are_deterministic():
    source = np.zeros((40, 80, 3), dtype=np.uint8)
    source[:, 40:] = 255
    resized = resize_rgb(source, (32, 16))
    assert resized.shape == (16, 32, 3)
    normalised = normalise_rgb(resized)
    assert normalised.dtype == np.float32
    assert normalised.min() == 0.0
    assert normalised.max() == 1.0
    # The left half was black and the right half white.
    assert normalised[:, :12].max() == 0.0
    assert normalised[:, 20:].min() == 1.0


def test_make_preview_returns_small_jpeg(jpeg_bytes):
    preview = make_preview_jpeg(jpeg_bytes, max_side=64)
    assert preview.startswith(b"\xff\xd8")
    with Image.open(io.BytesIO(preview)) as image:
        assert image.format == "JPEG"
        assert max(image.size) <= 64


def test_load_rgb_rejects_unreadable_data():
    with pytest.raises(ImageValidationError, match="couldn't read"):
        load_rgb(b"not an image")


def test_inspect_catches_decompression_bomb_error(monkeypatch, jpeg_bytes):
    def raise_bomb(*_args, **_kwargs):
        raise Image.DecompressionBombError("Image size exceeds limit")

    monkeypatch.setattr(Image, "open", raise_bomb)
    with pytest.raises(ImageValidationError, match="too many pixels"):
        inspect_image_bytes(jpeg_bytes)


def test_load_rgb_and_preview_handle_exif_orientation():
    image = Image.new("RGB", (60, 40), (35, 110, 75))
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 degrees CW -> 40x60 visual -> (60, 40, 3) array
    buf = io.BytesIO()
    image.save(buf, format="JPEG", exif=exif.tobytes())
    raw = buf.getvalue()

    rgb = load_rgb(raw)
    assert rgb.shape == (60, 40, 3)

    preview = make_preview_jpeg(raw, max_side=64)
    with Image.open(io.BytesIO(preview)) as out:
        assert out.size == (40, 60)
        assert not out.getexif()


def test_preprocess_image_accepts_custom_size(jpeg_bytes):
    resized = preprocess_image(jpeg_bytes, size=(260, 260))
    assert resized.shape == (260, 260, 3)
    assert resized.dtype == np.float32


def test_build_tta_views_produces_four_consistent_views():
    img = np.zeros((100, 100, 3), dtype=np.float32)
    img[:, :50, 0] = 0.8
    img[20:80, 20:80, 1] = 0.4

    views = build_tta_views(img, crop_fraction=0.80)
    assert views.shape == (4, 100, 100, 3)
    assert views.dtype == np.float32
    assert np.allclose(views[0], img)
    assert np.allclose(views[1], np.fliplr(img))
    assert np.allclose(views[3], np.fliplr(views[2]))
    assert float(views[2, :, :, 1].mean()) > float(img[:, :, 1].mean())
