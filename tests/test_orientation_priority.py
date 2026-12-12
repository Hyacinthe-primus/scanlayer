"""Regression tests for EXIF priority over OSD gross rotation."""

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageOps

from scanlayer.preprocessing import enhance

_INVERSE_EXIF = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 8, 7: 7, 8: 6}


def _upright_image():
    image = Image.new("RGB", (120, 180), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, 35, 35], fill=(220, 20, 20))
    draw.rectangle([85, 0, 119, 35], fill=(20, 80, 220))
    draw.rectangle([20, 80, 100, 95], fill="black")
    draw.rectangle([20, 140, 70, 155], fill="black")
    return image


def _stored_image(tag, upright=None):
    """Create a stored image that EXIF tag should transform into upright."""
    upright = upright or _upright_image()
    inverse = _INVERSE_EXIF[tag]
    if inverse == 1:
        stored = upright.copy()
    else:
        temp = upright.copy()
        temp.getexif()[0x0112] = inverse
        stored = ImageOps.exif_transpose(temp)
    stored.getexif()[0x0112] = tag
    return upright, stored


@pytest.mark.parametrize("tag", range(1, 9))
def test_exif_orientation_matches_pillow_for_all_tags(tag):
    upright, stored = _stored_image(tag)

    corrected, applied = enhance._apply_exif_orientation(stored)

    assert applied == tag
    assert corrected.size == upright.size
    assert np.array_equal(np.asarray(corrected), np.asarray(upright))


def _install_fast_preprocess(monkeypatch):
    monkeypatch.setattr(
        enhance, "_build_ocr_image",
        lambda cv_image, dpi: (np.zeros((2, 2), dtype=np.uint8), 1.0, dpi, ()),
    )
    monkeypatch.setattr(
        enhance, "_deskew_fine",
        lambda cv_image: (cv_image, 0.0, 10.0),
    )


def _install_fake_osd(monkeypatch, rotate=90, confidence=2.2):
    called = {}

    def fake_osd(image, **kwargs):
        called["called"] = True
        return {"rotate": rotate, "orientation_conf": confidence}

    monkeypatch.setattr(enhance.pytesseract, "image_to_osd", fake_osd)
    return called


@pytest.mark.parametrize("tag", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("confidence", [1.1, 2.2, 4.9])
def test_nontrivial_exif_skips_low_confidence_osd(monkeypatch, tag, confidence):
    upright, stored = _stored_image(tag)
    _install_fast_preprocess(monkeypatch)
    called = _install_fake_osd(monkeypatch, rotate=90, confidence=confidence)

    result = enhance.preprocess(stored, dpi=300, orientation=None)

    assert "called" not in called
    assert result.exif_orientation_applied == tag
    assert result.gross_rotation_applied == 0
    assert result.background.size == upright.size
    assert np.array_equal(np.asarray(result.background), np.asarray(upright))
    result.background.close()


def test_nontrivial_exif_skips_osd_even_for_zero_rotation(monkeypatch):
    _, stored = _stored_image(6)
    _install_fast_preprocess(monkeypatch)
    called = _install_fake_osd(monkeypatch, rotate=0, confidence=20.0)

    result = enhance.preprocess(stored, dpi=300, orientation=None)

    assert "called" not in called
    assert result.exif_orientation_applied == 6
    assert result.gross_rotation_applied == 0
    result.background.close()


@pytest.mark.parametrize("has_exif", [False, True])
def test_osd_runs_without_nontrivial_exif(monkeypatch, has_exif):
    image = _upright_image()
    if has_exif:
        image.getexif()[0x0112] = 1
    _install_fast_preprocess(monkeypatch)
    called = _install_fake_osd(monkeypatch, rotate=90, confidence=2.2)

    result = enhance.preprocess(image, dpi=300, orientation=None)

    assert called.get("called") is True
    assert result.exif_orientation_applied == 1
    assert result.gross_rotation_applied == 90
    assert result.background.size == (180, 120)
    result.background.close()


def test_fine_deskew_still_runs_after_exif_skip(monkeypatch):
    _, stored = _stored_image(6)
    _install_fast_preprocess(monkeypatch)
    called = _install_fake_osd(monkeypatch, rotate=90, confidence=2.2)
    seen = {}

    def fake_deskew(cv_image):
        seen["called"] = True
        return cv_image, 1.5, 10.0

    monkeypatch.setattr(enhance, "_deskew_fine", fake_deskew)

    result = enhance.preprocess(stored, dpi=300, orientation=None)

    assert "called" not in called
    assert seen["called"] is True
    assert result.gross_rotation_applied == 0
    assert result.deskew_angle_applied == 1.5
    result.background.close()


def test_orientation_none_still_disables_exif_and_osd(monkeypatch):
    _, stored = _stored_image(6)
    _install_fast_preprocess(monkeypatch)
    called = _install_fake_osd(monkeypatch, rotate=90, confidence=2.2)

    result = enhance.preprocess(stored, dpi=300, orientation="none")

    assert "called" not in called
    assert result.exif_orientation_applied == 1
    assert result.gross_rotation_applied == 0
    assert result.orientation_correction_skipped is True
    result.background.close()


def test_manual_orientation_still_disables_exif_and_osd(monkeypatch):
    _, stored = _stored_image(6)
    _install_fast_preprocess(monkeypatch)
    called = _install_fake_osd(monkeypatch, rotate=90, confidence=2.2)

    result = enhance.preprocess(stored, dpi=300, orientation=12.5)

    assert "called" not in called
    assert result.exif_orientation_applied == 1
    assert result.gross_rotation_applied == 0
    assert result.manual_rotation_applied == 12.5
    result.background.close()
