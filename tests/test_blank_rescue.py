"""Tests for the conservative sparse-page blank rescue rule."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from scanlayer import config
from scanlayer.main import resolve_image_dpi
from scanlayer.preprocessing.enhance import preprocess

_FONT_PATH = str(
    Path(__file__).parents[1] / "scanlayer" / "fonts" / "DejaVuSans.ttf"
)


def _dims(dpi):
    if dpi == 150:
        return 1240, 1754, 28
    return 2480, 3508, 56


def _sparse(dpi, corner=False):
    width, height, size = _dims(dpi)
    image = Image.new("RGB", (width, height), "white")
    font = ImageFont.truetype(_FONT_PATH, size if not corner else size // 2)
    position = (40, 40) if corner else (60, 200)
    text = "REF 88421" if corner else "INVOICE"
    ImageDraw.Draw(image).text(position, text, fill=(0, 0, 0), font=font)
    return image


def _dense_faint(dpi, delta):
    width, height, size = _dims(dpi)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(_FONT_PATH, size)
    value = 255 - delta
    for line in range(24):
        draw.text(
            (60, 120 + line * int(size * 1.6)),
            "DENSE FAINT TEXT 12345",
            fill=(value, value, value),
            font=font,
        )
    return image


def _noisy_yellow(dpi, sigma):
    width, height, _size = _dims(dpi)
    rng = np.random.default_rng(7)
    base = np.zeros((height, width, 3), dtype=np.float32)
    base[:] = (238, 230, 190)
    return Image.fromarray(
        np.clip(base + rng.normal(0, sigma, base.shape), 0, 255).astype(np.uint8)
    )


def _dust(dpi):
    width, height, _size = _dims(dpi)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    rng = np.random.default_rng(5)
    for _ in range(100):
        x = int(rng.integers(0, width))
        y = int(rng.integers(0, height))
        radius = int(rng.integers(1, max(2, dpi // 100)))
        draw.ellipse(
            (x, y, x + radius, y + radius), fill=(80, 80, 80),
        )
    return image


def _verdict(image, dpi):
    result = preprocess(image, dpi=dpi, orientation="none")
    old_blank = result.source_std < config.DESKEW_MIN_STD
    new_blank = result.likely_blank
    result.background.close()
    return old_blank, new_blank, result.source_std, result.blank_ink_fraction


@pytest.mark.parametrize("dpi", [150, 300])
@pytest.mark.parametrize(
    "case,expected_new_blank",
    [
        ("sparse_corner", False),
        ("sparse_word", False),
        ("uniform", True),
        ("dense_faint_10", True),
        ("dense_faint_20", True),
        ("noise5", True),
        ("noise8", False),
        ("dust", True),
    ],
)
def test_rescue_rule_verdicts(dpi, case, expected_new_blank):
    if case == "sparse_corner":
        image = _sparse(dpi, corner=True)
    elif case == "sparse_word":
        image = _sparse(dpi)
    elif case == "uniform":
        width, height, _size = _dims(dpi)
        image = Image.new("RGB", (width, height), "white")
    elif case == "dense_faint_10":
        image = _dense_faint(dpi, 10)
    elif case == "dense_faint_20":
        image = _dense_faint(dpi, 20)
    elif case == "noise5":
        image = _noisy_yellow(dpi, 5)
    elif case == "noise8":
        image = _noisy_yellow(dpi, 8)
    else:
        image = _dust(dpi)

    old_blank, new_blank, _std, _ink = _verdict(image, dpi)

    assert new_blank is expected_new_blank
    # The new rule may rescue pages, never reject a page the old rule kept.
    assert not (new_blank and not old_blank)


def test_no_dpi_metadata_sparse_page_is_rescued(tmp_path):
    source = tmp_path / "no-dpi.png"
    _sparse(300, corner=True).save(source)
    with Image.open(source) as img:
        assert img.info.get("dpi") is None
        dpi = resolve_image_dpi(None, img.info)
        image = img.copy()

    old_blank, new_blank, _std, _ink = _verdict(image, dpi)

    assert dpi == config.DEFAULT_DPI
    assert old_blank is True
    assert new_blank is False
