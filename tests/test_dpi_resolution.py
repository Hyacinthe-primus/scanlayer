"""Regression tests for the approved image-DPI precedence policy."""

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader

from scanlayer import config
from scanlayer import main as main_module
from scanlayer.cli import main as cli_main
from scanlayer.cli.dry_run import EXIT_OK, EXIT_USER_ERROR
from scanlayer.main import (
    ConversionResult,
    convert,
    convert_batch,
    convert_merge,
    resolve_image_dpi,
)
from scanlayer.ocr.engine import OcrResult
from scanlayer.pdf.builder import build_searchable_pdf
from scanlayer.preprocessing.enhance import PreprocessResult

from .conftest import requires_tesseract


def _text_image(path, dpi, size=(900, 400)):
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    try:
        from scanlayer.pdf.fonts import _UNICODE_TTF_PATH
        font = ImageFont.truetype(_UNICODE_TTF_PATH, 42)
    except OSError:
        font = ImageFont.load_default()
    for offset in (80, 160, 240):
        draw.text((40, offset), "INVOICE 12345", fill="black", font=font)
    image.save(path, dpi=(dpi, dpi))
    return str(path)


def _fake_result(path):
    return ConversionResult(
        output_path=path, words_count=0, mean_confidence=0.0,
        best_psm=3, early_exited=False, pdf_size_bytes=0,
        elapsed_ms=0.0, language_used="eng", output_format="pdf",
    )


@pytest.mark.parametrize(
    ("explicit", "info", "expected"),
    [
        (None, {"dpi": (72, 72)}, 300),
        (None, {"dpi": (96, 96)}, 300),
        (None, {"dpi": (150, 150)}, 150),
        (None, {"dpi": (300, 300)}, 300),
        (None, {"dpi": (600, 600)}, 600),
        (None, {}, 300),
        (None, {"dpi": (0, 0)}, 300),
        (None, {"dpi": (None, None)}, 300),
        (150, {"dpi": (72, 72)}, 150),
        (300, {"dpi": (72, 72)}, 300),
        (600, {"dpi": (300, 300)}, 600),
    ],
)
def test_resolve_image_dpi_precedence(explicit, info, expected):
    assert resolve_image_dpi(explicit, info) == expected


@pytest.mark.parametrize("bad_dpi", [0, -1, -300, 72.0, "300", True])
def test_resolve_image_dpi_rejects_invalid_explicit_values(bad_dpi):
    with pytest.raises(ValueError, match="positive integer"):
        resolve_image_dpi(bad_dpi, {"dpi": (300, 300)})


def test_invalid_explicit_dpi_is_rejected_by_public_entry_points():
    with pytest.raises(ValueError, match="positive integer"):
        convert_batch(["does-not-matter.png"], dpi=0)
    with pytest.raises(ValueError, match="positive integer"):
        convert_merge(["does-not-matter.png"], "out.pdf", dpi=0)


def test_convert_rejects_invalid_explicit_dpi(monkeypatch, tmp_path):
    source = _text_image(tmp_path / "phone72.jpg", 72)
    output = str(tmp_path / "out.pdf")
    monkeypatch.setattr(
        main_module, "validate_all",
        lambda input_path, output_path, output_format, lang=None: (source, output),
    )

    with pytest.raises(ValueError, match="positive integer"):
        convert(source, output, dpi=0)



def test_convert_resolves_dpi_for_preprocess_and_pdf(monkeypatch, tmp_path):
    source = _text_image(tmp_path / "phone72.jpg", 72)
    output = str(tmp_path / "out.pdf")
    seen = {}

    monkeypatch.setattr(
        main_module, "validate_all",
        lambda input_path, output_path, output_format, lang=None: (source, output),
    )

    def fake_preprocess(image, dpi, orientation=None):
        seen["preprocess"] = dpi
        return PreprocessResult(
            background=Image.new("RGB", (600, 300), "white"),
            ocr_image=np.zeros((4, 4), dtype=np.uint8),
            ocr_scale=1.0,
            effective_dpi=dpi,
            source_std=10.0,
        )

    def fake_extract(*args, **kwargs):
        return OcrResult(
            words=[], best_psm=3, best_confidence=0.0, language_used="eng",
        )

    def fake_build(background, words, output_path, dpi, **kwargs):
        seen["pdf"] = dpi
        return 0

    monkeypatch.setattr(main_module, "preprocess", fake_preprocess)
    monkeypatch.setattr(main_module, "extract_words", fake_extract)
    monkeypatch.setattr(main_module, "build_searchable_pdf", fake_build)

    convert(source, output, dpi=None)
    assert seen == {"preprocess": 300, "pdf": 300}

    convert(source, output, dpi=150)
    assert seen == {"preprocess": 150, "pdf": 150}


def test_merge_path_resolves_dpi(monkeypatch, tmp_path):
    source = _text_image(tmp_path / "phone72.jpg", 72)
    seen = {}

    monkeypatch.setattr(main_module, "validate_tesseract_languages", lambda lang=None: None)

    def fake_preprocess(image, dpi, orientation=None):
        seen["preprocess"] = dpi
        return PreprocessResult(
            background=Image.new("RGB", (600, 300), "white"),
            ocr_image=np.zeros((4, 4), dtype=np.uint8),
            ocr_scale=1.0,
            effective_dpi=dpi,
            source_std=10.0,
        )

    def fake_extract(*args, **kwargs):
        return OcrResult(
            words=[], best_psm=3, best_confidence=0.0, language_used="eng",
        )

    monkeypatch.setattr(main_module, "preprocess", fake_preprocess)
    monkeypatch.setattr(main_module, "extract_words", fake_extract)

    page, _ = main_module._process_page_for_merge(
        source, None, None, None, None, None, False,
    )
    assert page.dpi == 300
    assert seen["preprocess"] == 300

    page2, _ = main_module._process_page_for_merge(
        source, None, 150, None, None, None, False,
    )
    assert page2.dpi == 150
    assert seen["preprocess"] == 150


def test_batch_propagates_explicit_dpi(monkeypatch, tmp_path):
    first = _text_image(tmp_path / "one.jpg", 72)
    second = _text_image(tmp_path / "two.jpg", 72)
    output = tmp_path / "out"
    seen = []

    def fake_convert(**kwargs):
        seen.append(kwargs["dpi"])
        return _fake_result(kwargs["output_path"])

    monkeypatch.setattr(main_module, "convert", fake_convert)
    result = convert_batch(
        [first, second], str(output), dpi=150, batch_workers=1,
    )

    assert result.succeeded == 2
    assert seen == [150, 150]


@pytest.mark.parametrize(
    ("dpi", "expected"),
    [
        (150, (576.0, 768.0)),
        (300, (288.0, 384.0)),
        (600, (144.0, 192.0)),
    ],
)
def test_pdf_page_dimensions_follow_dpi(tmp_path, dpi, expected):
    output = tmp_path / f"page_{dpi}.pdf"
    build_searchable_pdf(
        Image.new("RGB", (1200, 1600), "white"), [], str(output),
        dpi=dpi, lang="eng",
    )
    page = PdfReader(str(output)).pages[0]
    assert float(page.mediabox.width) == pytest.approx(expected[0])
    assert float(page.mediabox.height) == pytest.approx(expected[1])


@requires_tesseract
def test_convert_72dpi_image_uses_fallback_page_geometry(tmp_path):
    source = _text_image(tmp_path / "phone72.jpg", 72)
    output = tmp_path / "fallback.pdf"
    config.configure(psm_candidates=[3], psm_parallel=False)

    convert(source, str(output), dpi=None)

    page = PdfReader(str(output)).pages[0]
    assert float(page.mediabox.width) == pytest.approx(900 * 72 / 300)
    assert float(page.mediabox.height) == pytest.approx(400 * 72 / 300)


@requires_tesseract
def test_convert_72dpi_image_respects_explicit_150(tmp_path):
    source = _text_image(tmp_path / "phone72.jpg", 72)
    output = tmp_path / "explicit.pdf"
    config.configure(psm_candidates=[3], psm_parallel=False)

    convert(source, str(output), dpi=150)

    page = PdfReader(str(output)).pages[0]
    assert float(page.mediabox.width) == pytest.approx(900 * 72 / 150)
    assert float(page.mediabox.height) == pytest.approx(400 * 72 / 150)


def test_cli_rejects_non_positive_dpi(text_image, tmp_path):
    code = cli_main([
        text_image, "-o", str(tmp_path / "out.pdf"), "--dpi", "0",
    ])
    assert code == EXIT_USER_ERROR


def test_cli_passes_explicit_dpi_to_batch(monkeypatch, text_image, tmp_path):
    import scanlayer.cli.run as run_module

    seen = {}

    def fake_batch(*args, **kwargs):
        seen.update(kwargs)
        return type("Batch", (), {"failures": []})()

    monkeypatch.setattr(run_module, "convert_batch", fake_batch)

    code = cli_main([
        text_image, "-o", str(tmp_path / "out"), "--dpi", "150",
    ])
    assert code == EXIT_OK
    assert seen["dpi"] == 150
