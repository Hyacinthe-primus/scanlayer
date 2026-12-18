"""Regression tests for blank-page handling in multi-page inputs."""

from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader
from reportlab.pdfgen import canvas

from scanlayer import main as main_module
from scanlayer.cli import main as cli_main
from scanlayer.main import convert_batch, convert_merge
from scanlayer.utils.errors import BlankPageDetectedError

from .conftest import requires_tesseract

_FONT = ImageFont.truetype(
    str(Path(main_module.__file__).parent / "fonts" / "DejaVuSans.ttf"), 50,
)


def _frame(text=None):
    # Wide, short frame: the OCR image is upscaled to 2500 px wide, so
    # keeping the aspect ratio low directly reduces Tesseract's workload.
    image = Image.new("RGB", (1300, 110), "white")
    if text:
        ImageDraw.Draw(image).text((30, 25), text, fill="black", font=_FONT)
    return image


def _tiff(path, texts):
    frames = [_frame(text) for text in texts]
    frames[0].save(path, save_all=True, append_images=frames[1:])
    return str(path)


def _pdf(path):
    doc = canvas.Canvas(str(path), pagesize=(600, 80))
    doc.setFont("Helvetica", 12)
    doc.drawString(20, 50, "TEXT PAGE LINE")
    doc.drawString(20, 28, "SECOND TEXT LINE")
    doc.showPage()
    doc.showPage()  # blank page
    doc.save()
    return str(path)


def _blank_pdf(path):
    doc = canvas.Canvas(str(path))
    doc.showPage()
    doc.showPage()
    doc.save()
    return str(path)


def _text(path):
    return [" ".join((p.extract_text() or "").split()) for p in PdfReader(str(path)).pages]


@requires_tesseract
def test_blank_frame_is_kept_in_nonmerge_tiff(tmp_path, monkeypatch):
    source = _tiff(tmp_path / "scan.tiff", ["ALPHA", None, "CHARLIE"])
    out = tmp_path / "out"
    warnings = []
    monkeypatch.setattr(
        main_module, "log_warning",
        lambda logger, message: warnings.append(message),
    )

    result = convert_batch(
        [source], str(out), lang="eng", orientation="none",
        output_format="pdf", batch_workers=1,
    )

    assert result.ok
    assert sorted(p.name for p in out.iterdir()) == [
        "scan_p1.pdf", "scan_p2.pdf", "scan_p3.pdf",
    ]
    assert sum(page.blank_page for page in result.results) == 1
    assert _text(out / "scan_p1.pdf")[0]
    assert _text(out / "scan_p2.pdf")[0] == ""
    assert _text(out / "scan_p3.pdf")[0]
    assert any("frame 2" in message and "image-only" in message for message in warnings)


@requires_tesseract
def test_all_blank_frames_write_nothing_in_nonmerge(tmp_path):
    source = _tiff(tmp_path / "blank.tiff", [None, None, None])
    out = tmp_path / "out"

    result = convert_batch(
        [source], str(out), lang="eng", orientation="none",
        output_format="pdf", batch_workers=1,
    )

    assert result.failed == 1
    assert result.results == []
    assert not out.exists()


@requires_tesseract
def test_all_blank_failure_preserves_existing_outputs(tmp_path):
    source = _tiff(tmp_path / "scan.tiff", [None, None, None])
    existing = {}
    for index in range(1, 4):
        path = tmp_path / f"scan_p{index}.pdf"
        path.write_bytes(f"KEEP-{index}".encode())
        existing[path] = path.read_bytes()

    result = convert_batch(
        [source], None, lang="eng", orientation="none",
        output_format="pdf", batch_workers=1,
    )

    assert result.failed == 1
    assert result.results == []
    for path, data in existing.items():
        assert path.read_bytes() == data


@requires_tesseract
def test_single_blank_image_still_errors(tmp_path):
    source = tmp_path / "blank.png"
    Image.new("RGB", (500, 300), "white").save(source)
    out = tmp_path / "out.pdf"

    result = convert_batch(
        [str(source)], str(out), lang="eng", orientation="none",
        output_format="pdf", batch_workers=1,
    )

    assert result.failed == 1
    assert not out.exists()


@requires_tesseract
def test_blank_frame_is_kept_in_merge(tmp_path, monkeypatch):
    source = _tiff(tmp_path / "scan.tiff", ["ALPHA", None, "CHARLIE"])
    out = tmp_path / "merged.pdf"
    warnings = []
    monkeypatch.setattr(
        main_module, "log_warning",
        lambda logger, message: warnings.append(message),
    )

    result = convert_merge(
        [source], str(out), lang="eng", orientation="none", workers=1,
    )

    texts = _text(out)
    assert len(texts) == 3
    assert texts[1] == ""
    assert result.blank_page is False
    assert any("frame 2" in message and "image-only" in message for message in warnings)


@requires_tesseract
def test_all_blank_merge_writes_nothing(tmp_path):
    source = _tiff(tmp_path / "blank.tiff", [None, None, None])
    out = tmp_path / "merged.pdf"

    with pytest.raises(BlankPageDetectedError, match="All 3 page"):
        convert_merge(
            [source], str(out), lang="eng", orientation="none", workers=1,
        )

    assert not out.exists()


@requires_tesseract
def test_single_blank_merge_image_still_errors(tmp_path):
    source = tmp_path / "blank.png"
    Image.new("RGB", (500, 300), "white").save(source)
    out = tmp_path / "merged.pdf"

    with pytest.raises(BlankPageDetectedError):
        convert_merge(
            [str(source)], str(out), lang="eng", orientation="none",
        )

    assert not out.exists()


@requires_tesseract
def test_all_blank_pdf_pages_write_nothing(tmp_path):
    source = _blank_pdf(tmp_path / "blank.pdf")
    out = tmp_path / "out"

    result = convert_batch(
        [source], str(out), lang="eng", orientation="none",
        output_format="pdf", batch_workers=1,
    )

    assert result.failed == 1
    assert result.results == []
    assert not out.exists()


@requires_tesseract
def test_blank_pdf_page_is_kept_in_nonmerge(tmp_path, monkeypatch):
    source = _pdf(tmp_path / "doc.pdf")
    out = tmp_path / "out"
    warnings = []
    monkeypatch.setattr(
        main_module, "log_warning",
        lambda logger, message: warnings.append(message),
    )

    result = convert_batch(
        [source], str(out), lang="eng", orientation="none",
        output_format="pdf", batch_workers=1,
    )

    assert result.ok
    assert sorted(p.name for p in out.iterdir()) == [
        "doc_p1.pdf", "doc_p2.pdf",
    ]
    assert _text(out / "doc_p1.pdf")[0]
    assert _text(out / "doc_p2.pdf")[0] == ""
    assert any("page 2" in message and "image-only" in message for message in warnings)


@requires_tesseract
def test_blank_pdf_page_is_kept_in_cli_merge(tmp_path, monkeypatch):
    source = _pdf(tmp_path / "doc.pdf")
    out = tmp_path / "merged.pdf"
    warnings = []
    monkeypatch.setattr(
        main_module, "log_warning",
        lambda logger, message: warnings.append(message),
    )

    code = cli_main([
        source, "-o", str(out), "--merge", "--lang", "eng",
        "--orientation", "none",
    ])

    assert code == 0
    assert len(_text(out)) == 2
    assert _text(out)[1] == ""
    assert any("page 2" in message and "image-only" in message for message in warnings)
