"""Regression tests for output format/extension and same-input guards."""

import hashlib
import os
import shutil
import sys

import pytest
from PIL import Image
from reportlab.pdfgen import canvas

from scanlayer import main as main_module
from scanlayer.cli import main as cli_main
from scanlayer.cli.dry_run import EXIT_USER_ERROR
from scanlayer.main import (
    BatchOptions,
    convert,
    convert_batch,
    convert_merge,
    plan_batch,
)
from scanlayer.utils import validators
from scanlayer.utils.validators import (
    OutputPathError,
    validate_output_not_input,
    validate_output_path,
)

from .conftest import requires_tesseract


def _make_pdf(path, pages=1):
    c = canvas.Canvas(str(path))
    for index in range(pages):
        c.drawString(30, 100, f"PDF PAGE {index + 1}")
        c.showPage()
    c.save()
    return str(path)


def _copy_as_jpeg(source, target):
    Image.open(source).convert("RGB").save(target, "JPEG", quality=95)
    return str(target)


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _fail_if_called(calls, name):
    def fail(*args, **kwargs):
        calls.append(name)
        raise AssertionError(f"{name} should not be called")
    return fail


# ------------------------------------------------------------------ validators

def test_known_contradictory_extension_raises(tmp_path):
    with pytest.raises(OutputPathError, match="contradictory extension"):
        validate_output_path(
            str(tmp_path / "out.txt"), expected_ext=".pdf",
        )


def test_image_input_extension_is_contradictory(tmp_path):
    with pytest.raises(OutputPathError, match="image input extension"):
        validate_output_path(
            str(tmp_path / "out.PNG"), expected_ext=".pdf",
        )


def test_unknown_and_missing_extensions_only_warn(tmp_path, monkeypatch):
    messages = []
    monkeypatch.setattr(
        validators.log, "warning",
        lambda message: messages.append(message),
    )

    assert validate_output_path(
        str(tmp_path / "out.xyz"), expected_ext=".json",
    )
    assert validate_output_path(
        str(tmp_path / "out"), expected_ext=".json",
    )
    assert len(messages) == 2
    assert all(".json" in message for message in messages)


def test_uppercase_expected_extension_does_not_warn(tmp_path, monkeypatch):
    messages = []
    monkeypatch.setattr(
        validators.log, "warning",
        lambda message: messages.append(message),
    )

    resolved = validate_output_path(
        str(tmp_path / "out.JSON"), expected_ext=".json",
    )

    assert resolved.endswith("out.JSON")
    assert messages == []


def test_output_cannot_resolve_to_input(tmp_path):
    source = tmp_path / "scan.jpg"
    Image.new("RGB", (20, 20), "white").save(source)

    with pytest.raises(OutputPathError, match="input file"):
        validate_output_not_input(str(source), [str(source)])


@pytest.mark.skipif(sys.platform != "win32", reason="Windows case-insensitivity")
def test_output_case_variant_of_input_is_rejected(tmp_path):
    source = tmp_path / "scan.jpg"
    Image.new("RGB", (20, 20), "white").save(source)

    with pytest.raises(OutputPathError, match="input file"):
        validate_output_not_input(str(tmp_path / "SCAN.JPG"), [str(source)])


def test_output_hardlink_of_input_is_rejected(tmp_path):
    source = tmp_path / "scan.jpg"
    Image.new("RGB", (20, 20), "white").save(source)
    link = tmp_path / "scan-link.jpg"
    try:
        os.link(source, link)
    except OSError:
        pytest.skip("hard links are not supported here")

    with pytest.raises(OutputPathError, match="input file"):
        validate_output_not_input(str(link), [str(source)])


# --------------------------------------------------------------- convert()

@requires_tesseract
def test_convert_rejects_contradictory_extension_before_ocr(
    text_image, tmp_path, monkeypatch,
):
    calls = []
    monkeypatch.setattr(
        main_module, "preprocess", _fail_if_called(calls, "preprocess"),
    )
    monkeypatch.setattr(
        main_module, "extract_words", _fail_if_called(calls, "ocr"),
    )
    out = tmp_path / "out.pdf"

    with pytest.raises(OutputPathError, match="contradictory extension"):
        convert(
            text_image, str(out), lang="eng", orientation="none",
            output_format="json",
        )

    assert calls == []
    assert not out.exists()


@requires_tesseract
def test_convert_contradictory_existing_target_is_not_overwritten(
    text_image, tmp_path,
):
    out = tmp_path / "out.pdf"
    out.write_bytes(b"SENTINEL-OLD")

    with pytest.raises(OutputPathError, match="contradictory extension"):
        convert(
            text_image, str(out), lang="eng", orientation="none",
            output_format="json",
        )

    assert out.read_bytes() == b"SENTINEL-OLD"


@requires_tesseract
def test_convert_debug_image_path_cannot_be_input(
    tmp_path, monkeypatch,
):
    source = tmp_path / "scan_debug.png"
    Image.new("RGB", (100, 80), "white").save(source)
    out = tmp_path / "scan.pdf"
    calls = []
    monkeypatch.setattr(
        main_module, "preprocess", _fail_if_called(calls, "preprocess"),
    )

    with pytest.raises(OutputPathError, match="Debug image path"):
        convert(
            str(source), str(out), lang="eng", orientation="none",
            debug_image=True,
        )

    assert calls == []
    assert not out.exists()


@pytest.mark.parametrize("name", ["out.xyz", "out"])
@requires_tesseract
def test_convert_unknown_and_missing_extensions_are_allowed(
    text_image, tmp_path, name,
):
    out = tmp_path / name

    convert(
        text_image, str(out), lang="eng", orientation="none",
        output_format="json",
    )

    assert out.exists()
    assert out.read_bytes().lstrip().startswith(b"{")


@requires_tesseract
def test_convert_valid_existing_target_is_still_overwritten(
    text_image, tmp_path,
):
    out = tmp_path / "out.json"
    out.write_bytes(b"SENTINEL-OLD")

    convert(
        text_image, str(out), lang="eng", orientation="none",
        output_format="json",
    )

    assert out.read_bytes().lstrip().startswith(b"{")


# --------------------------------------------------------------- merge

@requires_tesseract
def test_convert_merge_rejects_contradictory_extension_before_preprocess(
    text_image, tmp_path, monkeypatch,
):
    calls = []
    monkeypatch.setattr(
        main_module, "preprocess", _fail_if_called(calls, "preprocess"),
    )
    out = tmp_path / "merged.json"

    with pytest.raises(OutputPathError, match="contradictory extension"):
        convert_merge(
            [text_image], str(out), lang="eng", orientation="none",
        )

    assert calls == []
    assert not out.exists()


@requires_tesseract
def test_convert_merge_output_cannot_equal_input_pdf(tmp_path, monkeypatch):
    pdf = _make_pdf(tmp_path / "scan.pdf")
    before = _sha(pdf)
    calls = []
    monkeypatch.setattr(
        main_module, "preprocess", _fail_if_called(calls, "preprocess"),
    )

    with pytest.raises(OutputPathError, match="input file"):
        convert_merge([pdf], pdf, lang="eng", orientation="none")

    assert calls == []
    assert _sha(pdf) == before


# --------------------------------------------------------------- batch

@requires_tesseract
def test_convert_batch_single_rejects_contradictory_extension_before_jobs(
    text_image, tmp_path, monkeypatch,
):
    calls = []
    monkeypatch.setattr(
        main_module, "convert", lambda **kwargs: calls.append("convert"),
    )
    out = tmp_path / "out.pdf"

    with pytest.raises(OutputPathError, match="contradictory extension"):
        convert_batch(
            [text_image], str(out), lang="eng", orientation="none",
            output_format="json", batch_workers=1,
        )

    assert calls == []
    assert not out.exists()


@requires_tesseract
def test_convert_batch_pdf_output_cannot_equal_input(tmp_path, monkeypatch):
    pdf = _make_pdf(tmp_path / "scan.pdf")
    before = _sha(pdf)
    calls = []
    monkeypatch.setattr(
        main_module, "_rasterize_pdf_pages",
        _fail_if_called(calls, "rasterize"),
    )

    with pytest.raises(OutputPathError, match="input file"):
        convert_batch(
            [pdf], pdf, lang="eng", orientation="none",
            output_format="pdf", batch_workers=1,
        )

    assert calls == []
    assert _sha(pdf) == before


@pytest.mark.parametrize(
    "order",
    [("scan.jpg", "scan.pdf"), ("scan.pdf", "scan.jpg")],
)
@pytest.mark.parametrize("explicit_input_folder", [False, True])
@requires_tesseract
def test_batch_output_cannot_equal_any_input(
    text_image, tmp_path, monkeypatch, order, explicit_input_folder,
):
    jpg = _copy_as_jpeg(text_image, tmp_path / "scan.jpg")
    pdf = _make_pdf(tmp_path / "scan.pdf")
    before = {jpg: _sha(jpg), pdf: _sha(pdf)}
    calls = []
    monkeypatch.setattr(
        main_module, "convert", lambda **kwargs: calls.append("convert"),
    )
    monkeypatch.setattr(
        main_module, "_rasterize_pdf_pages",
        _fail_if_called(calls, "rasterize"),
    )
    inputs = [str(tmp_path / name) for name in order]
    output = str(tmp_path) if explicit_input_folder else None

    with pytest.raises(OutputPathError, match="input file"):
        convert_batch(
            inputs, output, lang="eng", orientation="none",
            output_format="pdf", batch_workers=1,
        )

    assert calls == []
    assert {path: _sha(path) for path in before} == before


@requires_tesseract
def test_batch_debug_image_cannot_equal_any_input(
    text_image, tmp_path, monkeypatch,
):
    page = _copy_as_jpeg(text_image, tmp_path / "page.jpg")
    debug_input = tmp_path / "page_debug.png"
    shutil.copy2(text_image, debug_input)
    before = {page: _sha(page), str(debug_input): _sha(debug_input)}
    calls = []
    monkeypatch.setattr(
        main_module, "convert", lambda **kwargs: calls.append("convert"),
    )

    with pytest.raises(OutputPathError, match="Debug image path"):
        convert_batch(
            [page, str(debug_input)], None, lang="eng", orientation="none",
            output_format="pdf", debug_image=True, batch_workers=1,
        )

    assert calls == []
    assert {path: _sha(path) for path in before} == before


@requires_tesseract
def test_convert_batch_multiple_unknown_extension_stays_folder(
    text_image, tmp_path,
):
    second = tmp_path / "second.png"
    shutil.copy2(text_image, second)
    out = tmp_path / "converted.xyz"

    result = convert_batch(
        [text_image, str(second)], str(out), lang="eng", orientation="none",
        output_format="json", batch_workers=1,
    )

    assert result.ok
    assert out.is_dir()
    assert {p.name for p in out.iterdir()} == {"invoice.json", "second.json"}


@requires_tesseract
def test_plan_batch_merge_checks_before_pdf_rasterization(
    tmp_path, monkeypatch,
):
    pdf = _make_pdf(tmp_path / "scan.pdf", pages=2)
    calls = []
    monkeypatch.setattr(
        main_module, "_expand_pdf_input",
        _fail_if_called(calls, "expand"),
    )

    with pytest.raises(OutputPathError, match="input file"):
        plan_batch(
            [pdf], pdf, BatchOptions(lang="eng", merge=True),
            tmp_dir=str(tmp_path / "tmp"), dry_run=False,
        )

    assert calls == []


# --------------------------------------------------------------- CLI

@requires_tesseract
def test_cli_same_input_output_rejected_before_ocr(
    text_image, tmp_path, monkeypatch,
):
    source = _copy_as_jpeg(text_image, tmp_path / "scan.jpg")
    before = _sha(source)
    calls = []
    monkeypatch.setattr(
        main_module, "extract_words", _fail_if_called(calls, "ocr"),
    )

    code = cli_main([
        source, "--format", "json", "-o", source,
        "--lang", "eng", "--orientation", "none",
    ])

    assert code == EXIT_USER_ERROR
    assert calls == []
    assert _sha(source) == before
    assert open(source, "rb").read(2) == b"\xff\xd8"


@requires_tesseract
def test_cli_dry_run_rejects_contradictory_extension(
    text_image, tmp_path,
):
    out = tmp_path / "out.pdf"

    code = cli_main([
        text_image, "-o", str(out), "--format", "json",
        "--lang", "eng", "--orientation", "none", "--dry-run",
    ])

    assert code == EXIT_USER_ERROR
    assert not out.exists()


@requires_tesseract
def test_cli_merge_rejects_output_equal_input_pdf_before_rasterization(
    tmp_path, monkeypatch,
):
    pdf = _make_pdf(tmp_path / "scan.pdf", pages=2)
    before = _sha(pdf)
    calls = []
    monkeypatch.setattr(
        main_module, "_expand_pdf_input",
        _fail_if_called(calls, "expand"),
    )

    code = cli_main([
        pdf, "-o", pdf, "--merge", "--lang", "eng",
    ])

    assert code == EXIT_USER_ERROR
    assert calls == []
    assert _sha(pdf) == before
