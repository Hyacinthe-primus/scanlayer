"""Strict Tesseract language-pack preflight regression tests."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from reportlab.pdfgen import canvas

from scanlayer import config
from scanlayer import main as main_module
from scanlayer.cli import main as cli_main
from scanlayer.cli.dry_run import EXIT_ENV_ERROR
from scanlayer.main import BatchOptions, convert, convert_batch, convert_merge, plan_batch
from scanlayer.ocr import engine
from scanlayer.preprocessing import enhance
from scanlayer.utils import validators
from scanlayer.utils.validators import TesseractEnvironmentError

from .conftest import requires_tesseract


def _image(path):
    Image.new("RGB", (120, 80), "white").save(path)
    return str(path)


def _pdf(path):
    c = canvas.Canvas(str(path))
    c.drawString(30, 100, "PDF PAGE")
    c.showPage()
    c.save()
    return str(path)


def _tesseract_exe():
    cmd = config.TESSERACT_CMD
    if os.path.isabs(cmd):
        return cmd
    resolved = shutil.which(cmd)
    if resolved is None:
        pytest.skip("Tesseract executable not found")
    return resolved


def _system_tessdata():
    """Locate the real tessdata directory without relying on config overrides."""
    proc = subprocess.run(
        [_tesseract_exe(), "--list-langs"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    header = (proc.stdout or "") + (proc.stderr or "")
    match = re.search(r'in "(.+?)"', header)
    candidates = []
    if match:
        candidates.append(Path(match.group(1)))
    exe = Path(_tesseract_exe())
    candidates.append(exe.parent / "tessdata")
    candidates.extend(Path("/usr/share/tesseract-ocr").glob("*/tessdata"))
    candidates.append(Path("/usr/share/tessdata"))
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    pytest.skip("Could not locate Tesseract tessdata")


def _install(source: Path, target: Path, *languages):
    for language in languages:
        src = source / f"{language}.traineddata"
        if not src.exists():
            pytest.skip(f"{language}.traineddata is not installed")
        shutil.copy2(src, target / src.name)


@pytest.fixture
def tessdata_env(tmp_path, monkeypatch):
    """Point scanlayer at an empty tessdata dir; return (source, target)."""
    source = _system_tessdata()
    target = tmp_path / "tessdata"
    target.mkdir()
    monkeypatch.setattr(config, "TESSERACT_CMD", _tesseract_exe())
    monkeypatch.setattr(config, "TESSDATA_DIR", str(target))
    monkeypatch.setattr(validators, "_LANGUAGE_LIST_CACHE", {})
    return source, target


@requires_tesseract
def test_default_language_is_validated(tessdata_env):
    source, target = tessdata_env
    _install(source, target, "eng")

    with pytest.raises(TesseractEnvironmentError, match="fra"):
        validators.validate_tesseract_languages()


@requires_tesseract
def test_missing_only_language_fails_before_image_open(
    tessdata_env, tmp_path, monkeypatch
):
    source, target = tessdata_env
    _install(source, target, "eng")
    image = _image(tmp_path / "page.png")
    out = tmp_path / "out.pdf"
    opened = []
    original_open = main_module.Image.open

    def tracking_open(*args, **kwargs):
        opened.append(args[0])
        return original_open(*args, **kwargs)

    monkeypatch.setattr(main_module.Image, "open", tracking_open)

    with pytest.raises(TesseractEnvironmentError, match="fra"):
        convert(image, str(out), lang="fra")

    assert opened == []
    assert not out.exists()


@requires_tesseract
def test_mixed_language_fails_strictly(tessdata_env):
    source, target = tessdata_env
    _install(source, target, "eng", "fra")

    with pytest.raises(TesseractEnvironmentError, match="zzz_missing"):
        validators.validate_tesseract_languages("fra+zzz_missing")


@requires_tesseract
def test_custom_tessdata_dir_controls_available_languages(tessdata_env):
    source, target = tessdata_env
    _install(source, target, "eng")

    validators.validate_tesseract_languages("eng")
    with pytest.raises(TesseractEnvironmentError, match="fra"):
        validators.validate_tesseract_languages("fra")


@requires_tesseract
def test_language_installed_after_first_failure_is_detected(tessdata_env):
    source, target = tessdata_env
    _install(source, target, "eng")

    with pytest.raises(TesseractEnvironmentError, match="fra"):
        validators.validate_tesseract_languages("fra")

    _install(source, target, "fra")
    validators.validate_tesseract_languages("fra")


@requires_tesseract
def test_batch_preflights_before_pdf_rasterization(
    tessdata_env, tmp_path, monkeypatch
):
    source, target = tessdata_env
    _install(source, target, "eng")
    pdf = _pdf(tmp_path / "report.pdf")
    out = tmp_path / "out"
    rasterized = []
    monkeypatch.setattr(
        main_module, "_rasterize_pdf_pages",
        lambda *args, **kwargs: rasterized.append(True),
    )

    with pytest.raises(TesseractEnvironmentError, match="fra"):
        convert_batch([pdf], str(out), lang="fra")

    assert rasterized == []
    assert not out.exists()


@requires_tesseract
def test_batch_preflights_before_any_job(tessdata_env, tmp_path, monkeypatch):
    source, target = tessdata_env
    _install(source, target, "eng")
    first = _image(tmp_path / "one.png")
    second = _image(tmp_path / "two.png")
    out = tmp_path / "out"
    converted = []
    monkeypatch.setattr(
        main_module, "convert",
        lambda **kwargs: converted.append(kwargs),
    )

    with pytest.raises(TesseractEnvironmentError, match="fra"):
        convert_batch([first, second], str(out), lang="fra")

    assert converted == []
    assert not out.exists()


@requires_tesseract
def test_merge_preflights_before_preprocess(
    tessdata_env, tmp_path, monkeypatch
):
    source, target = tessdata_env
    _install(source, target, "eng")
    image = _image(tmp_path / "page.png")
    out = tmp_path / "merged.pdf"
    preprocessed = []
    monkeypatch.setattr(
        main_module, "preprocess",
        lambda *args, **kwargs: preprocessed.append(True),
    )

    with pytest.raises(TesseractEnvironmentError, match="fra"):
        convert_merge([image], str(out), lang="fra")

    assert preprocessed == []
    assert not out.exists()


@requires_tesseract
def test_merge_pdf_planning_preflights_before_rasterization(
    tessdata_env, tmp_path, monkeypatch
):
    source, target = tessdata_env
    _install(source, target, "eng")
    pdf = _pdf(tmp_path / "report.pdf")
    out = tmp_path / "merged.pdf"
    expanded = []
    monkeypatch.setattr(
        main_module, "_expand_pdf_input",
        lambda *args, **kwargs: expanded.append(True),
    )
    options = BatchOptions(lang="fra", merge=True)

    plan = plan_batch(
        [pdf], str(out), options,
        tmp_dir=str(tmp_path / "tmp"), dry_run=False,
    )

    assert expanded == []
    assert not out.exists()
    assert len(plan.failures) == 1
    assert isinstance(plan.failures[0][1], TesseractEnvironmentError)


@requires_tesseract
def test_cli_dry_run_missing_language_exits_2(tessdata_env, tmp_path):
    source, target = tessdata_env
    _install(source, target, "eng")
    image = _image(tmp_path / "page.png")
    out = tmp_path / "out.pdf"

    code = cli_main([
        image, "-o", str(out), "--lang", "fra", "--dry-run",
    ])

    assert code == EXIT_ENV_ERROR
    assert not out.exists()


@requires_tesseract
def test_cli_batch_dry_run_missing_language_exits_2_not_partial(
    tessdata_env, tmp_path
):
    source, target = tessdata_env
    _install(source, target, "eng")
    first = _image(tmp_path / "one.png")
    second = _image(tmp_path / "two.png")
    out = tmp_path / "out"

    code = cli_main([
        first, second, "-o", str(out), "--lang", "fra", "--dry-run",
    ])

    assert code == EXIT_ENV_ERROR
    assert not out.exists()


@requires_tesseract
def test_cli_batch_missing_language_exits_2_not_partial(
    tessdata_env, tmp_path
):
    source, target = tessdata_env
    _install(source, target, "eng")
    first = _image(tmp_path / "one.png")
    second = _image(tmp_path / "two.png")
    out = tmp_path / "out"

    code = cli_main([
        first, second, "-o", str(out), "--lang", "fra",
    ])

    assert code == EXIT_ENV_ERROR
    assert not out.exists()


@requires_tesseract
def test_cli_merge_pdf_missing_language_exits_2_before_rasterization(
    tessdata_env, tmp_path, monkeypatch
):
    source, target = tessdata_env
    _install(source, target, "eng")
    pdf = _pdf(tmp_path / "report.pdf")
    out = tmp_path / "merged.pdf"
    expanded = []
    monkeypatch.setattr(
        main_module, "_expand_pdf_input",
        lambda *args, **kwargs: expanded.append(True),
    )

    code = cli_main([
        pdf, "-o", str(out), "--merge", "--lang", "fra",
    ])

    assert code == EXIT_ENV_ERROR
    assert expanded == []
    assert not out.exists()


@requires_tesseract
def test_extract_words_preflights_before_temp_image(
    tessdata_env, monkeypatch
):
    source, target = tessdata_env
    _install(source, target, "eng")
    written = []
    monkeypatch.setattr(
        engine, "_write_ocr_image",
        lambda *args, **kwargs: written.append(True),
    )

    with pytest.raises(TesseractEnvironmentError, match="fra"):
        engine.extract_words(
            np.zeros((20, 20), dtype=np.uint8), 1.0, 300, lang="fra",
        )

    assert written == []


def test_missing_language_refreshes_cache_once_before_raising(monkeypatch):
    monkeypatch.setattr(validators, "validate_tesseract_environment", lambda: None)
    monkeypatch.setattr(validators, "_LANGUAGE_LIST_CACHE", {})
    calls = []

    def fake_list():
        calls.append(True)
        return frozenset({"eng"})

    monkeypatch.setattr(validators, "_list_tesseract_languages", fake_list)

    with pytest.raises(TesseractEnvironmentError, match="fra"):
        validators.validate_tesseract_languages("fra")

    assert len(calls) == 2


def test_validator_uses_configured_executable_and_tessdata(monkeypatch):
    monkeypatch.setattr(validators, "validate_tesseract_environment", lambda: None)
    monkeypatch.setattr(config, "TESSERACT_CMD", "C:/fake/tesseract.exe")
    monkeypatch.setattr(config, "TESSDATA_DIR", "C:/fake/tessdata")
    monkeypatch.setattr(validators, "_LANGUAGE_LIST_CACHE", {})
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(
            cmd, 0,
            stdout='List of available languages in "C:/fake/tessdata" (1):\neng\n',
            stderr="",
        )

    monkeypatch.setattr(validators.subprocess, "run", fake_run)

    validators.validate_tesseract_languages("eng")
    validators.validate_tesseract_languages("eng")

    assert calls == [[
        "C:/fake/tesseract.exe", "--list-langs",
        "--tessdata-dir", "C:/fake/tessdata",
    ]]


def test_zero_exit_failed_requested_language_raises(monkeypatch):
    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, 0, stdout="", stderr="Failed loading language 'fra'",
        )

    monkeypatch.setattr(engine.subprocess, "run", fake_run)

    with pytest.raises(engine.pytesseract.TesseractError, match="fra"):
        engine._run_tesseract_tsv(
            "fake.bmp", "fra+eng", 3, 300, None, None,
        )


def test_osd_missing_tessdata_warning_is_specific(monkeypatch):
    messages = []
    monkeypatch.setattr(
        enhance, "log_warning",
        lambda logger, message: messages.append(message),
    )

    def missing_osd(*args, **kwargs):
        raise enhance.pytesseract.TesseractError(
            1,
            "Error opening data file .../osd.traineddata "
            "Failed loading language 'osd'",
        )

    monkeypatch.setattr(enhance.pytesseract, "image_to_osd", missing_osd)
    image = Image.new("RGB", (100, 100), "white")

    result, rotation = enhance._fix_gross_orientation(image)

    assert result is image
    assert rotation == 0
    assert any("osd.traineddata is missing" in message for message in messages)
    assert all("page too text-sparse" not in message for message in messages)
