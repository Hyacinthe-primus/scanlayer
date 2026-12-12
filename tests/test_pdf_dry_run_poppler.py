"""Regression tests for Poppler preflight in dry-run PDF jobs."""

import logging
import shutil

from PIL import Image
from reportlab.pdfgen import canvas

from scanlayer.cli import dry_run as dry_run_module
from scanlayer.cli import main as cli_main
from scanlayer.cli.dry_run import EXIT_ENV_ERROR, EXIT_OK
from scanlayer.main import convert_batch
from scanlayer.utils import validators
from scanlayer.utils.validators import DependencyError, validate_pdf_rasterizer


def _make_pdf(path, pages=2):
    c = canvas.Canvas(str(path))
    for index in range(pages):
        c.drawString(30, 100, f"PDF PAGE {index + 1}")
        c.showPage()
    c.save()
    return str(path)


def _make_image(path):
    Image.new("RGB", (80, 60), "white").save(path)
    return str(path)


def _fake_which(real_which, executable="pdftoppm", found=True):
    def which(name):
        if name == executable:
            return "C:/fake/poppler/pdftoppm.exe" if found else None
        return real_which(name)
    return which


def _disable_tesseract_preflight(monkeypatch):
    monkeypatch.setattr(
        dry_run_module, "validate_tesseract_languages", lambda lang=None: None,
    )


def test_pdf_dry_run_fails_when_poppler_missing(tmp_path, monkeypatch):
    pdf = _make_pdf(tmp_path / "document.pdf", pages=1)
    output = tmp_path / "pages"
    _disable_tesseract_preflight(monkeypatch)
    monkeypatch.setattr(
        validators.shutil, "which",
        _fake_which(shutil.which, found=False),
    )

    code = cli_main([pdf, "-o", str(output), "--dry-run"])

    assert code == EXIT_ENV_ERROR
    assert not output.exists()


def test_pdf_dry_run_succeeds_when_dependencies_are_available(
    tmp_path, monkeypatch
):
    pdf = _make_pdf(tmp_path / "document.pdf")
    output = tmp_path / "pages"
    _disable_tesseract_preflight(monkeypatch)
    monkeypatch.setattr(
        validators.shutil, "which",
        _fake_which(shutil.which, found=True),
    )

    code = cli_main([pdf, "-o", str(output), "--dry-run"])

    assert code == EXIT_OK
    assert not output.exists()


def test_pdf_dry_run_does_not_warn_about_pdf_extension(
    tmp_path, monkeypatch, caplog
):
    pdf = _make_pdf(tmp_path / "document.pdf")
    output = tmp_path / "pages"
    _disable_tesseract_preflight(monkeypatch)
    monkeypatch.setattr(
        validators.shutil, "which",
        _fake_which(shutil.which, found=True),
    )

    with caplog.at_level(logging.WARNING):
        code = cli_main([pdf, "-o", str(output), "--dry-run"])

    assert code == EXIT_OK
    assert "not in the supported list" not in caplog.text


def test_missing_poppler_matches_dry_run_and_actual_conversion(
    tmp_path, monkeypatch
):
    pdf = _make_pdf(tmp_path / "document.pdf", pages=1)
    output = tmp_path / "pages"
    monkeypatch.setattr(
        validators.shutil, "which",
        _fake_which(shutil.which, found=False),
    )

    dry_code = cli_main([pdf, "-o", str(output), "--dry-run"])
    result = convert_batch([pdf], str(output), batch_workers=1)

    assert dry_code == EXIT_ENV_ERROR
    assert result.failed == 1
    failure = result.failure_exceptions[0][1]
    assert isinstance(failure, DependencyError)
    assert "poppler" in str(failure)


def test_image_dry_run_does_not_require_poppler(tmp_path, monkeypatch):
    image = _make_image(tmp_path / "page.png")
    output = tmp_path / "page.pdf"
    monkeypatch.setattr(
        validators.shutil, "which",
        _fake_which(shutil.which, found=False),
    )
    monkeypatch.setattr(
        dry_run_module, "validate_tesseract_languages", lambda lang=None: None,
    )

    code = cli_main([image, "-o", str(output), "--dry-run"])

    assert code == EXIT_OK


def test_validate_pdf_rasterizer_returns_executable(monkeypatch):
    monkeypatch.setattr(
        validators.shutil, "which",
        _fake_which(shutil.which, found=True),
    )
    assert validate_pdf_rasterizer().endswith("pdftoppm.exe")
