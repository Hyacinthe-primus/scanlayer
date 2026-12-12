"""Regression tests for batch output destination validation."""

import os

import pytest
from PIL import Image
from reportlab.pdfgen import canvas

from scanlayer.cli import main as cli_main
from scanlayer.cli.dry_run import EXIT_USER_ERROR
from scanlayer.main import BatchOptions, plan_batch
from scanlayer.utils.validators import OutputPathError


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


def test_batch_multiple_images_reject_pdf_output_path(tmp_path):
    first = _make_image(tmp_path / "one.png")
    second = _make_image(tmp_path / "two.png")
    output = tmp_path / "out.pdf"

    with pytest.raises(OutputPathError, match="needs an output directory"):
        plan_batch([first, second], str(output), BatchOptions())
    assert not output.exists()


def test_multi_page_pdf_rejects_pdf_output_path(tmp_path):
    pdf = _make_pdf(tmp_path / "document.pdf", pages=2)
    output = tmp_path / "out.pdf"

    with pytest.raises(OutputPathError, match="needs an output directory"):
        plan_batch([pdf], str(output), BatchOptions(), dry_run=True)
    assert not output.exists()


def test_existing_file_as_batch_output_directory_is_rejected(tmp_path):
    first = _make_image(tmp_path / "one.png")
    second = _make_image(tmp_path / "two.png")
    output = tmp_path / "existing.pdf"
    output.write_text("not a directory", encoding="utf-8")

    with pytest.raises(OutputPathError, match="existing file"):
        plan_batch([first, second], str(output), BatchOptions())


def test_existing_batch_output_directory_is_valid(tmp_path):
    first = _make_image(tmp_path / "one.png")
    second = _make_image(tmp_path / "two.png")
    output = tmp_path / "pages"
    output.mkdir()

    plan = plan_batch([first, second], str(output), BatchOptions())

    assert len(plan.jobs) == 2
    assert {job.output_dir for job in plan.jobs} == {str(output)}
    assert {os.path.basename(job.output_path) for job in plan.jobs} == {
        "one.pdf", "two.pdf",
    }


def test_new_batch_output_directory_without_file_extension_is_valid(tmp_path):
    first = _make_image(tmp_path / "one.png")
    second = _make_image(tmp_path / "two.png")
    output = tmp_path / "converted"

    plan = plan_batch([first, second], str(output), BatchOptions())

    assert len(plan.jobs) == 2
    assert {job.output_dir for job in plan.jobs} == {str(output)}
    assert not output.exists()


def test_dry_run_and_actual_batch_output_validation_agree(tmp_path):
    first = _make_image(tmp_path / "one.png")
    second = _make_image(tmp_path / "two.png")
    output = tmp_path / "out.pdf"

    dry_code = cli_main([first, second, "-o", str(output), "--dry-run"])
    actual_code = cli_main([first, second, "-o", str(output)])

    assert dry_code == EXIT_USER_ERROR
    assert actual_code == EXIT_USER_ERROR
    assert not output.exists()


def test_single_output_file_path_remains_valid(tmp_path):
    image = _make_image(tmp_path / "one.png")
    output = tmp_path / "out.pdf"

    plan = plan_batch([image], str(output), BatchOptions())

    assert len(plan.jobs) == 1
    assert plan.jobs[0].output_path == str(output)
    assert plan.jobs[0].output_dir is None
