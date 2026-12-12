"""Regression tests for batch empty output-directory cleanup."""

from PIL import Image

from scanlayer import main as main_module
from scanlayer.main import convert_batch


def _make_image(path):
    Image.new("RGB", (80, 60), "white").save(path)
    return str(path)


def test_failed_batch_removes_new_empty_output_directory(tmp_path, monkeypatch):
    first = _make_image(tmp_path / "one.png")
    second = _make_image(tmp_path / "two.png")
    output = tmp_path / "converted"

    def fail(**kwargs):
        raise RuntimeError("conversion failed")

    monkeypatch.setattr(main_module, "convert", fail)

    result = convert_batch([first, second], str(output), batch_workers=1)

    assert result.failed == 2
    assert not output.exists()


def test_failed_batch_preserves_preexisting_empty_output_directory(
    tmp_path, monkeypatch
):
    first = _make_image(tmp_path / "one.png")
    second = _make_image(tmp_path / "two.png")
    output = tmp_path / "converted"
    output.mkdir()

    def fail(**kwargs):
        raise RuntimeError("conversion failed")

    monkeypatch.setattr(main_module, "convert", fail)

    result = convert_batch([first, second], str(output), batch_workers=1)

    assert result.failed == 2
    assert output.exists()
