"""Atomic output-write regression tests."""

import builtins
import os
import stat
import sys
import threading
from pathlib import Path

import pytest
from PIL import Image

from scanlayer import main as main_module
from scanlayer.pdf import builder
from scanlayer.pdf.builder import PageInput, build_searchable_pdf
from scanlayer.utils.atomic import atomic_write
from scanlayer.utils.errors import PDFBuildError


def _write_bytes(path, data):
    with open(path, "wb") as fh:
        fh.write(data)


def _temps(directory):
    return [
        path for path in Path(directory).iterdir()
        if path.name.startswith(".scanlayer-")
    ]


def _sentinel(path, data=b"SENTINEL"):
    path.write_bytes(data)
    return data


class _FailingCanvas:
    def __init__(self, path):
        self.path = path

    def __getattr__(self, name):
        return lambda *args, **kwargs: None

    def save(self):
        Path(self.path).write_bytes(b"PARTIAL-PDF")
        raise OSError("disk full")


def test_atomic_failure_preserves_existing_and_removes_temp(tmp_path):
    target = tmp_path / "out.txt"
    before = _sentinel(target)

    with pytest.raises(OSError, match="mid-write"):
        atomic_write(
            str(target),
            lambda tmp: (
                _write_bytes(tmp, b"PARTIAL"),
                (_ for _ in ()).throw(OSError("mid-write")),
            ),
        )

    assert target.read_bytes() == before
    assert _temps(tmp_path) == []


def test_atomic_keyboard_interrupt_cleans_temp(tmp_path):
    target = tmp_path / "out.txt"
    before = _sentinel(target)

    def interrupt(tmp):
        _write_bytes(tmp, b"PARTIAL")
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        atomic_write(str(target), interrupt)

    assert target.read_bytes() == before
    assert _temps(tmp_path) == []


def test_atomic_success_replaces_existing(tmp_path):
    target = tmp_path / "out.txt"
    _sentinel(target)

    atomic_write(str(target), lambda tmp: _write_bytes(tmp, b"COMPLETE"))

    assert target.read_bytes() == b"COMPLETE"
    assert _temps(tmp_path) == []


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode bits")
def test_atomic_preserves_existing_mode(tmp_path):
    target = tmp_path / "out.txt"
    target.write_bytes(b"OLD")
    os.chmod(target, 0o640)

    atomic_write(str(target), lambda tmp: _write_bytes(tmp, b"NEW"))

    assert stat.S_IMODE(target.stat().st_mode) == 0o640


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode bits")
def test_atomic_new_file_uses_open_mode(tmp_path):
    probe = tmp_path / "probe.txt"
    with open(probe, "w", encoding="utf-8"):
        pass
    expected = stat.S_IMODE(probe.stat().st_mode)
    probe.unlink()
    target = tmp_path / "new.txt"

    atomic_write(str(target), lambda tmp: _write_bytes(tmp, b"NEW"))

    assert stat.S_IMODE(target.stat().st_mode) == expected


@pytest.mark.skipif(sys.platform != "win32", reason="Windows locking")
def test_atomic_locked_target_preserves_file(tmp_path):
    import msvcrt

    target = tmp_path / "locked.txt"
    before = _sentinel(target)
    handle = open(target, "r+b")
    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    try:
        with pytest.raises(PermissionError):
            atomic_write(str(target), lambda tmp: _write_bytes(tmp, b"NEW"))
    finally:
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        handle.close()

    assert target.read_bytes() == before
    assert _temps(tmp_path) == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows read-only")
def test_atomic_readonly_target_preserves_file(tmp_path):
    target = tmp_path / "readonly.txt"
    before = _sentinel(target)
    os.chmod(target, stat.S_IREAD)
    try:
        with pytest.raises(PermissionError):
            atomic_write(str(target), lambda tmp: _write_bytes(tmp, b"NEW"))
    finally:
        os.chmod(target, stat.S_IWRITE | stat.S_IREAD)

    assert target.read_bytes() == before
    assert _temps(tmp_path) == []


def test_atomic_symlink_preserves_link_and_updates_target(tmp_path):
    real = tmp_path / "real.txt"
    real.write_bytes(b"OLD")
    link = tmp_path / "link.txt"
    try:
        link.symlink_to(real)
    except OSError:
        pytest.skip("symlinks are not available")

    atomic_write(str(link), lambda tmp: _write_bytes(tmp, b"NEW"))

    assert link.is_symlink()
    assert real.read_bytes() == b"NEW"


def test_atomic_parallel_writers_to_distinct_targets(tmp_path):
    targets = [tmp_path / f"parallel-{index}.txt" for index in range(4)]

    def write(index):
        atomic_write(
            str(targets[index]),
            lambda tmp: _write_bytes(tmp, f"PAYLOAD-{index}".encode()),
        )

    threads = [threading.Thread(target=write, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    for index, target in enumerate(targets):
        assert target.read_bytes() == f"PAYLOAD-{index}".encode()
    assert _temps(tmp_path) == []


def test_atomic_long_output_name_works(tmp_path):
    target = tmp_path / ("x" * 120 + ".txt")

    atomic_write(str(target), lambda tmp: _write_bytes(tmp, b"CONTENT"))

    assert target.read_bytes() == b"CONTENT"
    assert _temps(tmp_path) == []


def test_batch_style_half_failure_leaves_earlier_output(tmp_path):
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    second_before = _sentinel(second)

    atomic_write(str(first), lambda tmp: _write_bytes(tmp, b"FIRST"))
    with pytest.raises(OSError, match="second"):
        atomic_write(
            str(second),
            lambda tmp: (
                _write_bytes(tmp, b"PARTIAL"),
                (_ for _ in ()).throw(OSError("second failed")),
            ),
        )

    assert first.read_bytes() == b"FIRST"
    assert second.read_bytes() == second_before


@pytest.mark.parametrize("fmt", ["txt", "json", "tsv", "hocr"])
def test_text_export_failure_preserves_existing(tmp_path, monkeypatch, fmt):
    target = tmp_path / f"out.{fmt}"
    before = _sentinel(target)
    real_open = builtins.open

    class FailingFile:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.handle.close()

        def write(self, data):
            self.handle.write(data[:8])
            self.handle.flush()
            raise OSError("disk full")

    def failing_open(path, mode="r", *args, **kwargs):
        handle = real_open(path, mode, *args, **kwargs)
        if "w" in mode and str(path).endswith(".tmp"):
            return FailingFile(handle)
        return handle

    monkeypatch.setattr(builtins, "open", failing_open)
    with pytest.raises(OSError, match="disk full"):
        main_module._write_export(
            fmt, [], str(target), 0.0, None, "eng", 1, 1, "x",
        )

    assert target.read_bytes() == before
    assert _temps(tmp_path) == []


@pytest.mark.parametrize(
    "func,pages",
    [
        ("single", None),
        ("merge", 1),
    ],
)
def test_pdf_failure_preserves_existing(tmp_path, monkeypatch, func, pages):
    target = tmp_path / "out.pdf"
    before = _sentinel(target)
    monkeypatch.setattr(builder.canvas, "Canvas", _FailingCanvas)
    monkeypatch.setattr(builder, "_draw_page", lambda *args, **kwargs: None)

    with pytest.raises(PDFBuildError):
        if func == "single":
            build_searchable_pdf(
                Image.new("RGB", (100, 100), "white"), [], str(target), 300,
            )
        else:
            builder.build_searchable_pdf_multipage(
                [PageInput(Image.new("RGB", (100, 100), "white"), [], 300)],
                str(target),
            )

    assert target.read_bytes() == before
    assert _temps(tmp_path) == []


def test_debug_image_failure_preserves_existing(tmp_path, monkeypatch):
    target = tmp_path / "debug_debug.png"
    before = _sentinel(target)

    class FailingImage:
        def save(self, path, **kwargs):
            Path(path).write_bytes(b"PARTIAL-PNG")
            raise OSError("disk full")

    monkeypatch.setattr(
        main_module, "build_debug_image", lambda *args, **kwargs: FailingImage(),
    )
    result = type("Result", (), {
        "orientation_correction_skipped": False,
        "manual_rotation_applied": None,
        "deskew_angle_applied": 0.0,
        "exif_orientation_applied": 1,
        "gross_rotation_applied": 0,
    })()
    with pytest.raises(OSError, match="disk full"):
        main_module._write_debug_image(
            str(tmp_path / "debug"), Image.new("RGB", (10, 10), "white"),
            [], 3, 90.0, "eng", result,
        )

    assert target.read_bytes() == before
    assert _temps(tmp_path) == []
