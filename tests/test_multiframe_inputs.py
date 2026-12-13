"""Regression tests for multi-frame TIFF and animated GIF inputs."""

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader

from scanlayer import main as main_module
from scanlayer.cli import main as cli_main
from scanlayer.main import (
    BatchOptions,
    _image_frame_info,
    convert,
    convert_batch,
    convert_merge,
    plan_batch,
)
from scanlayer.utils.validators import InputFileError, OutputPathError

from .conftest import requires_tesseract

_FONT = ImageFont.truetype(
    str(Path(main_module.__file__).parent / "fonts" / "DejaVuSans.ttf"), 54,
)


def _frame(text):
    image = Image.new("RGB", (700, 240), "white")
    ImageDraw.Draw(image).text((30, 70), text, fill="black", font=_FONT)
    return image


def _save_tiff(path, frames, dpi=None):
    if dpi is not None:
        from PIL import TiffImagePlugin

        for frame, value in zip(frames, dpi):
            frame.tag_v2 = TiffImagePlugin.ImageFileDirectory_v2()
            frame.tag_v2[282] = value
            frame.tag_v2[283] = value
            frame.tag_v2[296] = 2
    frames[0].save(path, save_all=True, append_images=frames[1:])
    return str(path)


def _save_gif(path, frames, *, disposal=2, transparency=None):
    kwargs = dict(
        save_all=True, append_images=frames[1:], duration=150, loop=0,
        disposal=disposal,
    )
    if transparency is not None:
        kwargs["transparency"] = transparency
    frames[0].save(path, **kwargs)
    return str(path)


def _pdf_pages(path):
    return [page.extract_text() or "" for page in PdfReader(str(path)).pages]


def _page_size(path, index=0):
    page = PdfReader(str(path)).pages[index]
    return float(page.mediabox.width), float(page.mediabox.height)


def test_frame_info_single_and_multi(tmp_path):
    single = _save_tiff(tmp_path / "single.tiff", [_frame("ALPHA")])
    multi = _save_tiff(
        tmp_path / "multi.tiff", [_frame("ALPHA"), _frame("BRAVO")],
    )
    gif = _save_gif(
        tmp_path / "multi.gif", [_frame("ALPHA"), _frame("BRAVO")],
    )

    assert _image_frame_info(single).n_frames == 1
    assert _image_frame_info(single).is_animated is False
    assert _image_frame_info(multi).n_frames == 2
    assert _image_frame_info(multi).is_animated is True
    assert _image_frame_info(gif).n_frames == 2
    assert _image_frame_info(gif).is_animated is True


def test_single_frame_tiff_keeps_single_output(tmp_path):
    source = _save_tiff(tmp_path / "scan.tiff", [_frame("ALPHA")])

    plan = plan_batch([source], None, BatchOptions())

    assert len(plan.jobs) == 1
    assert plan.jobs[0].frame_number is None
    assert plan.jobs[0].output_path.endswith("scan.pdf")


@requires_tesseract
def test_single_frame_tiff_still_converts_to_one_output(tmp_path):
    source = _save_tiff(tmp_path / "scan.tiff", [_frame("ALPHA")])

    result = convert_batch(
        [source], None, lang="eng", orientation="none",
        output_format="pdf", batch_workers=1,
    )

    assert result.ok
    assert (tmp_path / "scan.pdf").exists()
    assert not (tmp_path / "scan_p1.pdf").exists()


@requires_tesseract
def test_multi_frame_tiff_batch_outputs_one_pdf_per_frame(tmp_path):
    frames = [_frame("ALPHA"), _frame("BRAVO"), _frame("CHARLIE")]
    path = tmp_path / "scan.tiff"
    _save_tiff(path, frames)
    out = tmp_path / "out"

    result = convert_batch(
        [str(path)], str(out), lang="eng", orientation="none",
        output_format="pdf", batch_workers=1,
    )

    assert result.ok
    assert sorted(p.name for p in out.iterdir()) == [
        "scan_p1.pdf", "scan_p2.pdf", "scan_p3.pdf",
    ]
    texts = [
        " ".join(_pdf_pages(out / f"scan_p{i}.pdf")).upper()
        for i in range(1, 4)
    ]
    assert "ALPHA" in texts[0]
    assert "BRAVO" in texts[1]
    assert "CHARLIE" in texts[2]


@requires_tesseract
def test_json_output_is_one_file_per_frame(tmp_path):
    source = _save_tiff(
        tmp_path / "scan.tiff", [_frame("ALPHA"), _frame("BRAVO")],
    )
    out = tmp_path / "json"

    result = convert_batch(
        [source], str(out), lang="eng", orientation="none",
        output_format="json", batch_workers=1,
    )

    assert result.ok
    first = json.loads((out / "scan_p1.json").read_text())
    second = json.loads((out / "scan_p2.json").read_text())
    assert "ALPHA" in first["text"].upper()
    assert "BRAVO" in second["text"].upper()


@requires_tesseract
def test_direct_convert_merge_includes_all_frames_in_order(tmp_path):
    tiff = _save_tiff(
        tmp_path / "first.tiff",
        [_frame("AAA"), _frame("BBB"), _frame("CCC")],
    )
    second = _save_tiff(
        tmp_path / "second.tiff", [_frame("DDD"), _frame("EEE")],
    )
    out = tmp_path / "merged.pdf"

    result = convert_merge(
        [tiff, second], str(out), lang="eng", orientation="none", workers=1,
    )

    texts = [" ".join(text.upper().split()) for text in _pdf_pages(out)]
    assert len(texts) == 5
    assert result.words_count > 0
    for token, text in zip(["AAA", "BBB", "CCC", "DDD", "EEE"], texts):
        assert token in text


@requires_tesseract
def test_convert_batch_merge_includes_all_frames(tmp_path):
    first = _save_tiff(
        tmp_path / "first.tiff", [_frame("AAA"), _frame("BBB")],
    )
    second = _save_tiff(
        tmp_path / "second.tiff", [_frame("CCC"), _frame("DDD")],
    )
    out = tmp_path / "merged.pdf"

    result = convert_batch(
        [first, second], str(out), merge=True, lang="eng",
        orientation="none", batch_workers=1,
    )

    assert result.ok
    texts = [" ".join(text.upper().split()) for text in _pdf_pages(out)]
    assert len(texts) == 4
    for token, text in zip(["AAA", "BBB", "CCC", "DDD"], texts):
        assert token in text


@requires_tesseract
def test_cli_merge_includes_all_frames(tmp_path):
    source = _save_tiff(
        tmp_path / "scan.tiff", [_frame("ALPHA"), _frame("BRAVO")],
    )
    out = tmp_path / "cli-merged.pdf"

    code = cli_main([
        source, "-o", str(out), "--merge", "--lang", "eng",
        "--orientation", "none",
    ])

    assert code == 0
    assert len(_pdf_pages(out)) == 2


@requires_tesseract
def test_direct_convert_rejects_multi_frame(tmp_path):
    source = _save_tiff(
        tmp_path / "scan.tiff", [_frame("ALPHA"), _frame("BRAVO")],
    )
    out = tmp_path / "out.pdf"

    with pytest.raises(InputFileError, match="multi-frame|frame image"):
        convert(source, str(out), lang="eng", orientation="none")

    assert not out.exists()


@requires_tesseract
def test_dry_run_counts_frames_without_processing(tmp_path, monkeypatch):
    source = _save_tiff(
        tmp_path / "scan.tiff",
        [_frame("ALPHA"), _frame("BRAVO"), _frame("CHARLIE")],
    )
    out = tmp_path / "out"
    calls = []
    monkeypatch.setattr(
        main_module, "preprocess", lambda *a, **k: calls.append("preprocess"),
    )
    monkeypatch.setattr(
        main_module, "extract_words", lambda *a, **k: calls.append("ocr"),
    )

    plan = plan_batch(
        [source], str(out), BatchOptions(output_format="pdf"), dry_run=True,
    )
    code = cli_main([
        source, "-o", str(out), "--format", "pdf", "--lang", "eng",
        "--dry-run",
    ])

    assert len(plan.jobs) == 3
    assert code == 0
    assert calls == []
    assert not out.exists()


@requires_tesseract
def test_frame_specific_dpi_is_used_per_frame(tmp_path):
    source = _save_tiff(
        tmp_path / "dpi.tiff", [_frame("ALPHA"), _frame("BRAVO")],
        dpi=(200, 400),
    )
    out = tmp_path / "out"

    result = convert_batch(
        [source], str(out), lang="eng", orientation="none",
        output_format="pdf", batch_workers=1,
    )

    assert result.ok
    first = _page_size(out / "dpi_p1.pdf")
    second = _page_size(out / "dpi_p2.pdf")
    assert first[0] > second[0]
    assert first[1] > second[1]


@requires_tesseract
def test_frame_specific_exif_is_applied_per_frame(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    numpy = pytest.importorskip("numpy")
    source = tmp_path / "exif.tiff"
    first = numpy.asarray(_frame("ALPHA"))
    second = numpy.asarray(_frame("BRAVO"))
    tifffile.imwrite(
        source, first, photometric="rgb",
        extratags=[(274, "H", 1, 1, False)],
    )
    tifffile.imwrite(
        source, second, photometric="rgb", append=True,
        extratags=[(274, "H", 1, 6, False)],
    )
    out = tmp_path / "out"

    result = convert_batch(
        [str(source)], str(out), lang="eng", orientation=None,
        output_format="pdf", batch_workers=1,
    )

    assert result.ok
    first_size = _page_size(out / "exif_p1.pdf")
    second_size = _page_size(out / "exif_p2.pdf")
    assert pytest.approx(first_size[0]) == second_size[1]
    assert pytest.approx(first_size[1]) == second_size[0]


@requires_tesseract
def test_static_gif_with_transparency_still_converts(tmp_path):
    frame = Image.new("P", (700, 240), 0)
    frame.putpalette([255, 255, 255, 0, 0, 0] + [0, 0, 0] * 254)
    ImageDraw.Draw(frame).text((30, 70), "STATIC", fill=1, font=_FONT)
    source = tmp_path / "static.gif"
    frame.save(source, transparency=0)

    result = convert_batch(
        [str(source)], None, lang="eng", orientation="none",
        output_format="pdf", batch_workers=1,
    )

    assert result.ok
    assert "STATIC" in " ".join(_pdf_pages(tmp_path / "static.pdf")).upper()


@requires_tesseract
def test_animated_gif_plan_rejected_before_jobs(tmp_path):
    source = _save_gif(
        tmp_path / "anim.gif", [_frame("ALPHA"), _frame("BRAVO")],
        disposal=2, transparency=None,
    )

    with pytest.raises(InputFileError, match="Animated GIF"):
        plan_batch([source], str(tmp_path / "out"), BatchOptions())


@requires_tesseract
def test_animated_gif_direct_convert_rejected(tmp_path):
    source = _save_gif(
        tmp_path / "anim.gif", [_frame("ALPHA"), _frame("BRAVO")],
    )
    out = tmp_path / "out.pdf"

    with pytest.raises(InputFileError, match="Animated GIF"):
        convert(source, str(out), lang="eng", orientation="none")

    assert not out.exists()


@requires_tesseract
def test_animated_gif_direct_merge_rejected(tmp_path):
    source = _save_gif(
        tmp_path / "anim.gif", [_frame("ALPHA"), _frame("BRAVO")],
    )
    out = tmp_path / "merged.pdf"

    with pytest.raises(InputFileError, match="Animated GIF"):
        convert_merge(
            [source], str(out), lang="eng", orientation="none",
        )

    assert not out.exists()


@requires_tesseract
def test_animated_gif_cli_rejected_before_processing(tmp_path, monkeypatch):
    source = _save_gif(
        tmp_path / "anim.gif", [_frame("ALPHA"), _frame("BRAVO")],
    )
    out = tmp_path / "out.pdf"
    calls = []
    monkeypatch.setattr(
        main_module, "preprocess", lambda *a, **k: calls.append("preprocess"),
    )
    monkeypatch.setattr(
        main_module, "extract_words", lambda *a, **k: calls.append("ocr"),
    )

    code = cli_main([
        source, "-o", str(out), "--format", "pdf", "--lang", "eng",
        "--orientation", "none",
    ])

    assert code == 1
    assert calls == []
    assert not out.exists()


def test_frame_jobs_keep_output_collision_detection(tmp_path):
    source = _save_tiff(
        tmp_path / "scan.tiff", [_frame("ALPHA"), _frame("BRAVO")],
    )
    colliding = tmp_path / "scan_p1.jpg"
    Image.new("RGB", (700, 240), "white").save(colliding)

    with pytest.raises(OutputPathError, match="collision"):
        plan_batch([source, str(colliding)], None, BatchOptions())


@requires_tesseract
def test_malformed_multiframe_input_fails_without_output(tmp_path):
    good = _save_gif(
        tmp_path / "good.gif", [_frame("ALPHA"), _frame("BRAVO")],
    )
    bad = tmp_path / "bad.gif"
    bad.write_bytes(Path(good).read_bytes()[:200])
    out = tmp_path / "out"

    result = convert_batch(
        [str(bad)], str(out), lang="eng", orientation="none",
        output_format="pdf", batch_workers=1,
    )

    assert result.failed == 1
    assert not out.exists()
