"""
Final PDF construction.

Page sized to background image, background drawn with adaptive compression
(JPEG or PNG), invisible text layer overlaid word by word.
"""

from __future__ import annotations

import os
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from scanlayer import config
from scanlayer.ocr.engine import Word
from scanlayer.pdf.fonts import resolve_font
from scanlayer.utils.atomic import atomic_write
from scanlayer.utils.errors import PDFBuildError
from scanlayer.utils.logger import get_logger, log_warning, stage_timer

log = get_logger(__name__)

POINTS_PER_INCH = 72.0
INVISIBLE_RENDER_MODE = 3

_MIN_FONT_SIZE_PT = 1.0
_MAX_FONT_SIZE_PT = 400.0
_MIN_HORIZ_SCALE_PCT = 1.0
_MAX_HORIZ_SCALE_PCT = 1000.0

# Classification only needs a sample. Ambiguous samples fall back to the
# exact full-image computation, so subtle color/grayscale pages keep the
# previous behavior.
_DETECTION_MAX_DIM = 600
_AMBIGUOUS_LOW = 0.5
_AMBIGUOUS_HIGH = 2.0


def _colored_fraction(image: Image.Image) -> float:
    """Fraction of sampled pixels whose RGB saturation exceeds ~10%."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    arr = np.asarray(rgb)
    # Approximate saturation: max - min across RGB channels.
    sat = arr.max(axis=2).astype(np.int16) - arr.min(axis=2).astype(np.int16)
    return float((sat > 25).mean())


def _is_mostly_grayscale(image: Image.Image, threshold: float = None) -> bool:
    """Return True if the image is visually near-grayscale (low chrominance).

    A reduced copy handles the clear cases quickly. If the sampled fraction
    is near the threshold, the exact full-image fraction is used so borderline
    documents are not silently converted to grayscale.
    """
    if image.mode in ("L", "1"):
        return True
    threshold = threshold if threshold is not None else config.PDF_GRAYSCALE_THRESHOLD

    if max(image.size) > _DETECTION_MAX_DIM:
        sample = image.copy()
        try:
            sample.thumbnail(
                (_DETECTION_MAX_DIM, _DETECTION_MAX_DIM),
                Image.Resampling.NEAREST,
            )
            sampled_fraction = _colored_fraction(sample)
        finally:
            sample.close()
        if sampled_fraction < threshold * _AMBIGUOUS_LOW:
            log.debug(
                f"Compression detector: colored fraction {sampled_fraction:.4f} "
                f"(sampled, clearly grayscale)"
            )
            return True
        if sampled_fraction > threshold * _AMBIGUOUS_HIGH:
            log.debug(
                f"Compression detector: colored fraction {sampled_fraction:.4f} "
                f"(sampled, clearly color)"
            )
            return False

    fraction_colored = _colored_fraction(image)
    log.debug(
        f"Compression detector: colored pixel fraction = {fraction_colored:.4f} "
        f"(grayscale threshold = {threshold})"
    )
    return fraction_colored < threshold


def _is_mostly_binary(
    image: Image.Image, grayscale: Optional[Image.Image] = None,
) -> bool:
    """Detect if an image is near-binary (black text on white background).

    For near-binary content, lossless flate is smaller than JPEG. PIL's
    histogram runs in C over the 8-bit data and gives exactly the same 8-bin
    extreme fraction as the previous float32 NumPy histogram, without a
    full-image float allocation.

    ``grayscale`` may be supplied by a caller that already converted the
    image, so the full-image conversion is not repeated.
    """
    if grayscale is None:
        grayscale = image if image.mode == "L" else image.convert("L")
    hist = grayscale.histogram()
    total = grayscale.width * grayscale.height
    if total == 0:
        return False
    # np.histogram(..., bins=8, range=(0, 256)) used bins 0 and 7.
    extreme_fraction = (sum(hist[:32]) + sum(hist[-32:])) / total
    is_binary = extreme_fraction > 0.80
    log.debug(
        f"Compression detector: extreme pixel fraction = {extreme_fraction:.4f} "
        f"-> binary={'yes' if is_binary else 'no'}"
    )
    return is_binary



def _remove_temp_file(path: str) -> None:
    """Remove a temporary PDF background, tolerating Windows file locks."""
    last_error = None
    for attempt in range(4):
        try:
            os.unlink(path)
            return
        except FileNotFoundError:
            return
        except OSError as exc:
            last_error = exc
            time.sleep(0.05 * (attempt + 1))
    log_warning(
        log,
        f"Could not remove temporary PDF background {path}: {last_error}",
    )


def _as_jpeg_file(image: Image.Image, quality: int) -> str:
    """Encode the JPEG background to a temp file and return its path.

    Passing a file path to ReportLab avoids the full raw-image decode/hash
    performed for an in-memory ImageReader, and keeps the encoded bytes out
    of the Python heap. The caller deletes the file after drawImage().
    """
    fd, path = tempfile.mkstemp(prefix="scanlayer_bg_", suffix=".jpg")
    os.close(fd)
    try:
        image.convert("RGB").save(
            path, format="JPEG", quality=quality, optimize=True,
        )
    except Exception:
        _remove_temp_file(path)
        raise
    return path


def _as_lossless_reader(
    image: Image.Image, grayscale: Optional[Image.Image] = None,
) -> ImageReader:
    """Pass a PIL image directly to ReportLab for lossless flate embedding.

    ReportLab accepts RGB and L PIL images natively and flate-compresses the
    raw pixels. Pre-encoding to PNG only made ReportLab decode it again.
    """
    if _is_mostly_grayscale(image):
        if image.mode != "L":
            image = grayscale if grayscale is not None else image.convert("L")
        log.info("Background compression: lossless grayscale (flate)")
    else:
        if image.mode != "RGB":
            image = image.convert("RGB")
        log.info("Background compression: lossless RGB (flate)")
    return ImageReader(image)


@contextmanager
def _background_for_pdf(
    image: Image.Image, jpeg_quality: int,
):
    """Yield the ReportLab background argument and clean up its temp file.

    Lossless pages keep the direct PIL ImageReader path. JPEG pages use a
    file-backed DCT stream so ReportLab does not decode the image into a
    second full-resolution RGB buffer.
    """
    if config.PDF_ADAPTIVE_COMPRESSION:
        grayscale = image if image.mode == "L" else image.convert("L")
        if _is_mostly_binary(image, grayscale=grayscale):
            yield _as_lossless_reader(image, grayscale=grayscale)
            return
        # Release the grayscale buffer before JPEG encoding so the JPEG path
        # never retains an extra full-resolution image.
        del grayscale

    log.info(f"Background compression: JPEG q={jpeg_quality}")
    path = _as_jpeg_file(image, jpeg_quality)
    try:
        yield path
    finally:
        _remove_temp_file(path)


def _font_size_for_height(height_px: float, px_to_pt: float) -> float:
    """Calculate font size so a character vertically occupies height_px pixels."""
    size = height_px * px_to_pt * 0.85
    return min(max(size, _MIN_FONT_SIZE_PT), _MAX_FONT_SIZE_PT)


def _draw_word(
    c: canvas.Canvas,
    word: Word,
    px_to_pt: float,
    page_height_pt: float,
    font_name: str,
) -> None:
    """Draw an invisible word on the PDF canvas with horizontal stretching."""
    if not word.width or not word.height:
        return

    font_size = _font_size_for_height(word.height, px_to_pt)
    natural_width = c.stringWidth(word.text, font_name, font_size)
    target_width_pt = word.width * px_to_pt

    text_obj = c.beginText()
    text_obj.setTextRenderMode(INVISIBLE_RENDER_MODE)
    text_obj.setFont(font_name, font_size)

    pdf_x = word.x * px_to_pt
    pdf_y = page_height_pt - (word.y + word.height) * px_to_pt
    text_obj.setTextOrigin(pdf_x, pdf_y)

    if natural_width > 0 and target_width_pt > 0:
        h_scale = 100.0 * target_width_pt / natural_width
        h_scale = min(max(h_scale, _MIN_HORIZ_SCALE_PCT), _MAX_HORIZ_SCALE_PCT)
        text_obj.setHorizScale(h_scale)

    text_obj.textOut(word.text)
    c.drawText(text_obj)


def _validate_page_size(page_width_pt: float, page_height_pt: float, page_num: int = 1) -> None:
    """Validate PDF page size (1-14400pt per spec)."""
    if page_width_pt < 1 or page_height_pt < 1:
        raise PDFBuildError(
            f"Invalid PDF page {page_num}: {page_width_pt}x{page_height_pt}pt"
        )
    if page_width_pt > 14400 or page_height_pt > 14400:
        log_warning(
            log,
            f"PDF page {page_num} > 14400pt (PDF spec limit): "
            f"{page_width_pt}x{page_height_pt}pt, may be rejected by "
            f"some viewers."
        )


def _draw_page(
    c: canvas.Canvas,
    background: Image.Image,
    words: list[Word],
    dpi: int,
    jpeg_quality: int,
    lang: Optional[str],
    page_num: int = 1,
) -> None:
    """Draw one full page (background + text layer) onto an open canvas."""
    font_name = resolve_font(lang or config.DEFAULT_OCR_LANG)
    px_to_pt = POINTS_PER_INCH / dpi
    page_width_pt = background.width * px_to_pt
    page_height_pt = background.height * px_to_pt
    _validate_page_size(page_width_pt, page_height_pt, page_num)

    c.setPageSize((page_width_pt, page_height_pt))

    with _background_for_pdf(background, jpeg_quality) as bg_reader:
        c.drawImage(
            bg_reader, 0, 0,
            width=page_width_pt, height=page_height_pt,
            preserveAspectRatio=False,
        )

    skipped = 0
    for word in words:
        try:
            _draw_word(c, word, px_to_pt, page_height_pt, font_name)
        except Exception as exc:
            # A single failing word must not break the entire PDF.
            skipped += 1
            log_warning(
                log,
                f"Page {page_num}: word skipped in text layer: "
                f"{word.text!r} ({type(exc).__name__}: {exc})"
            )

    c.showPage()
    log.info(
        f"Page {page_num}: {len(words)} words in text layer"
        + (f", {skipped} skipped" if skipped else "")
    )


def build_searchable_pdf(
    background: Image.Image,
    words: list[Word],
    output_path: str,
    dpi: int,
    jpeg_quality: int = None,
    metadata: Optional[dict] = None,
    lang: Optional[str] = None,
) -> int:
    """Build a single-page searchable PDF. Returns size in bytes."""
    jpeg_quality = jpeg_quality if jpeg_quality is not None else config.PDF_JPEG_QUALITY
    metadata = {**config.PDF_METADATA, **(metadata or {})}

    def _write_pdf(tmp_path: str) -> None:
        c = canvas.Canvas(tmp_path)
        c.setTitle(metadata.get("title", ""))
        c.setAuthor(metadata.get("author", ""))
        c.setSubject(metadata.get("subject", ""))
        c.setCreator(metadata.get("creator", ""))
        if "keywords" in metadata and metadata["keywords"]:
            c.setKeywords(metadata["keywords"])

        _draw_page(c, background, words, dpi, jpeg_quality, lang)
        c.save()

    try:
        with stage_timer(log, "PDF build"):
            atomic_write(output_path, _write_pdf)
    except PDFBuildError:
        raise
    except OSError as exc:
        raise PDFBuildError(
            f"Could not write PDF to {output_path}: {exc}"
        ) from exc
    except Exception as exc:
        raise PDFBuildError(
            f"Unexpected failure while building the PDF: {type(exc).__name__}: {exc}"
        ) from exc

    size_bytes = os.path.getsize(output_path)
    log.info(f"PDF generated: {size_bytes / 1024:.1f} KB, 1 page")
    return size_bytes


@dataclass
class PageInput:
    """One page's worth of content for `build_searchable_pdf_multipage`."""
    background: Image.Image
    words: list[Word]
    dpi: int
    lang: Optional[str] = None


def build_searchable_pdf_multipage(
    pages: list[PageInput],
    output_path: str,
    jpeg_quality: int = None,
    metadata: Optional[dict] = None,
) -> int:
    """Build a multi-page searchable PDF from several OCR'd pages.

    Returns size in bytes. Raises PDFBuildError if pages is empty.
    """
    if not pages:
        raise PDFBuildError("build_searchable_pdf_multipage() called with 0 pages.")

    jpeg_quality = jpeg_quality if jpeg_quality is not None else config.PDF_JPEG_QUALITY
    metadata = {**config.PDF_METADATA, **(metadata or {})}

    def _write_pdf(tmp_path: str) -> None:
        c = canvas.Canvas(tmp_path)
        c.setTitle(metadata.get("title", ""))
        c.setAuthor(metadata.get("author", ""))
        c.setSubject(metadata.get("subject", ""))
        c.setCreator(metadata.get("creator", ""))
        if "keywords" in metadata and metadata["keywords"]:
            c.setKeywords(metadata["keywords"])

        for i, page in enumerate(pages, start=1):
            _draw_page(
                c, page.background, page.words, page.dpi,
                jpeg_quality, page.lang, page_num=i,
            )
        c.save()

    try:
        with stage_timer(log, f"PDF build ({len(pages)} pages)"):
            atomic_write(output_path, _write_pdf)
    except PDFBuildError:
        raise
    except OSError as exc:
        raise PDFBuildError(
            f"Could not write PDF to {output_path}: {exc}"
        ) from exc
    except Exception as exc:
        raise PDFBuildError(
            f"Unexpected failure while building the multi-page PDF: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    size_bytes = os.path.getsize(output_path)
    log.info(f"PDF generated: {size_bytes / 1024:.1f} KB, {len(pages)} pages")
    return size_bytes
