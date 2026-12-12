"""
Input and runtime environment validation.

Centralizes pre-checks to fail early with clear messages when prerequisites
are missing. Each validator raises a specific ValidationError subclass.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Iterable, Optional

from scanlayer import config
from scanlayer.utils.logger import get_logger

log = get_logger(__name__)


class ValidationError(Exception):
    """Base for user-facing validation errors with actionable messages."""


class InputFileError(ValidationError):
    """The input file does not exist, is not readable, or has an unsupported format."""


class OutputPathError(ValidationError):
    """The output path is invalid (parent directory missing,
    insufficient permissions, etc.)."""


class TesseractEnvironmentError(ValidationError):
    """Tesseract is missing, not found on PATH, or its tessdata is missing."""


class DependencyError(ValidationError):
    """A required Python dependency is not installed or broken."""


POPPLER_REQUIRED_MESSAGE = (
    "PDF input requires poppler-utils (the 'pdftoppm'/'pdfinfo' "
    "binaries) on PATH. 'pip install pdf2image' alone is not "
    "enough, poppler is a separate system package "
    "(apt install poppler-utils / brew install poppler / "
    "download poppler for Windows and add it to PATH)."
)


def validate_pdf_rasterizer() -> str:
    """Return pdftoppm if available, else raise an actionable error.

    Poppler page counting may be bypassed by the optional pypdf fast path,
    but actual PDF conversion always needs the rasterizer.
    """
    executable = shutil.which("pdftoppm")
    if executable is None:
        raise DependencyError(POPPLER_REQUIRED_MESSAGE)
    return executable


SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp",
    ".gif", ".webp", ".jp2", ".j2k",
}

OUTPUT_FORMAT_EXTENSIONS = {".pdf", ".txt", ".json", ".tsv", ".hocr"}
CONTRADICTORY_OUTPUT_EXTENSIONS = (
    OUTPUT_FORMAT_EXTENSIONS | SUPPORTED_IMAGE_EXTENSIONS
)

_LANGUAGE_LIST_CACHE: dict[tuple[str, Optional[str]], frozenset[str]] = {}
_LANGUAGE_LIST_CACHE_LOCK = threading.Lock()
_LANGUAGE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_./\\-]+$")


def validate_input_file(path: str, *, allow_pdf: bool = False) -> str:
    """Check that the input file exists, is readable, and has a recognized extension.

    ``allow_pdf`` is for PDF page jobs, where poppler handles the input and
    the image-extension warning would be misleading. It does not make PDFs
    valid inputs for the image-only converter.

    Returns the resolved absolute path. Raises InputFileError on failure.
    """
    if not path or not isinstance(path, str):
        raise InputFileError("No input path provided.")

    p = Path(path).expanduser()
    if not p.exists():
        raise InputFileError(
            f"Input file does not exist: {path}\n"
            f"Check the path and make sure you are in the correct directory."
        )
    if not p.is_file():
        raise InputFileError(
            f"The specified path is not a file: {path}"
        )
    if os.access(p, os.R_OK) is False:
        raise InputFileError(
            f"Input file is not readable (permissions): {path}"
        )

    ext = p.suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS and not (
        allow_pdf and ext == ".pdf"
    ):
        log.warning(
            f"Extension '{ext}' not in the supported list "
            f"({', '.join(sorted(SUPPORTED_IMAGE_EXTENSIONS))}). "
            f"Attempting anyway, Pillow will reject if the format is unknown."
        )

    if p.stat().st_size == 0:
        raise InputFileError(f"Input file is empty: {path}")

    return str(p.resolve())


def _resolved_path_key(path: str) -> str:
    try:
        expanded = os.path.expanduser(os.fspath(path))
        return os.path.normcase(
            os.path.realpath(os.path.abspath(expanded))
        )
    except (TypeError, OSError):
        return os.path.normcase(os.path.abspath(os.fspath(path)))


def validate_output_extension(path: str, expected_ext: str) -> None:
    """Reject a known output/image extension that contradicts the format."""
    ext = Path(path).suffix.lower()
    expected = expected_ext.lower()
    if ext not in CONTRADICTORY_OUTPUT_EXTENSIONS or ext == expected:
        return

    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        detail = "an image input extension"
    else:
        detail = "a different output format extension"
    raise OutputPathError(
        f"Output path has a contradictory extension: {path!r} ends in "
        f"{ext!r} ({detail}), but the requested output format is "
        f"{expected.lstrip('.')}. Use a {expected} path or change the "
        f"requested output format."
    )


def validate_output_not_input(
    output_path: str, input_paths: Iterable[str], *,
    label: str = "Output path",
) -> None:
    """Raise if an output path resolves to any input file."""
    if isinstance(input_paths, (str, os.PathLike)):
        input_paths = [input_paths]

    output_key = _resolved_path_key(output_path)
    for input_path in input_paths:
        if not input_path:
            continue
        if output_key == _resolved_path_key(input_path):
            raise OutputPathError(
                f"{label} resolves to an input file: {output_path!r} -> "
                f"{input_path!r}. Refusing to overwrite an input; choose "
                f"a different output path."
            )
        try:
            if os.path.exists(output_path) and os.path.samefile(
                output_path, input_path,
            ):
                raise OutputPathError(
                    f"{label} resolves to an input file: {output_path!r} -> "
                    f"{input_path!r}. Refusing to overwrite an input; choose "
                    f"a different output path."
                )
        except (OSError, ValueError):
            pass


def validate_output_path(
    path: str, expected_ext: str = ".pdf",
    input_paths: Optional[Iterable[str]] = None,
) -> str:
    """Check that the output path is valid (parent exists, is writable).

    Returns the resolved absolute path. Known contradictory output/image
    extensions and output paths that resolve to an input file raise
    OutputPathError. Unknown or missing extensions only log a warning since
    the file is still written in the requested format.
    """
    if not path or not isinstance(path, str):
        raise OutputPathError("No output path provided.")

    p = Path(path).expanduser()
    if p.exists() and p.is_dir():
        raise OutputPathError(
            f"The output path points to a directory, not a file: {path}"
        )

    parent = p.parent
    if not parent.exists():
        raise OutputPathError(
            f"Parent directory of the output file does not exist: {parent}\n"
            f"Create it first, or fix the output path."
        )
    if os.access(parent, os.W_OK) is False:
        raise OutputPathError(
            f"Output directory is not writable: {parent}"
        )

    ext = p.suffix.lower()
    validate_output_extension(path, expected_ext)
    if input_paths:
        validate_output_not_input(path, input_paths)
    if ext != expected_ext.lower():
        log.warning(
            f"Output path does not have the {expected_ext} extension "
            f"('{ext}'). The file will still be written in the "
            f"requested format, but the extension is misleading."
        )

    return str(p.resolve())


def validate_tesseract_environment() -> None:
    """Check that Tesseract is installed and tessdata is available.

    Raises TesseractEnvironmentError with an actionable message if not.
    """
    cmd = config.TESSERACT_CMD

    if cmd not in ("tesseract",):
        if not os.path.exists(cmd):
            raise TesseractEnvironmentError(
                f"Tesseract not found at the configured location: {cmd}\n"
                f"Check config.DEV_TESSERACT_OVERRIDE, the "
                f"TESSERACT_CMD environment variable, or scanlayer.configure().\n"
                f"Install Tesseract via your package manager "
                f"(apt install tesseract-ocr / brew install tesseract), "
                f"or the Tesseract installer on Windows."
            )
        if not os.access(cmd, os.X_OK):
            raise TesseractEnvironmentError(
                f"Tesseract is not executable: {cmd} (permissions)"
            )
    else:
        resolved = shutil.which("tesseract")
        if resolved is None:
            raise TesseractEnvironmentError(
                "Tesseract not found on the system PATH.\n"
                "Install Tesseract via your package manager "
                "(apt install tesseract-ocr / brew install tesseract / "
                "or download the tesseract-ocr installer on Windows).\n"
                "Or override the path via the TESSERACT_CMD=/path/to/tesseract "
                "environment variable."
            )

    if config.TESSDATA_DIR:
        td = Path(config.TESSDATA_DIR)
        if not td.exists():
            raise TesseractEnvironmentError(
                f"Configured tessdata directory does not exist: {td}"
            )


def _hidden_console_kwargs() -> dict:
    """Match the OCR subprocess hidden-console behavior on Windows."""
    if sys.platform != "win32":
        return {}
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE
    return {"startupinfo": startupinfo}


def _language_cache_key() -> tuple[str, Optional[str]]:
    return (config.TESSERACT_CMD, config.TESSDATA_DIR)


def _parse_language_list(text: str) -> frozenset[str]:
    return frozenset(
        line.strip()
        for line in text.splitlines()
        if _LANGUAGE_TOKEN_RE.match(line.strip())
    )


def _list_tesseract_languages() -> frozenset[str]:
    """Run ``tesseract --list-langs`` with the configured executable/tessdata."""
    cmd = [config.TESSERACT_CMD, "--list-langs"]
    if config.TESSDATA_DIR:
        cmd.extend(["--tessdata-dir", config.TESSDATA_DIR])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=config.OCR_TIMEOUT_SECONDS,
            **_hidden_console_kwargs(),
        )
    except FileNotFoundError as exc:
        raise TesseractEnvironmentError(
            f"Tesseract not found while checking language packs: "
            f"{config.TESSERACT_CMD}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise TesseractEnvironmentError(
            f"Timed out after {config.OCR_TIMEOUT_SECONDS}s while listing "
            f"Tesseract languages with {config.TESSERACT_CMD}."
        ) from exc

    detail = (proc.stderr or proc.stdout or "").strip()
    if proc.returncode != 0:
        raise TesseractEnvironmentError(
            f"Could not list installed Tesseract languages "
            f"(exit code {proc.returncode}): {detail}"
        )

    languages = _parse_language_list(proc.stdout or "")
    if not languages:
        # A few Tesseract builds print the list on stderr instead.
        languages = _parse_language_list(proc.stderr or "")
    if not languages:
        raise TesseractEnvironmentError(
            "Tesseract returned no installed languages from --list-langs. "
            f"Executable: {config.TESSERACT_CMD}. Detail: {detail}"
        )
    return frozenset(languages)


def _available_languages(*, refresh: bool) -> frozenset[str]:
    key = _language_cache_key()
    if not refresh:
        with _LANGUAGE_LIST_CACHE_LOCK:
            cached = _LANGUAGE_LIST_CACHE.get(key)
        if cached is not None:
            return cached

    languages = _list_tesseract_languages()
    with _LANGUAGE_LIST_CACHE_LOCK:
        _LANGUAGE_LIST_CACHE[key] = languages
    return languages


def _requested_language_names(lang: Optional[str]) -> tuple[str, set[str]]:
    requested_text = lang or config.DEFAULT_OCR_LANG
    requested = {
        part.strip() for part in requested_text.split("+") if part.strip()
    }
    if not requested:
        raise TesseractEnvironmentError(
            f"No Tesseract language specified in {requested_text!r}."
        )
    return requested_text, requested


def _missing_language_message(
    missing: set[str], requested_text: str,
) -> str:
    missing_list = ", ".join(sorted(missing))
    missing_files = ", ".join(
        f"{name}.traineddata" for name in sorted(missing)
    )
    tessdata = config.TESSDATA_DIR or "Tesseract's default tessdata directory"
    return (
        f"Tesseract language pack(s) not available: {missing_list}.\n"
        f"Requested: {requested_text}\n"
        f"Effective Tesseract: {config.TESSERACT_CMD}\n"
        f"Effective tessdata: {tessdata}\n"
        f"Install the missing file(s) ({missing_files}) there, or choose "
        f"installed languages with --lang."
    )


def validate_tesseract_languages(lang: Optional[str] = None) -> None:
    """Require every requested Tesseract language pack to be installed.

    Uses the same ``TESSERACT_CMD`` and ``TESSDATA_DIR`` as the OCR call.
    The language list is cached per configured executable/tessdata pair.
    A cached miss is refreshed once before raising, so installing a pack
    after the first failure is picked up without restarting the process.
    """
    validate_tesseract_environment()
    requested_text, requested = _requested_language_names(lang)

    available = _available_languages(refresh=False)
    missing = requested - available
    if missing:
        # Re-read once: the pack may have been installed after the cache
        # was populated (or after the previous failure).
        available = _available_languages(refresh=True)
        missing = requested - available
    if missing:
        raise TesseractEnvironmentError(
            _missing_language_message(missing, requested_text)
        )


def validate_image_readable(path: str) -> None:
    """Open the image with Pillow to verify it is not corrupted.

    Raises InputFileError if Pillow cannot identify it.
    """
    try:
        from PIL import Image
        with Image.open(path) as img:
            img.verify()  # does not load into memory, only checks the header
    except Exception as exc:
        raise InputFileError(
            f"Unreadable or corrupted image: {path}\n"
            f"Pillow could not identify it: {type(exc).__name__}: {exc}"
        ) from exc


def validate_all(
    input_path: str, output_path: str, output_format: str = "pdf",
    lang: Optional[str] = None,
) -> tuple[str, str]:
    """Run all validations in order of fastest first.

    Returns (input_abs, output_abs) if everything is OK.
    """
    input_abs = validate_input_file(input_path)
    validate_tesseract_languages(lang)
    output_abs = validate_output_path(
        output_path, expected_ext=f".{output_format}",
        input_paths=[input_abs],
    )
    validate_image_readable(input_abs)
    return input_abs, output_abs
