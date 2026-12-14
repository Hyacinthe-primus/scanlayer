# Changelog

## 2.0.0 – Validation and input-handling release

This release validates inputs and environments before the expensive work,
makes failure modes explicit, and adds multi-frame input handling. Contract
changes are listed first.

### Breaking changes

- **Language packs are preflighted.** Every requested `--lang` / `lang=` pack
  must be installed; a missing pack stops the run before image loading, OCR,
  output writing, or PDF rasterization – including batch, merge, `--dry-run`,
  and direct `extract_words()` calls. It raises `TesseractEnvironmentError`
  (CLI exit code `2`) instead of surfacing later as `OCRProcessingError`.
- **`convert_batch()` raises globally for a missing language pack** instead of
  returning per-file failures containing `OCRProcessingError`.
- **Mismatched output extensions are rejected.** Known output extensions
  (`.pdf`, `.txt`, `.json`, `.tsv`, `.hocr`) and supported image input
  extensions that contradict the requested output format raise
  `OutputPathError` (CLI exit code `1`) before OCR, PDF rasterization, or
  output writing.
- **Output paths that resolve to an input file are rejected** before processing,
  including Windows case-insensitive paths and hard links or symlinks identified
  by `samefile`. This also applies to the debug image path.
- **Batch destinations must be directories.** Batch mode rejects an existing
  file or a known file-like output destination when multiple outputs need a
  directory; `--dry-run` applies the same rule.
- **`--dry-run` now requires `pdftoppm`** whenever PDF input is planned, even
  when `pypdf` provides page counts. Missing Poppler is an environment error
  (CLI exit code `2`) before conversion instead of being deferred to the run.
- **Multi-page TIFF inputs expand one frame per logical page.** Batch and
  `--dry-run` produce one job per frame; non-merge outputs use the existing
  `name_pN.ext` naming, and merge includes every frame in input order then
  frame order. Frame-specific DPI/EXIF are honored. Direct `convert()` rejects
  multi-frame images with `InputFileError`; `convert_merge()` expands all
  frames directly.
- **Animated GIFs are rejected** before processing with `InputFileError`.
  Static GIFs continue to work; frame expansion was not enabled because GIF
  disposal/transparency handling needs a separate quality policy.
- **Atomic replacement breaks hard links.** Replacing an output path now
  creates a new inode, so other hard links keep the old content instead of
  seeing the write.

### Behaviour changes

- A blank page/frame inside a multi-page TIFF, multi-page PDF, or merge run is
  kept as an image-only page with a warning naming the page or frame.
  Non-merge mode writes the blank page output too, so `_pN` numbering remains
  continuous. If every page of an input is blank, or a single image is blank,
  the existing error is retained and no output is written. `force=True` keeps
  its existing behavior.
- A successfully applied non-trivial EXIF orientation is now authoritative:
  OSD gross rotation is skipped, while fine deskew still runs. Images without
  EXIF or with orientation tag `1` keep the existing OSD behavior.
- The low-confidence OSD rotation message is now logged at debug level instead
  of warning. The rotation is still applied and the `5.0` confidence level is
  unchanged; the warning fired mostly on correct receipts, tables, and sparse
  pages, where low OSD confidence does not imply a wrong angle.

### Language-pack preflight

- The language list is cached per `(TESSERACT_CMD, TESSDATA_DIR)` and refreshed
  once before a missing-language error is raised, so installing a pack after
  the first failure is picked up without restarting.
- Added a stderr safety net: if Tesseract exits `0` but reports that a requested
  language failed to load, the OCR pass now fails instead of silently
  continuing with the remaining languages.
- Removed the old hard-coded `eng`/`fra` missing-tessdata warning; the new
  check covers the requested languages and the effective tessdata directory.
- Missing `osd.traineddata` remains non-blocking, but its warning now names
  the missing OSD data instead of only suggesting sparse text.

### Output format/extension validation

- Unknown or missing output extensions remain allowed and still produce a
  warning; uppercase extensions continue to be accepted.
- Low-level PDF builders and the existing overwrite policy are unchanged.

### Batch output directories

- A failed batch run removes newly created output directories only when they
  are empty; pre-existing directories are preserved.

### Sparse-page rescue

- Added a conservative sparse-page rescue: when `std < DESKEW_MIN_STD`, a page
  is kept if filtered ink is at least `0.00005`. The filter uses a
  `median - 20` ink mask and removes components smaller than 8 px at 150 DPI
  (32 px at 300 DPI). This can only rescue pages, never reject one the old
  rule kept.
- Dense 10/20-level faint text remains below the ink mask; 30/40-level faint
  text, light pencil strokes, and sparse dark text are rescued. Deskew still
  uses the unchanged `DESKEW_MIN_STD` guard.

### Atomic output writes

- Single-page PDF, merged PDF, txt/json/tsv/hOCR exports, and debug images now
  write to a short-lived temp file in the destination directory, then replace
  the destination with `os.replace`.
- Existing file mode is preserved. New files receive the same default mode as
  a plain `open()` under the current umask, without changing process umask.
- Temp files are removed on any failure, including `KeyboardInterrupt`.
- Symlinks are resolved so the target is replaced and the link is preserved.
  Read-only targets keep the existing platform behavior (on Windows,
  replacement fails and the original file remains).
- Batch output remains per-file atomic, not transactional: files completed
  before a later failure remain.

## 1.3.0 – Performance optimization release

This release reduces end-to-end conversion time and peak memory while preserving
OCR accuracy, PDF output quality, page ordering, batch behavior, and public APIs.

### Preprocessing and denoising

- Added configurable `DENOISING_SEARCH_WINDOW` (default: `11`) and exposed
  `denoising_search_window` and `denoising_h` through `configure()`.
- OpenCV non-local-means denoising now validates its parameters. The search
  window must be an odd integer of at least 3; `DENOISING_H` remains 10 by
  default.
- Reduced denoising cost substantially: preprocessing is approximately 40–50%
  faster on the measured A4, two-column, receipt, hard-shadow, and real-document
  workloads.
- The faster `7` search window is available explicitly through
  `configure(denoising_search_window=7)` but was not promoted to the default
  because real-world noisy-corpus coverage is still limited.
- Peak preprocessing memory was reduced or unchanged in the measured workloads.

### PDF rasterization

- Replaced per-chunk `pdf2image.convert_from_path` calls with direct `pdftoppm`
  execution.
- Rasterization is approximately 39–66% faster on measured PDF workloads, with
  byte-identical PPM output and unchanged disk I/O.
- Preserved lazy, bounded page rasterization, page ordering, chunk boundaries,
  temporary-directory ownership, and cleanup on success, failure, and
  interruption.
- Poppler startup behavior and Windows hidden-console handling are preserved.
- Malformed and encrypted PDFs still use the existing application-level error
  types.

### PDF planning and page counting

- Added an optional `pypdf` fast path for PDF page counting.
- Planning now uses `pypdf` when installed and successful, falling back to the
  authoritative `pdfinfo` implementation for:
  - missing `pypdf`;
  - malformed PDFs;
  - encrypted PDFs and decryption failures;
  - unexpected parsing or page-count failures;
  - invalid or zero page counts.
- `pypdf` is optional and is not a new mandatory dependency.
- Small-PDF planning is substantially faster; overall small-PDF batch time was
  approximately 9% faster in the final measured run, with no peak-memory
  regression.
- `pdfinfo` remains the fallback and `pdf2image` is still required for it.

### OSD orientation detection

- OSD now receives grayscale input rather than RGB thumbnails.
- OSD time was approximately 15–27% faster and peak RSS was 12–28 MB lower in
  measured A4, receipt, and real-document workloads.
- Preserved the 2000 px thumbnail limit, LANCZOS resizing, EXIF handling,
  timeout behavior, rotation application, and public APIs.
- Rotation and script-detection results were unchanged. Complete preprocessing
  outputs, including the background and OCR image buffers, were byte-identical
  across tested rotations.

### PDF construction and image handling

- JPEG backgrounds are now encoded to independent temporary files and passed by
  path to ReportLab instead of using an in-memory `ImageReader`.
- JPEG PDF construction was approximately 21% faster and its measured peak RSS
  was substantially lower in the JPEG workload.
- Temporary JPEG files are created outside the output directory, are unique per
  concurrent build, and are removed after both successful and failed builds.
- Lossless PDF embedding is unchanged.
- Grayscale representations are reused for adaptive binary classification and
  lossless embedding, eliminating a redundant full-image conversion while
  preserving the exact histogram-based classification rules.

### Documentation and tests

- Centered the README badges.
- Added regression coverage for:
  - denoising configuration and parameter validation;
  - direct `pdftoppm` ordering, failure, interruption, and cleanup;
  - JPEG temporary-file lifecycle and concurrent builds;
  - grayscale reuse and classification equivalence;
  - grayscale OSD input and EXIF preservation;
  - optional `pypdf` fast path, fallbacks, malformed/encrypted PDFs, and zero
    pages.
- Validation: **253 tests passed**, Ruff clean, `git diff --check` clean.

### Compatibility

- No breaking API changes.
- No new mandatory dependencies.
- No changes to batch worker defaults, OCR PSM candidates, output formats,
  page ordering, merge behavior, or CLI behavior.
- No changes to ReportLab ASCII85 configuration or other process-global
  compression settings.
