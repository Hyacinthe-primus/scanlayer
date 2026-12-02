# Changelog

## 1.3.0 — Performance optimization release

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
