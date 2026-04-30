"""
Optional YomiToku OCR post-processing.

This module intentionally shells out to the ``yomitoku`` CLI instead of making
YomiToku a hard runtime dependency of the converter package.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


POST_OCR_DIR_NAME = "Post_OCR_Dir"

DEFAULT_FORMATS = (
    "pdf",
    "md",
    "md-paged",
    "html",
    "html-paged",
    "json",
)


@dataclass(frozen=True)
class YomiTokuOptions:
    """Options passed to the YomiToku CLI."""

    formats: tuple[str, ...] = DEFAULT_FORMATS
    device: str = "cuda"
    dpi: int = 300
    lite: bool = False
    ignore_line_break: bool = True
    ignore_meta: bool = True
    figure: bool = True
    figure_letter: bool = True
    encoding: str = "utf-8-sig"
    timeout_seconds: int = 5 * 3600


@dataclass(frozen=True)
class _FormatSpec:
    requested: str
    cli_format: str
    tag: str
    extension: str
    combine: bool


_FORMAT_SPECS = {
    "pdf": _FormatSpec("pdf", "pdf", "pdf_ocred", "pdf", True),
    "md": _FormatSpec("md", "md", "md_combined", "md", True),
    "md-combined": _FormatSpec("md-combined", "md", "md_combined", "md", True),
    "md_paged": _FormatSpec("md_paged", "md", "md_paged", "md", False),
    "md-paged": _FormatSpec("md-paged", "md", "md_paged", "md", False),
    "html": _FormatSpec("html", "html", "html_combined", "html", True),
    "html-combined": _FormatSpec("html-combined", "html", "html_combined", "html", True),
    "html_paged": _FormatSpec("html_paged", "html", "html_paged", "html", False),
    "html-paged": _FormatSpec("html-paged", "html", "html_paged", "html", False),
    "json": _FormatSpec("json", "json", "json", "json", True),
}


def build_yomitoku_command_for_test(
    src_pdf_path: str | Path,
    output_dir: str | Path,
    requested_format: str,
    options: YomiTokuOptions | None = None,
) -> list[str]:
    """Expose command construction for unit tests without running YomiToku."""
    options = options or YomiTokuOptions()
    formats = parse_formats([requested_format])
    spec = _FORMAT_SPECS[formats[0]]
    return _build_yomitoku_command(Path(src_pdf_path), Path(output_dir), spec, options)


def destination_path_for_test(
    dst_dir: str | Path,
    relative_stem: str | Path,
    requested_format: str,
) -> Path:
    """Expose v2-style output naming for unit tests."""
    formats = parse_formats([requested_format])
    spec = _FORMAT_SPECS[formats[0]]
    return _destination_path(Path(dst_dir), Path(relative_stem), spec)


def select_text_output_for_test(
    tmp_out: str | Path,
    requested_format: str,
    src_pdf_path: str | Path,
    options: YomiTokuOptions | None = None,
) -> Path:
    """Expose paged output assembly for unit tests."""
    options = options or YomiTokuOptions()
    formats = parse_formats([requested_format])
    spec = _FORMAT_SPECS[formats[0]]
    return _select_text_output(Path(tmp_out), spec, options, Path(src_pdf_path))


def parse_formats(value: str | Iterable[str] | None) -> tuple[str, ...]:
    """Parse and validate a comma-separated YomiToku format list."""
    if value is None:
        return DEFAULT_FORMATS

    if isinstance(value, str):
        items = [item.strip().lower() for item in value.split(",")]
    else:
        items = [str(item).strip().lower() for item in value]

    formats = tuple(item for item in items if item)
    if not formats:
        raise ValueError("At least one OCR format must be specified.")

    invalid = [item for item in formats if item not in _FORMAT_SPECS]
    if invalid:
        valid = ", ".join(sorted(_FORMAT_SPECS))
        raise ValueError(f"Unsupported OCR format(s): {', '.join(invalid)}. Valid: {valid}")

    return formats


def run_yomitoku_for_directory(
    src_pdf_dir: str | Path,
    dst_dir: str | Path | None = None,
    options: YomiTokuOptions | None = None,
    ignore_dir_name: str = POST_OCR_DIR_NAME,
    skip_existing: bool = True,
) -> list[Path]:
    """
    Run YomiToku for all PDFs under a directory.

    Returns the output files created or skipped because they already existed.
    """
    src_pdf_dir = Path(src_pdf_dir).resolve()
    if dst_dir is None:
        dst_dir = src_pdf_dir / POST_OCR_DIR_NAME
    dst_dir = Path(dst_dir).resolve()
    options = options or YomiTokuOptions()

    if not src_pdf_dir.exists() or not src_pdf_dir.is_dir():
        raise FileNotFoundError(f"PDF directory not found: {src_pdf_dir}")

    pdfs = []
    for path in sorted(src_pdf_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".pdf":
            continue
        if _is_relative_to(path.resolve(), dst_dir):
            continue
        try:
            rel_parts = path.relative_to(src_pdf_dir).parts
        except ValueError:
            rel_parts = path.parts
        if ignore_dir_name in rel_parts:
            continue
        pdfs.append(path)

    outputs: list[Path] = []
    for pdf_path in pdfs:
        rel_stem = pdf_path.relative_to(src_pdf_dir).with_suffix("")
        outputs.extend(
            run_yomitoku_for_pdf(
                pdf_path,
                dst_dir,
                relative_stem=rel_stem,
                options=options,
                skip_existing=skip_existing,
            )
        )
    return outputs


def run_yomitoku_for_pdf(
    src_pdf_path: str | Path,
    dst_dir: str | Path,
    relative_stem: str | Path | None = None,
    options: YomiTokuOptions | None = None,
    skip_existing: bool = True,
) -> list[Path]:
    """
    Run YomiToku for a single PDF and copy outputs into v2-style directories.
    """
    src_pdf_path = Path(src_pdf_path).resolve()
    dst_dir = Path(dst_dir).resolve()
    options = options or YomiTokuOptions()

    if not src_pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {src_pdf_path}")

    _ensure_yomitoku_available()
    dst_dir.mkdir(parents=True, exist_ok=True)

    if relative_stem is None:
        relative_stem = Path(src_pdf_path.stem)
    else:
        relative_stem = Path(relative_stem)

    outputs: list[Path] = []
    for requested_format in options.formats:
        spec = _FORMAT_SPECS[requested_format]
        output_path = _destination_path(dst_dir, relative_stem, spec)
        outputs.append(output_path)

        if skip_existing and output_path.exists():
            continue

        output_path.parent.mkdir(parents=True, exist_ok=True)
        _perform_one_format(src_pdf_path, output_path, spec, options)

    return outputs


def _ensure_yomitoku_available() -> None:
    if shutil.which("yomitoku") is None:
        raise RuntimeError(
            "YomiToku is not installed or 'yomitoku' is not on PATH. "
            'Install it with: uv pip install -e ".[ocr]"'
        )


def _destination_path(dst_dir: Path, relative_stem: Path, spec: _FormatSpec) -> Path:
    filename = f"{relative_stem.name} [ {spec.tag.upper()} ].{spec.extension}"
    return dst_dir / spec.tag / relative_stem.parent / filename


def _perform_one_format(
    src_pdf_path: Path,
    output_path: Path,
    spec: _FormatSpec,
    options: YomiTokuOptions,
) -> None:
    internal_name = _internal_name(src_pdf_path)

    with tempfile.TemporaryDirectory(prefix="book_pdf_yomitoku_") as tmp:
        tmp_root = Path(tmp)
        tmp_src = tmp_root / f"{internal_name}.pdf"
        tmp_out = tmp_root / "out"
        tmp_out.mkdir()
        shutil.copy2(src_pdf_path, tmp_src)

        cmd = _build_yomitoku_command(tmp_src, tmp_out, spec, options)
        subprocess.run(cmd, check=True, timeout=options.timeout_seconds)

        if spec.cli_format == "pdf":
            generated = _single_output_file(tmp_out, "pdf")
            shutil.copy2(generated, output_path)
            return

        _rewrite_figure_links(tmp_out, internal_name, spec.extension)
        generated = _select_text_output(tmp_out, spec, options, src_pdf_path)
        shutil.copy2(generated, output_path)
        _copy_figures(tmp_out, output_path, internal_name, spec.extension)


def _build_yomitoku_command(
    src_pdf_path: Path,
    output_dir: Path,
    spec: _FormatSpec,
    options: YomiTokuOptions,
) -> list[str]:
    cmd = [
        "yomitoku",
        str(src_pdf_path),
        "-f",
        spec.cli_format,
        "-o",
        str(output_dir),
        "-d",
        options.device,
        "--encoding",
        options.encoding,
        "--dpi",
        str(options.dpi),
    ]

    if options.ignore_line_break:
        cmd.append("--ignore_line_break")
    if spec.combine:
        cmd.append("--combine")
    if options.figure:
        cmd.append("--figure")
        if options.figure_letter:
            cmd.append("--figure_letter")
    if options.ignore_meta:
        cmd.append("--ignore_meta")
    if options.lite:
        cmd.append("--lite")

    return cmd


def _select_text_output(
    tmp_out: Path,
    spec: _FormatSpec,
    options: YomiTokuOptions,
    src_pdf_path: Path,
) -> Path:
    files = sorted(tmp_out.glob(f"*.{spec.extension}"), key=_yomitoku_page_sort_key)
    if not files:
        raise RuntimeError(f"YomiToku did not produce a .{spec.extension} file.")

    if spec.combine:
        if len(files) != 1:
            raise RuntimeError(
                f"Expected one combined .{spec.extension} file, found {len(files)}."
            )
        return files[0]

    combined_path = tmp_out / f"final.{spec.extension}"
    page_count = _get_pdf_page_count(src_pdf_path)
    with combined_path.open("w", encoding=options.encoding.replace("-sig", "")) as out:
        for idx, page_file in enumerate(files, start=1):
            body = page_file.read_text(encoding=options.encoding.replace("-sig", ""))
            info = _scan_page_info(idx, page_count)
            if spec.extension == "md":
                out.write("\n*****\n\n")
                out.write(f"--- *ScanPageInfo: {info}* ---\n\n")
            else:
                out.write("\n<HR>\n\n")
                out.write(f"<p><i>--- ScanPageInfo: {info} ---</i></p>\n\n")
            out.write(body)
            out.write("\n")
    return combined_path


def _rewrite_figure_links(tmp_out: Path, internal_name: str, extension: str) -> None:
    figures_dir_name = _figures_dir_name(internal_name, extension)
    replacement = f".figures/{figures_dir_name}/"
    for path in tmp_out.glob(f"*.{extension}"):
        try:
            body = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            body = path.read_text(encoding="utf-8")
        body = body.replace("figures/", replacement)
        path.write_text(body, encoding="utf-8-sig")


def _copy_figures(tmp_out: Path, output_path: Path, internal_name: str, extension: str) -> None:
    src_figures = tmp_out / "figures"
    if not src_figures.exists():
        return

    dst_figures = output_path.parent / ".figures" / _figures_dir_name(internal_name, extension)
    if dst_figures.exists():
        shutil.rmtree(dst_figures)
    dst_figures.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_figures, dst_figures)


def _single_output_file(tmp_out: Path, extension: str) -> Path:
    files = sorted(tmp_out.glob(f"*.{extension}"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one .{extension} file, found {len(files)}.")
    return files[0]


def _yomitoku_page_sort_key(path: Path) -> tuple[int, int | str]:
    match = re.search(r"_p(\d+)$", path.stem)
    if match:
        return (0, int(match.group(1)))
    return (1, path.name)


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _internal_name(src_pdf_path: Path) -> str:
    digest = hashlib.sha1(str(src_pdf_path).encode("utf-8")).hexdigest()
    return digest[:24]


def _figures_dir_name(internal_name: str, extension: str) -> str:
    return f".figures_{internal_name}_{extension}"


def _get_pdf_page_count(src_pdf_path: Path) -> int:
    try:
        import fitz

        doc = fitz.open(str(src_pdf_path))
        try:
            return doc.page_count
        finally:
            doc.close()
    except Exception:
        return 0


def _scan_page_info(page_number: int, page_count: int) -> str:
    parts = [
        f'"PhysicalPageNo": {page_number}',
        f'"PhysicalPageTotal": {page_count}',
        '"Ok": true',
    ]
    return "{ " + ", ".join(parts) + " }"
