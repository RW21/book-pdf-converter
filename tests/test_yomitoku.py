from pathlib import Path

import pytest

from converter.yomitoku import (
    DEFAULT_FORMATS,
    YomiTokuOptions,
    build_yomitoku_command_for_test,
    destination_path_for_test,
    parse_formats,
    run_yomitoku_for_directory,
    select_text_output_for_test,
)


def test_parse_formats_default_and_commas():
    assert parse_formats(None) == DEFAULT_FORMATS
    assert parse_formats("pdf, md-paged,json") == ("pdf", "md-paged", "json")


def test_parse_formats_rejects_invalid():
    with pytest.raises(ValueError, match="Unsupported OCR format"):
        parse_formats("pdf,docx")


def test_destination_path_uses_v2_style_folders():
    path = destination_path_for_test("/out", "nested/book", "md-paged")
    assert path == Path("/out/md_paged/nested/book [ MD_PAGED ].md")


def test_build_command_for_combined_markdown():
    cmd = build_yomitoku_command_for_test(
        "/tmp/input.pdf",
        "/tmp/out",
        "md",
        YomiTokuOptions(device="cpu", dpi=250, lite=True),
    )

    assert cmd[:6] == ["yomitoku", "/tmp/input.pdf", "-f", "md", "-o", "/tmp/out"]
    assert ["-d", "cpu"] == [cmd[cmd.index("-d")], cmd[cmd.index("-d") + 1]]
    assert ["--dpi", "250"] == [cmd[cmd.index("--dpi")], cmd[cmd.index("--dpi") + 1]]
    assert "--combine" in cmd
    assert "--lite" in cmd
    assert "--figure" in cmd
    assert "--figure_letter" in cmd
    assert "--ignore_meta" in cmd
    assert "--ignore_line_break" in cmd


def test_build_command_for_paged_markdown_omits_combine():
    cmd = build_yomitoku_command_for_test("/tmp/input.pdf", "/tmp/out", "md-paged")
    assert "-f" in cmd
    assert cmd[cmd.index("-f") + 1] == "md"
    assert "--combine" not in cmd


def test_build_command_for_pdf_omits_unsupported_quality_flag():
    cmd = build_yomitoku_command_for_test("/tmp/input.pdf", "/tmp/out", "pdf")
    assert "--pdf_quality" not in cmd


def test_run_directory_skips_post_ocr_dir_and_output_dir(tmp_path, monkeypatch):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    nested = src_dir / "nested"
    nested.mkdir()
    output_dir = src_dir / "Post_OCR_Dir"
    output_dir.mkdir()

    book = nested / "Book.PDF"
    book.write_bytes(b"%PDF-1.4\n")
    ignored = output_dir / "already-ocred.pdf"
    ignored.write_bytes(b"%PDF-1.4\n")

    calls = []

    def fake_run_yomitoku_for_pdf(pdf_path, dst_dir, relative_stem=None, options=None, skip_existing=True):
        calls.append((Path(pdf_path), Path(dst_dir), Path(relative_stem)))
        return [Path(dst_dir) / "dummy.pdf"]

    monkeypatch.setattr("converter.yomitoku.run_yomitoku_for_pdf", fake_run_yomitoku_for_pdf)

    outputs = run_yomitoku_for_directory(src_dir, output_dir)

    assert outputs == [output_dir / "dummy.pdf"]
    assert calls == [(book, output_dir, Path("nested/Book"))]


def test_paged_output_assembly_uses_numeric_page_order(tmp_path):
    (tmp_path / "ocr_test_p1.md").write_text("page 1", encoding="utf-8")
    (tmp_path / "ocr_test_p10.md").write_text("page 10", encoding="utf-8")
    (tmp_path / "ocr_test_p2.md").write_text("page 2", encoding="utf-8")
    src_pdf = tmp_path / "source.pdf"
    src_pdf.write_bytes(b"not a real pdf")

    output = select_text_output_for_test(tmp_path, "md-paged", src_pdf)
    body = output.read_text(encoding="utf-8")

    assert body.index("page 1") < body.index("page 2") < body.index("page 10")
