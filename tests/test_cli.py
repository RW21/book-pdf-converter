from pathlib import Path

import pytest

from converter import cli, cli_batch


def test_single_cli_rejects_invalid_ocr_formats(tmp_path, monkeypatch, capsys):
    input_pdf = tmp_path / "input.pdf"
    output_pdf = tmp_path / "output.pdf"
    input_pdf.write_bytes(b"%PDF-1.4\n")

    monkeypatch.setattr(
        "sys.argv",
        [
            "book-pdf-converter",
            str(input_pdf),
            str(output_pdf),
            "--ocr",
            "--ocr-formats",
            "pdf,bad",
            "--skip-enhancement",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 1
    assert "Unsupported OCR format" in capsys.readouterr().err


def test_batch_cli_rejects_same_input_and_output_dir(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv",
        [
            "book-pdf-converter-batch",
            str(tmp_path),
            str(tmp_path),
            "--skip-enhancement",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        cli_batch.main()

    assert exc.value.code == 1
    assert "must not be the same directory" in capsys.readouterr().err


def test_batch_cli_rejects_invalid_ocr_formats_before_conversion(tmp_path, monkeypatch, capsys):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    (input_dir / "book.pdf").write_bytes(b"%PDF-1.4\n")

    monkeypatch.setattr(
        "sys.argv",
        [
            "book-pdf-converter-batch",
            str(input_dir),
            str(output_dir),
            "--ocr",
            "--ocr-formats",
            "html,invalid",
            "--skip-enhancement",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        cli_batch.main()

    assert exc.value.code == 1
    assert "Unsupported OCR format" in capsys.readouterr().err
