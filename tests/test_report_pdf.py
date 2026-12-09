"""report/build_pdf.py: the parts that need neither pandoc nor Chromium."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_pdf", ROOT / "report" / "build_pdf.py")
build_pdf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_pdf)


def test_compiled_body_drops_markdown_title_and_rewrites_rm():
    body = build_pdf.compiled_body()
    assert not body.startswith("# ")          # pandoc renders the title page from metadata
    assert body.lstrip().startswith("<!-- source: sections/01_")
    assert "{\\rm" not in body


def test_sections_have_no_bare_pipes_in_table_math(tmp_path):
    assert build_pdf.table_math_pipes(build_pdf.assemble.section_files()) == []
    bad = tmp_path / "99_x.md"
    bad.write_text("| a | $|x|$ |\n| b | $\\lvert x \\rvert$ and $\\|x\\|$ |\n", encoding="utf-8")
    assert [b.split(":")[1] for b in build_pdf.table_math_pipes([bad])] == ["1"]
