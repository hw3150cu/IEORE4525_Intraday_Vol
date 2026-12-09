#!/usr/bin/env python3
"""Build the report PDF from report/sections/ (the same assembly as report/assemble.py).

Markdown -> standalone HTML with pandoc (read as GitHub-flavoured Markdown, so it matches how the sections
render on GitHub; MathML for the math; figures embedded) -> PDF with headless Chromium. Needs two external tools, found on PATH or given by environment variable:

    PANDOC  pandoc >= 3 (for example `pip install pypandoc_binary`)
    CHROME  Chromium or Google Chrome (headless)

Usage:
    python report/build_pdf.py                       # writes report/IEOR4525_Final_Report.pdf
    python report/build_pdf.py --html out.html       # also keep the intermediate HTML
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import re
import tempfile
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPORT_DIR))
import assemble  # noqa: E402

OUTPUT = REPORT_DIR / "IEOR4525_Final_Report.pdf"
TITLE = "Forecasting Intraday Volatility: Result Report"
SUBTITLE = 'Team "ML Research"'
COURSE = "Professor Daniel Bienstock · IEOR 4525 · Fall 2026"

CSS = """
@page { size: Letter; margin: 2.0cm 1.9cm 2.0cm 1.9cm;
        @bottom-center { content: counter(page); font: 9pt "DejaVu Sans", sans-serif; color: #555; } }
@page :first { @bottom-center { content: none; } }
html { font-family: "DejaVu Serif", "Liberation Serif", Georgia, serif; font-size: 10.5pt; line-height: 1.42;
       color: #111; }
body { margin: 0; }
header#title-block-header { text-align: center; padding-top: 30%; break-after: page; }
header#title-block-header h1.title { font-size: 24pt; line-height: 1.2; margin-bottom: 0.6em; }
header#title-block-header p.subtitle { font-size: 14pt; margin: 0.2em 0; }
header#title-block-header p.date { font-size: 11pt; color: #444; }
nav#TOC { break-after: page; }
nav#TOC > h2 { break-before: avoid; }
nav#TOC ul { list-style: none; padding-left: 1.1em; margin: 0.15em 0; }
nav#TOC > ul { padding-left: 0; }
nav#TOC a { color: #111; text-decoration: none; }
h1, h2, h3, h4 { font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif; line-height: 1.25;
                 break-after: avoid; }
h2 { font-size: 16pt; break-before: page; border-bottom: 1px solid #bbb; padding-bottom: 0.2em; }
h3 { font-size: 12.5pt; margin-top: 1.3em; }
h4 { font-size: 11pt; }
p, li { orphans: 3; widows: 3; }
a { color: #1a4f9c; text-decoration: none; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 0.86em; background: #f3f3f3; padding: 0 0.15em;
       border-radius: 2px; overflow-wrap: anywhere; }
pre { background: #f6f6f6; padding: 0.6em; font-size: 8.5pt; white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; margin: 0.8em auto; font-size: 8.2pt; line-height: 1.25; max-width: 100%;
        break-inside: auto; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td { border-top: 1px solid #ccc; border-bottom: 1px solid #ccc; padding: 0.22em 0.4em; vertical-align: top; }
th { background: #f0f0f0; font-family: "DejaVu Sans", sans-serif; }
figure { margin: 1em 0; text-align: center; break-inside: avoid; }
figure img, p > img { max-width: 100%; max-height: 19cm; }
figcaption { font-size: 8.8pt; color: #333; text-align: left; margin-top: 0.4em; }
blockquote { margin: 0.8em 0; padding: 0.1em 0.9em; border-left: 3px solid #ccc; color: #333; }
hr { display: none; }
/* Chrome maps single-letter identifiers to Mathematical Italic code points (text-transform: math-auto),
   which ordinary fonts lack (Greek letters then vanish); use plain letters in CSS italics instead. */
math { font-family: "DejaVu Serif", "Liberation Serif", serif; font-size: 1.0em; }
mi { text-transform: none; }
mi:not([mathvariant]) { font-style: italic; }
math[display="block"] { margin: 0.6em 0; overflow-x: auto; }
"""


def tool(env: str, names: tuple[str, ...]) -> str:
    if os.environ.get(env):
        return os.environ[env]
    for name in names:
        if found := shutil.which(name):
            return found
    raise SystemExit(f"{env}: none of {', '.join(names)} found on PATH; set {env}=/path/to/binary")


def compiled_body() -> str:
    """The assembled report without its Markdown title block (pandoc renders the title page instead)."""
    text = assemble.assemble(assemble.section_files())
    header = assemble.HEADER.rstrip()
    if not text.startswith(header):
        raise SystemExit("report/assemble.py HEADER changed: update build_pdf.py")
    body = text[len(header):].lstrip("\n -")
    # TeX the GitHub renderer accepts but pandoc's converter does not: {\rm X} -> \mathrm{X}
    return re.sub(r"\{\\rm\s+([^{}]*)\}", r"\\mathrm{\1}", body)


def table_math_pipes(files) -> list[str]:
    """Table rows whose $...$ math holds a bare |: the table splits the formula into extra cells (on GitHub too).
    Write absolute values as \\lvert x \\rvert instead."""
    bad = []
    for path in files:
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("|"):
                for m in re.finditer(r"\$([^$]+)\$", line):
                    if re.search(r"(?<!\\)\|", m.group(1)):
                        bad.append(f"{path.name}:{n}: ${m.group(1)[:60]}$")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=OUTPUT)
    ap.add_argument("--html", type=Path, help="also write the intermediate HTML here")
    args = ap.parse_args()
    errors = assemble.check_sections(assemble.section_files()) + [
        f"bare | inside table math (use \\lvert x \\rvert): {b}" for b in table_math_pipes(assemble.section_files())]
    if errors:
        raise SystemExit("section check failed:\n" + "\n".join(errors))
    pandoc, chrome = tool("PANDOC", ("pandoc",)), tool("CHROME", ("chromium", "chromium-browser", "google-chrome"))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "report.md").write_text(compiled_body(), encoding="utf-8")
        (tmp / "report.css").write_text(CSS, encoding="utf-8")
        html = tmp / "report.html"
        subprocess.run([pandoc, str(tmp / "report.md"), "--from", "gfm+tex_math_dollars+implicit_figures",
                        "--to", "html5", "--standalone", "--embed-resources", "--mathml", "--toc", "--toc-depth=2",
                        "--resource-path", str(REPORT_DIR), "--css", str(tmp / "report.css"),
                        "--metadata", f"title={TITLE}", "--metadata", f"subtitle={SUBTITLE}",
                        "--metadata", f"date={COURSE}", "--metadata", "toc-title=Contents",
                        "--metadata", "lang=en", "--output", str(html)], check=True)
        if args.html:
            shutil.copyfile(html, args.html)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
                        "--generate-pdf-document-outline", f"--print-to-pdf={args.output.resolve()}",
                        html.as_uri()], check=True, capture_output=True, timeout=600)
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
