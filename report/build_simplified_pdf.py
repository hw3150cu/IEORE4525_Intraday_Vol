#!/usr/bin/env python3
"""Build the simplified report PDF from report/simplified/report_simplified.md.

Markdown -> HTML (python-markdown, tables) -> PDF with PyMuPDF's HTML layout (fitz.Story). Needs only
`pip install markdown pymupdf`; no pandoc or browser. Figures are read from report/figures/.

Usage:
    python report/build_simplified_pdf.py       # writes report/IEOR4525_Final_Report_Simplified.pdf
"""

from __future__ import annotations

import re
from pathlib import Path

import fitz  # PyMuPDF
import markdown

REPORT_DIR = Path(__file__).resolve().parent
SOURCE = REPORT_DIR / "simplified" / "report_simplified.md"
FIGURES = REPORT_DIR / "figures"
OUTPUT = REPORT_DIR / "IEOR4525_Final_Report_Simplified.pdf"
APPENDIX_MARKER = "9. Appendix"
REFERENCES_MARKER = "10. References"
PAGE = fitz.paper_rect("letter")
BODY = PAGE + (56, 58, -56, -58)
MIN_FIGURE_WIDTH = 300  # pt; narrower means the layout shrank a figure to fit a page end

CSS = """
body { font-family: serif; font-size: 10.5pt; line-height: 1.38; color: #111; }
h1 { font-family: sans-serif; font-size: 20pt; margin: 0 0 8pt 0; }
h2 { font-family: sans-serif; font-size: 15pt; margin: 14pt 0 6pt 0; color: #1a3d6d; }
h3 { font-family: sans-serif; font-size: 12pt; margin: 12pt 0 4pt 0; color: #1a3d6d; }
p { margin: 0 0 6pt 0; }
ul, ol { margin: 0 0 6pt 0; }
li { margin: 0 0 2pt 0; }
table { border-collapse: collapse; margin: 4pt 0 8pt 0; }
th, td { border: 0.5pt solid #9a9a9a; padding: 2pt 4pt; font-size: 8.8pt; line-height: 1.2; }
th { font-family: sans-serif; font-weight: bold; border-bottom: 1.2pt solid #1a3d6d; }
img { width: 100%; margin: 4pt 0 0 0; }
code { font-family: monospace; font-size: 8.8pt; }
.caption { font-size: 9pt; font-style: italic; color: #333; margin: 2pt 0 10pt 0; }
.formula { text-align: center; font-style: italic; margin: 6pt 0 8pt 0; }
.title-page { text-align: center; }
.title-page h1 { font-size: 28pt; margin-top: 200pt; }
.subtitle { font-family: sans-serif; font-size: 16pt; color: #1a3d6d; margin: 0 0 30pt 0; }
.meta { font-size: 12pt; margin: 0 0 40pt 0; }
.note { font-size: 10pt; color: #333; text-align: left; margin: 0 40pt; }
.appendix th, .appendix td { font-size: 8.3pt; }
.appendix { font-size: 10pt; }
"""


def to_html(md_text: str) -> str:
    # Markdown inside the wrapper divs must be parsed too: render each block between div tags separately.
    parts = re.split(r'(<div class="[^"]+">|</div>)', md_text)
    out = []
    for part in parts:
        if part.startswith("<div") or part == "</div>":
            out.append(part)
        elif part.strip():
            out.append(markdown.markdown(part, extensions=["tables"]))
    html = "".join(out)
    # Page breaks.
    html = html.replace('<div class="pb">', '<div style="page-break-before: always">')
    # Figure paths: the source refers to file names in report/figures/.
    html = re.sub(r'<p><img alt="([^"]*)" src="([^"]+)" ?/?></p>', r'<img alt="\1" src="\2"/>', html)
    return f"<html><body>{html}</body></html>"


def tag(html: str) -> str:
    """Tag each captioned table: caption id capN, table id tabN (the table after caption N)."""
    out, n, pending = [], 0, None
    for piece in re.split(r"(<p><strong>Table |<table>)", html):
        if piece == "<p><strong>Table ":
            out.append(f'<p id="cap{n}"><strong>Table ')
            pending, n = n, n + 1
        elif piece == "<table>":
            out.append(f'<table id="tab{pending}">' if pending is not None else "<table>")
            pending = None
        else:
            out.append(piece)
    return "".join(out)


def render(html: str, path: Path) -> tuple[list[int], list[int]]:
    """Lay the HTML out on Letter pages. Return (squeezed figure indices, split table caption numbers)."""
    story = fitz.Story(html=html, user_css=CSS, archive=fitz.Archive(str(FIGURES)))
    writer = fitz.DocumentWriter(str(path))
    overflow: set[int] = set()

    def record(pos):  # a split table is reported as one box reaching (or passing) the bottom edge
        if pos.id and pos.id[:3] == "tab" and pos.rect[3] > BODY.y1 - 3:  # touching the bottom edge = continued on the next page
            overflow.add(int(pos.id[3:]))

    more, page_no = 1, 0
    while more:
        device = writer.begin_page(PAGE)
        more, _ = story.place(BODY)
        story.element_positions(record, {"page": page_no})
        story.draw(device)
        writer.end_page()
        page_no += 1
    writer.close()
    widths = [info["bbox"][2] - info["bbox"][0] for p in fitz.open(str(path)) for info in p.get_image_info()]
    squeezed = [k for k, w in enumerate(widths) if w < MIN_FIGURE_WIDTH]
    return squeezed, sorted(overflow)


def build() -> Path:
    html = tag(to_html(SOURCE.read_text(encoding="utf-8")))
    tmp = OUTPUT.with_suffix(".tmp.pdf")
    breaker = '<div style="page-break-before: always"></div>'
    for _ in range(40):  # move a squeezed figure or a split table to the next page, then lay out again
        squeezed, split = render(html, tmp)
        if squeezed:
            pieces = html.split("<img ")
            pieces[squeezed[0] + 1] = "PAGEBREAK" + pieces[squeezed[0] + 1]
            html = "<img ".join(pieces).replace("<img PAGEBREAK", breaker + "<img ")
        elif [n for n in split if f'<p id="cap{n}" class="moved">' not in html]:
            n = [n for n in split if f'<p id="cap{n}" class="moved">' not in html][0]
            split = [n]
            html = html.replace(f'<p id="cap{split[0]}">', breaker + f'<p id="cap{split[0]}" class="moved">', 1)
        else:
            break
    else:
        raise SystemExit("layout did not settle after 40 passes")

    doc = fitz.open(str(tmp))
    first = lambda marker: next(i for i, p in enumerate(doc) if marker in p.get_text())
    app_start, ref_start = first(APPENDIX_MARKER), first(REFERENCES_MARKER)
    for i, p in enumerate(doc):
        if i:  # no number on the title page
            p.insert_text((PAGE.width / 2 - 6, PAGE.height - 30), str(i), fontsize=9, fontname="helv", color=(0.35, 0.35, 0.35))
    doc.set_metadata({"title": "Forecasting Intraday Volatility: Simplified Report", "author": 'Team "ML Research"'})
    total = doc.page_count
    doc.save(str(OUTPUT), garbage=3, deflate=True)
    doc.close()
    tmp.unlink()
    appendix = ref_start - app_start
    print(f"wrote {OUTPUT.name}: {total} pages = title 1 + main {total - 1 - appendix} (Sections 1-8 and 10) "
          f"+ appendix {appendix} (Section 9)")
    return OUTPUT


if __name__ == "__main__":
    build()
