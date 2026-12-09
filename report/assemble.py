#!/usr/bin/env python3
"""Assemble modular Markdown sections into report/compiled_report.md.

Usage:
    python report/assemble.py           # builds report/compiled_report.md
    python report/assemble.py --check   # validates section files & relative figure links
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parent
SECTIONS_DIR = REPORT_DIR / "sections"
OUTPUT_PATH = REPORT_DIR / "compiled_report.md"

HEADER = """# Forecasting Intraday Volatility: Result Report

**Team "ML Research"**
**Professor Daniel Bienstock · IEOR 4525 · Fall 2026**

---
"""

IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
LINK_RE = re.compile(r"(!?)\[([^\]]*)\]\(([^)]+)\)")
_EXTERNAL_PREFIXES = ("http://", "https://", "mailto:", "#")


def section_files() -> list[Path]:
    return sorted(SECTIONS_DIR.glob("[0-9][0-9]_*.md"))


def _resolve_link_target(section_path: Path, target: str, *, is_image: bool) -> Path:
    """Resolve local links relative to report/sections/ (or report/ for legacy image paths)."""
    clean = target.split("#", 1)[0]
    rel_to_section = (section_path.parent / clean).resolve()
    if rel_to_section.exists() or not is_image:
        return rel_to_section
    return (REPORT_DIR / clean).resolve()


def _rewrite_link_target(target: str, *, is_image: bool) -> str:
    """Adjust relative paths one level up when moving from report/sections/ to report/compiled_report.md."""
    if target.startswith(_EXTERNAL_PREFIXES):
        return target
    if target.startswith("../"):
        return target[len("../"):]
    return target


def check_sections(files: list[Path]) -> list[str]:
    errors: list[str] = []
    if not files:
        return ["No numbered section files found under report/sections/"]
    for path in files:
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            errors.append(f"{path.name}: file is empty")
        for bang, _, target in LINK_RE.findall(text):
            if target.startswith(_EXTERNAL_PREFIXES):
                continue
            is_image = bang == "!"
            kind = "figure" if is_image else "relative"
            resolved = _resolve_link_target(path, target, is_image=is_image)
            if not resolved.exists():
                errors.append(f"{path.name}: missing {kind} link '{target}'")
                continue
            rewritten = _rewrite_link_target(target, is_image=is_image).split("#", 1)[0]
            compiled_resolved = (REPORT_DIR / rewritten).resolve()
            if not compiled_resolved.exists():
                errors.append(f"{path.name}: compiled {kind} link '{rewritten}' does not resolve from report/")
    return errors


def _rewrite_for_compiled(text: str) -> str:
    """Normalize '../...' relative links (figures and docs) for report/compiled_report.md."""
    def _repl(match: re.Match[str]) -> str:
        bang, alt, target = match.group(1), match.group(2), match.group(3)
        new_target = _rewrite_link_target(target, is_image=(bang == "!"))
        return f"{bang}[{alt}]({new_target})"
    return LINK_RE.sub(_repl, text)


def assemble(files: list[Path]) -> str:
    parts = [HEADER.rstrip()]
    for path in files:
        body = _rewrite_for_compiled(path.read_text(encoding="utf-8").strip())
        parts.append(f"<!-- source: sections/{path.name} -->\n\n" + body)
    return "\n\n---\n\n".join(parts) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate sections and image links only")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH, help="Output Markdown path")
    args = parser.parse_args()

    files = section_files()
    errors = check_sections(files)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    if args.check:
        print(f"OK: {len(files)} sections validated ({', '.join(f.name for f in files)})")
        return 0

    compiled = assemble(files)
    args.output.write_text(compiled, encoding="utf-8")
    print(f"Wrote {args.output} from {len(files)} sections ({len(compiled):,} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
