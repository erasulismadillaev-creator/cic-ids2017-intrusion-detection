"""Render REPORT.md -> report/DLC_Assignment1_Report_CS-2403.pdf (Markdown -> HTML -> headless Chrome PDF)."""
from __future__ import annotations

from pathlib import Path

import markdown
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "REPORT.md", ROOT / "report" / "DLC_Assignment1_Report_CS-2403.pdf"

CSS = """
@page { size: A4; margin: 16mm 14mm 16mm 14mm; }
body { font-family: -apple-system, 'Helvetica Neue', Arial, sans-serif; font-size: 10.5pt; line-height: 1.42; color: #1a1a1a; }
h1 { font-size: 20pt; border-bottom: 2px solid #333; padding-bottom: 4px; }
h2 { font-size: 15pt; margin-top: 22px; border-bottom: 1px solid #bbb; padding-bottom: 3px; page-break-after: avoid; }
h3 { font-size: 12.5pt; margin-top: 16px; page-break-after: avoid; }
h4 { font-size: 11pt; page-break-after: avoid; }
table { border-collapse: collapse; margin: 8px 0 12px 0; font-size: 9pt; page-break-inside: avoid; }
th, td { border: 1px solid #ccc; padding: 3px 6px; text-align: left; vertical-align: top; }
th { background: #f0f0f0; }
code { font-family: Menlo, Consolas, monospace; font-size: 8.8pt; background: #f5f5f5; padding: 0 2px; }
pre { background: #f5f5f5; padding: 8px; font-size: 8.5pt; white-space: pre-wrap; page-break-inside: avoid; }
img { max-width: 100%; display: block; margin: 6px auto; page-break-inside: avoid; }
blockquote { border-left: 3px solid #999; margin: 8px 0; padding: 2px 10px; color: #444; background: #fafafa; }
"""


def main() -> None:
    body = markdown.markdown(SRC.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "toc", "sane_lists"])
    html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
    tmp = ROOT / "_report_tmp.html"          # at repo root so relative image paths resolve
    OUT.parent.mkdir(exist_ok=True)
    tmp.write_text(html, encoding="utf-8")
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page()
            page.goto(tmp.as_uri())
            page.wait_for_load_state("networkidle")
            page.pdf(path=str(OUT), format="A4", print_background=True,
                     display_header_footer=True, header_template="<span></span>",
                     footer_template="<div style='font-size:8px;width:100%;text-align:center;color:#777'>"
                                     "DLC Assignment 1 · CIC-IDS2017 Intrusion Detection · CS-2403 · page <span class='pageNumber'></span>"
                                     " / <span class='totalPages'></span></div>",
                     margin={"top": "16mm", "bottom": "16mm", "left": "14mm", "right": "14mm"})
            browser.close()
    finally:
        tmp.unlink(missing_ok=True)
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
