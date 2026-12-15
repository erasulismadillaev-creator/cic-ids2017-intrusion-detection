"""Capture screenshots of the executed notebooks.

1. Every code cell tagged ``shot-*`` in notebooks/*.ipynb is rendered (nbconvert, JupyterLab
   HTML template) and captured element-by-element (code + output) -> screenshots/<tag>.png
2. Optionally (--lab) a screenshot of the notebook opened in a local JupyterLab server.

Uses Playwright driving the locally installed Google Chrome (headless).
Usage:  python tools/make_screenshots.py [--lab]
"""
from __future__ import annotations

import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
NB_DIR, OUT = ROOT / "notebooks", ROOT / "screenshots"
JUPYTER = Path(sys.executable).with_name("jupyter")


def cell_shots(page, html_dir: Path) -> int:
    n = 0
    for html in sorted(html_dir.glob("*.html")):
        page.goto(html.as_uri())
        page.wait_for_load_state("networkidle")
        cells = page.locator('div.jp-Cell[class*="celltag_shot-"]')
        for i in range(cells.count()):
            cell = cells.nth(i)
            tag = next(c for c in cell.get_attribute("class").split() if c.startswith("celltag_shot-"))
            name = tag.removeprefix("celltag_shot-")
            cell.scroll_into_view_if_needed()
            cell.screenshot(path=str(OUT / f"{name}.png"))
            n += 1
            print("  saved", name)
    return n


def lab_shots(browser) -> None:
    token, port = secrets.token_hex(16), 8899
    srv = subprocess.Popen([str(JUPYTER), "lab", "--no-browser", f"--port={port}", f"--IdentityProvider.token={token}",
                            f"--ServerApp.root_dir={ROOT}", "--ServerApp.ip=127.0.0.1"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(6)
        page = browser.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1.5)
        for nb, name in (("03_pytorch_mlp.ipynb", "LAB-03-mlp"), ("04_benchmark_shift_errors.ipynb", "LAB-04-benchmark")):
            page.goto(f"http://127.0.0.1:{port}/lab/tree/notebooks/{nb}?token={token}")
            page.wait_for_selector(".jp-Notebook", timeout=60000)
            time.sleep(4)
            for label in ("No", "Dismiss", "Close"):
                btn = page.get_by_role("button", name=label)
                if btn.count():
                    btn.first.click()
            time.sleep(1)
            page.screenshot(path=str(OUT / f"{name}.png"))
            print("  saved", name)
    finally:
        srv.terminate()


def main() -> None:
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for nb in sorted(NB_DIR.glob("0*.ipynb")):
            subprocess.run([str(JUPYTER), "nbconvert", "--to", "html", str(nb), "--output-dir", str(tmp)],
                           check=True, capture_output=True)
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page(viewport={"width": 1250, "height": 900}, device_scale_factor=1.5)
            print("Cell screenshots:")
            n = cell_shots(page, tmp)
            if "--lab" in sys.argv:
                print("JupyterLab screenshots:")
                lab_shots(browser)
            browser.close()
    print(f"done: {n} cell screenshots in {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
