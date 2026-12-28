"""Render real excerpts of the project code as editor-style screenshots (PNG).
The code is read from the actual files at the given line ranges; nothing is retyped."""

import pathlib

from playwright.sync_api import sync_playwright
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "thesis/figures/code"
OUT.mkdir(parents=True, exist_ok=True)

SHOTS = [
    ("code_sizing_checks", "dt/sizing.py", 82, 112),
    ("code_search", "dt/sizing.py", 148, 158),
    ("code_network", "dt/network.py", 71, 90),
    ("code_short_circuit", "dt/network.py", 134, 150),
    ("code_scenarios", "dt/scenarios.py", 28, 58),
    ("code_model", "dt/ai.py", 22, 34),
    ("code_groupkfold", "scripts/train_ai.py", 81, 101),
    ("code_ai_assisted", "dt/ai.py", 86, 103),
    ("code_twin_loop", "dt/twin.py", 55, 71),
]

fmt = HtmlFormatter(style="github-dark", nowrap=True)
CSS = (
    fmt.get_style_defs(".code")
    + """
body{margin:0;background:#0d1117;font-family:-apple-system,Helvetica,Arial,sans-serif}
.win{display:inline-block;border:1px solid #30363d;border-radius:7px;overflow:hidden;background:#0d1117;margin:0}
.bar{background:#161b22;border-bottom:1px solid #30363d;height:26px;display:flex;align-items:center;padding:0 10px}
.dot{width:11px;height:11px;border-radius:50%;margin-right:7px}
.tab{margin-left:14px;background:#fff;border:1px solid #d0d0d0;border-bottom:none;border-radius:5px 5px 0 0;
     padding:5px 12px 6px;font-size:12px;color:#333;position:relative;top:4px}
.tab b{font-weight:600}.tab span{color:#888}
.body{display:flex;font-family:Menlo,Monaco,monospace;font-size:13px;line-height:19px;padding:8px 0}
.ln{color:#6e7681;text-align:right;padding:0 12px 0 14px;user-select:none;border-right:1px solid #30363d}
.code{padding:0 18px 0 12px;white-space:pre;color:#e6edf3;background:#0d1117}
"""
)


def page(rel, a, b):
    lines = (ROOT / rel).read_text().splitlines()[a - 1 : b]
    code = highlight("\n".join(lines), PythonLexer(), fmt)
    ln = "\n".join(str(i) for i in range(a, b + 1))
    d, name = rel.rsplit("/", 1) if "/" in rel else ("", rel)
    return f"""<html><head><style>{CSS}</style></head><body><div class="win" id="w">
<div class="body"><pre class="ln" style="margin:0;font:inherit">{ln}</pre><pre class="code" style="margin:0;font:inherit">{code}</pre></div>
</div></body></html>"""


with sync_playwright() as p:
    br = p.chromium.launch(channel="chrome", headless=True)
    pg = br.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=3)
    for name, rel, a, b in SHOTS:
        pg.set_content(page(rel, a, b))
        pg.locator("#w").screenshot(path=str(OUT / f"{name}.png"))
        print(name, rel, a, b)
    br.close()
