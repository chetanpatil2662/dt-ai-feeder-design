"""Full-page dark-mode screenshot of the running Streamlit app (start it first on port 8501)."""

from pathlib import Path

from playwright.sync_api import sync_playwright

out = str(Path(__file__).resolve().parent.parent / "thesis" / "figures") + "/"
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)
    pg = b.new_page(viewport={"width": 1700, "height": 1000}, device_scale_factor=2, color_scheme="dark")
    pg.goto("http://localhost:8501/?embed_options=dark_theme")
    pg.get_by_role("heading", name="Verification loop").wait_for(timeout=90000)
    pg.wait_for_timeout(4000)
    h = pg.evaluate("""() => {
      const els=[...document.querySelectorAll('[data-testid="stMain"], section.main, [data-testid="stAppViewContainer"], [data-testid="stMainBlockContainer"]')];
      return Math.max(...els.map(e=>e.scrollHeight), document.body.scrollHeight);
    }""")
    print("height", h)
    pg.set_viewport_size({"width": 1700, "height": int(h) + 40})
    pg.wait_for_timeout(3000)
    pg.screenshot(path=out + "fig_streamlit_overview_dark.png")
    b.close()
