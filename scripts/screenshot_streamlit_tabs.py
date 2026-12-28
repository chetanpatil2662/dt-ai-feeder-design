"""Dark full-height screenshots of every Streamlit tab, with changed inputs (thesis Appendix G).

Needs the app running:  .venv/bin/streamlit run app/streamlit_app.py --server.port 8501
Run:  .venv/bin/python scripts/screenshot_streamlit_tabs.py
"""

from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent.parent / "thesis" / "figures" / "streamlit"
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://localhost:8501/?embed_options=dark_theme"
W = 1700


def settle(pg, ms=2500):
    pg.wait_for_timeout(600)
    try:
        pg.wait_for_selector('[data-testid="stStatusWidget"]', state="detached", timeout=60000)
    except Exception:
        pass
    pg.wait_for_timeout(ms)


def shot(pg, name):
    settle(pg)
    h = pg.evaluate("""() => {
      const els=[...document.querySelectorAll('[data-testid="stMain"], section.main, [data-testid="stAppViewContainer"], [data-testid="stMainBlockContainer"]')];
      return Math.max(...els.map(e=>e.scrollHeight), document.body.scrollHeight);
    }""")
    pg.set_viewport_size({"width": W, "height": int(h) + 40})
    settle(pg, 2500)
    pg.screenshot(path=str(OUT / f"{name}.png"))
    print(name, h)


def fresh(b):
    pg = b.new_page(viewport={"width": W, "height": 1000}, device_scale_factor=2, color_scheme="dark")
    pg.goto(URL)
    pg.get_by_role("heading", name="Verification loop").wait_for(timeout=90000)
    settle(pg)
    return pg


def tab(pg, name):
    pg.get_by_role("tab", name=name).click()
    settle(pg)


def select(pg, index, text):
    box = pg.locator('[data-testid="stSelectbox"]').nth(index)
    box.click()
    pg.keyboard.type(text)
    pg.wait_for_timeout(500)
    pg.keyboard.press("Enter")
    settle(pg)


def slide(pg, label, steps):
    s = pg.get_by_role("slider", name=label)
    s.focus()
    for _ in range(abs(steps)):
        pg.keyboard.press("ArrowRight" if steps > 0 else "ArrowLeft")
    settle(pg, 800)


with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)

    # 1 feeder check, C-001 (base case: design passes)
    pg = fresh(b)
    tab(pg, "Feeder check")
    shot(pg, "st_feeder_c001")
    pg.close()
    # 2 feeder check, C-043 (design fails running and starting VD)
    pg = fresh(b)
    tab(pg, "Feeder check")
    select(pg, 1, "C-043")
    shot(pg, "st_feeder_c043")
    pg.close()
    # 3 network tab, conventional design
    pg = fresh(b)
    tab(pg, "Network")
    shot(pg, "st_network_design")
    pg.close()
    # 4 network tab, DT selection, transformer 1600 kVA and diversity 1.0
    pg = fresh(b)
    pg.get_by_text("Network", exact=True).first.click()  # sidebar expander
    settle(pg, 800)
    slide(pg, "Load diversity (running loads)", 4)
    tr = pg.get_by_label("PMCC-1 transformer [kVA]")
    tr.fill("1600")
    tr.press("Enter")
    settle(pg)
    tab(pg, "Network")
    pg.get_by_text("DT selection (verified)").click()
    settle(pg)
    shot(pg, "st_network_dt_1600kva")
    pg.close()
    # 5 what-if: C-001 with +50 % load, +30 % length, 20 % future margin
    pg = fresh(b)
    tab(pg, "What-if")
    slide(pg, "Load change [%]", 10)
    slide(pg, "Length change [%]", 6)
    slide(pg, "Future load margin [%]", 4)
    shot(pg, "st_whatif_c001")
    pg.close()
    # 6 all feeders, only disagreements
    pg = fresh(b)
    tab(pg, "All feeders")
    pg.get_by_text("Only feeders where the DT disagrees with the design").click()
    settle(pg)
    shot(pg, "st_all_feeders")
    pg.close()
    # 7 overview with I_k'' from the DT and lowest total cost
    pg = fresh(b)
    pg.get_by_text("I_k'' from the DT (IEC 60909)").click()
    settle(pg)
    pg.get_by_text("Search space", exact=True).click()
    settle(pg, 800)
    pg.get_by_text("Lowest total cost (capex + losses)").click()
    settle(pg)
    shot(pg, "st_overview_ik_toc")
    pg.close()
    b.close()
