"""Exercise the real upload and inference interface in Chromium."""
from pathlib import Path
from playwright.sync_api import sync_playwright

Path("results").mkdir(exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width":1440,"height":1000})
    page.goto("http://127.0.0.1:8501")
    page.get_by_role("heading",name="PCB Inspection Lab").wait_for(timeout=60000)
    for label in ("normal","defect"):
        sample = sorted((Path("data/val")/label).glob("*.png"))[0]
        page.locator('input[type="file"]').set_input_files(str(sample))
        page.get_by_text("Predicted class",exact=True).wait_for(timeout=60000)
        page.wait_for_timeout(2000)
        page.screenshot(path=f"results/pcb-ui-{label}.png",full_page=True)
    browser.close()
