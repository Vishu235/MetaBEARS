"""Record the demo run sheet as a fallback video + screenshots (needs the app running on :8501).

    python demo/record_fallback.py
Writes demo/fallback/run_sheet.webm and one PNG per step.
"""
import shutil
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent / "fallback"
OUT.mkdir(exist_ok=True)
CHANGE = {
    "patch_shuffled": "Shuffled — patch from another sample",
    "patch_conflict": "Conflict — patch encodes a wrong sum",
    "half_swap": "Half-swap — swap the two digits (harmless control)",
}
# (step name, change, sample, expected verdict)
TRIAGE = [
    ("01_shuffled_188_caught_task_failure", "patch_shuffled", 188, "REVIEW"),
    ("02_conflict_329_caught_wrong_reason", "patch_conflict", 329, "REVIEW"),
    ("03_conflict_364_correct_accept", "patch_conflict", 364, "ACCEPT"),
    ("04_conflict_415_missed_failure", "patch_conflict", 415, "ACCEPT"),
    ("05_conflict_365_false_alarm", "patch_conflict", 365, "REVIEW"),
    ("06_halfswap_188_accept", "half_swap", 188, "ACCEPT"),
]


def settle(page, hold=2500):
    page.wait_for_timeout(700)
    page.wait_for_selector('[data-testid="stStatusWidget"]', state="detached", timeout=120000)
    page.wait_for_timeout(hold)


def set_number(page, label, value):
    """Type a value and confirm Streamlit committed it (retry if a rerun swallowed the input)."""
    for _ in range(5):
        box = page.get_by_label(label, exact=True)
        box.click()
        box.press("Control+a")
        box.type(str(value), delay=60)
        box.press("Enter")
        settle(page, 1200)
        if page.get_by_label(label, exact=True).input_value() == str(value):
            return
    raise RuntimeError(f"Could not set {label} to {value}")


def verdict(page):
    return page.locator(".verdict h1").first.inner_text().strip()


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    context = browser.new_context(viewport={"width": 1600, "height": 900},
                                  record_video_dir=str(OUT / "_video"),
                                  record_video_size={"width": 1600, "height": 900})
    page = context.new_page()
    page.goto("http://localhost:8501", timeout=120000)
    page.get_by_text("Live triage of a single prediction").wait_for(timeout=180000)
    settle(page, 3000)
    page.screenshot(path=OUT / "00_start.png")

    for name, change, sample, expected in TRIAGE:
        page.get_by_text(CHANGE[change]).click()
        settle(page, 800)
        set_number(page, "Test sample #", sample)
        settle(page, 3500)
        got = verdict(page)
        page.screenshot(path=OUT / f"{name}.png")
        page.mouse.wheel(0, 700)  # show the evidence table in the video
        settle(page, 2500)
        page.screenshot(path=OUT / f"{name}_evidence.png")
        page.mouse.wheel(0, -700)
        settle(page, 600)
        print(f"{name}: {got} (expected {expected})", "OK" if got == expected else "MISMATCH")

    page.get_by_role("tab", name="Unfamiliar inputs").click()
    settle(page, 1000)
    page.get_by_text("OOD-test (unseen combinations)").click()
    settle(page, 800)
    set_number(page, "Sample #", 0)
    settle(page, 3500)
    page.screenshot(path=OUT / "07_ood_0_unfamiliar.png")
    print("07_ood_0:", page.locator(".verdict h1").last.inner_text().strip())
    page.get_by_text("ID-test (seen combinations)").click()
    settle(page, 800)
    set_number(page, "Sample #", 152)
    settle(page, 3500)
    page.screenshot(path=OUT / "08_id_152_familiar.png")
    print("08_id_152:", page.locator(".verdict h1").last.inner_text().strip())

    page.get_by_role("tab", name="Test-set results").click()
    settle(page, 4000)
    page.screenshot(path=OUT / "09_results_tab.png")

    video_path = page.video.path()
    context.close()
    browser.close()

shutil.move(video_path, OUT / "run_sheet.webm")
shutil.rmtree(OUT / "_video", ignore_errors=True)
print("written to", OUT)
