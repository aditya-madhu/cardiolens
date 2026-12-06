"""Capture genuine CardioLens Streamlit screenshots in a running browser.

Usage:
    python -m pip install playwright
    python -m playwright install chromium
    python -m streamlit run app.py
    python scripts/capture_screenshots.py --url http://localhost:8501

Requires an already-running app. Does not fabricate or modify screenshots.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://localhost:8501')
    parser.add_argument('--output', default='docs/images/screenshots')
    args = parser.parse_args()
    from playwright.sync_api import sync_playwright
    dest = Path(args.output)
    dest.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        for name, size in [('desktop', {'width': 1440, 'height': 960}), ('mobile', {'width': 390, 'height': 844})]:
            page = browser.new_page(viewport=size, device_scale_factor=1)
            page.goto(args.url, wait_until='domcontentloaded', timeout=60000)
            page.get_by_text('See the patterns.', exact=False).wait_for(timeout=60000)
            page.screenshot(path=str(dest / f'overview-{name}.png'), full_page=True, animations='disabled')
            print(f'Captured {dest / f"overview-{name}.png"}')
            # Capture additional app pages only after the sidebar is visible.
            if name == 'desktop':
                for section in ['Data Explorer', 'Prediction Studio', 'Model Lab', 'Feature Study', 'About']:
                    page.get_by_role('radio', name=section).check()
                    page.wait_for_timeout(1300)
                    target = dest / (section.lower().replace(' ', '-') + '-desktop.png')
                    page.screenshot(path=str(target), full_page=True, animations='disabled')
                    print(f'Captured {target}')
            page.close()
        browser.close()


if __name__ == '__main__':
    main()
