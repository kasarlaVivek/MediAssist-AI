"""Optional browser smoke test. Start backend and frontend first.

Install playwright and a Chromium browser before running this script.
Set CHROMIUM_PATH if using an existing system installation.
"""
import os

from playwright.sync_api import sync_playwright


def main():
    with sync_playwright() as p:
        browser_path = os.environ.get("CHROMIUM_PATH")
        options = {"executable_path": browser_path} if browser_path else {}
        browser = p.chromium.launch(**options)
        page = browser.new_page()
        page.goto("http://localhost:5173")
        page.get_by_text("Connected — API is healthy").wait_for(timeout=15000)
        assert page.get_by_role("heading", name="MediAssist AI").is_visible()
        page.route("**/api/health", lambda route: route.abort())
        page.get_by_role("button", name="Check again").click()
        page.get_by_text("Connection failed", exact=False).wait_for(timeout=10000)
        page.unroute("**/api/health")
        page.get_by_role("button", name="Check again").click()
        page.get_by_text("Connected — API is healthy").wait_for(timeout=10000)
        browser.close()
        print("PASS: frontend rendered, connected, handled API failure, and recovered.")


if __name__ == "__main__":
    main()
