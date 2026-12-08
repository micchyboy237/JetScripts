from playwright.sync_api import sync_playwright


def verify_gpu_acceleration():
    with sync_playwright() as p:
        # Launch with GPU flags enabled
        browser = p.chromium.launch(
            headless=False,  # Headed mode is easier for visual verification
            args=[
                "--use-gl=egl",  # Force EGL for macOS/Linux GPU acceleration [[41]]
                "--enable-gpu-rasterization",
            ],
        )
        page = browser.new_page()

        # Navigate to the internal GPU status page
        page.goto("chrome://gpu")

        # Wait for the status list to load
        page.wait_for_selector(".feature-status-list")

        # Check for "Hardware accelerated" text in the feature status
        content = page.text_content(".feature-status-list")

        if "Hardware accelerated" in content:
            print("✅ SUCCESS: GPU Hardware Acceleration is ENABLED.")
        else:
            print("❌ FAIL: GPU is likely using Software Rendering.")

        # Optional: Take a screenshot of the status page
        page.screenshot(path="gpu_status_check.png")
        browser.close()


if __name__ == "__main__":
    verify_gpu_acceleration()
