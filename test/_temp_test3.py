import time

import psutil
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table


class SystemMonitor:
    def __init__(self):
        self.console = Console()
        self.is_running = False

    def generate_table(self) -> Table:
        """Generates a table with current CPU and Memory stats."""
        table = Table(show_header=False, box=None)

        # CPU Usage
        cpu_percent = psutil.cpu_percent(interval=0.1)
        cpu_color = "red" if cpu_percent > 80 else "green"

        # Memory Usage
        memory = psutil.virtual_memory()
        mem_percent = memory.percent
        mem_used_gb = memory.used / (1024**3)
        mem_total_gb = memory.total / (1024**3)
        mem_color = "red" if mem_percent > 80 else "cyan"

        table.add_row("[bold]CPU Usage:", f"[{cpu_color}]{cpu_percent}%[/{cpu_color}]")
        table.add_row(
            "[bold]Memory Used:",
            f"[{mem_color}]{mem_used_gb:.2f} GB / {mem_total_gb:.2f} GB ({mem_percent}%)[/{mem_color}]",
        )

        return table

    def start_monitoring(self):
        """Starts the live monitoring display."""
        self.is_running = True
        layout = Layout()
        layout.split_column(Layout(name="header", size=3), Layout(name="body"))

        with Live(layout, refresh_per_second=4, screen=True) as live:
            while self.is_running:
                header_panel = Panel(
                    "[bold blue]Live System Monitor[/bold blue]", border_style="blue"
                )
                body_panel = Panel(
                    self.generate_table(), title="System Stats", border_style="green"
                )

                layout["header"].update(header_panel)
                layout["body"].update(body_panel)
                time.sleep(0.25)

    def stop_monitoring(self):
        self.is_running = False


import threading
import time

from playwright.sync_api import sync_playwright

# from monitor import SystemMonitor


def run_heavy_web_task(page):
    """Simulates a heavy web task that might use GPU/CPU."""
    page.goto("https://threejs.org/examples/")
    # Wait for 3D content to load and render
    page.wait_for_timeout(5000)
    page.screenshot(path="3d_render_test.png")


def main():
    # 1. Start the System Monitor in a separate thread
    monitor = SystemMonitor()
    monitor_thread = threading.Thread(target=monitor.start_monitoring)
    monitor_thread.daemon = True  # Ensures thread exits when main program exits
    monitor_thread.start()

    print("Starting Playwright Test with Live Monitoring...")

    try:
        with sync_playwright() as p:
            # 2. Launch Browser with GPU Optimization for M1
            browser = p.chromium.launch(
                headless=False,  # Set to True if you don't need to see the browser
                args=[
                    "--use-gl=egl",  # Enable GPU acceleration [[41]]
                    "--enable-gpu-rasterization",
                    "--disable-software-rasterizer",
                ],
            )

            context = browser.new_context(viewport={"width": 1920, "height": 1080})
            page = context.new_page()

            # 3. Run the test task
            run_heavy_web_task(page)

            browser.close()

    finally:
        # 4. Stop the monitor
        monitor.stop_monitoring()
        monitor_thread.join(timeout=2)
        print("\nTest Completed. Monitoring stopped.")


if __name__ == "__main__":
    main()
