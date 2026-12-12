# JetScripts/libs/llama_cpp/embedding/run_embedding_parallel.py
from __future__ import annotations

import logging
import statistics
import sys
import time

from jet.adapters.llama_cpp.embed_utils import (
    configure_embed_pool,
    embed,
    shutdown_embed_pool,
)
from rich.console import Console
from rich.table import Table

console = Console()
logger = logging.getLogger("llama_embed")

# --- Settings -------------------------------------------------------------- #
SERVER_SLOTS = 4  # must match `--parallel` in your llama-server command
MAX_WORKERS = 4  # client threads (start low; the benchmark will tell you more)
BATCH_SIZE = 8  # texts per request
DOC_PREFIX = "search_document: "  # nomic-embed-text-v2-moe needs a task prefix


def timed_batch_embed(
    texts: list[str],
    batch_size: int,
    max_workers: int | None = None,
) -> tuple[list[list[float]], float]:
    """Run batch embed and return results + wall-clock time in seconds."""
    start = time.perf_counter()
    embeddings = embed(
        texts,
        batch_size=batch_size,
        max_workers=max_workers,
        prefix=DOC_PREFIX,
    )
    elapsed = time.perf_counter() - start
    return embeddings, elapsed


ORIGINAL_DOCS = [
    "Our return policy allows returns within 30 days of purchase with original packaging.",
    "To reset your password, click 'Forgot Password' on the login page and follow the email instructions.",
    "The Premium plan includes unlimited storage, priority support, and advanced analytics.",
    "We support payments via credit card, PayPal, and bank transfer in most countries.",
    "If your order is delayed, please check tracking or contact support with your order ID.",
    "All devices come with a 1-year warranty covering manufacturing defects.",
    "To cancel subscription, go to Account Settings > Billing > Cancel Subscription.",
    "Our app is available on iOS 15+ and Android 10+ devices.",
    "For bulk orders over 100 units, please contact sales@company.com for custom pricing.",
    "Data is encrypted in transit (TLS 1.3) and at rest (AES-256).",
    "You can export your data anytime from Settings > Privacy > Export Data.",
    "Troubleshooting steps for login issues: clear cache, try incognito, check credentials.",
    "We offer free shipping on orders over $50 in the continental US.",
    "Product X is not compatible with older OS versions prior to 2022.",
    "To request a refund, submit a ticket with proof of purchase and reason.",
    "Our team responds to support tickets within 24 hours on business days.",
    "Two-factor authentication can be enabled under Security Settings to protect your account.",
    "The mobile app requires at least 200MB of free storage space for offline mode.",
    "Enterprise customers can request dedicated SLAs through their account manager.",
    "Billing cycles are monthly by default; annual plans receive a 15% discount.",
    "API rate limits are set to 1000 requests per minute for standard tier accounts.",
    "Dark mode can be toggled in Display Preferences or follows system settings automatically.",
    "Deleted files remain in the Trash folder for 30 days before permanent removal.",
    "Integration with Slack requires admin approval and OAuth configuration.",
    "Firmware updates are pushed automatically when devices are connected to Wi-Fi.",
    "Guest users can view shared documents but cannot edit or download them.",
    "Search supports boolean operators: AND, OR, NOT, and quoted phrases.",
    "Account verification emails may take up to 10 minutes; check spam folders.",
    "The dashboard refreshes every 60 seconds; manual refresh is available via the toolbar.",
    "Multi-currency support is available for invoices in USD, EUR, GBP, and JPY.",
    "Keyboard shortcuts: Ctrl+S saves, Ctrl+Z undoes, Ctrl+F opens search.",
    "Session timeout occurs after 30 minutes of inactivity for security purposes.",
    "Custom domains require DNS CNAME record configuration and SSL validation.",
    "Audit logs retain user activity records for 90 days on Business plans.",
    "Push notifications can be customized per channel in Notification Settings.",
    "File uploads are limited to 500MB per file on Standard plans.",
    "SSO integration supports SAML 2.0 and OIDC protocols for enterprise identity providers.",
    "Maintenance windows are scheduled Sundays 2-4 AM UTC; status page provides updates.",
    "Accessibility features include screen reader support and high contrast mode.",
    "Webhooks can be configured to trigger on user creation, deletion, and plan changes.",
    "Historical reports can be generated for any date range up to 2 years back.",
    "Team workspaces allow role-based access control with Admin, Editor, and Viewer roles.",
    "Browser extensions are available for Chrome, Firefox, Edge, and Safari.",
    "Data residency options include US-East, EU-West, and AP-Southeast regions.",
    "Onboarding sessions are complimentary for teams of 10 or more users.",
    "Password requirements: minimum 12 characters, including uppercase, number, and symbol.",
    "Shared links expire after 7 days unless set to 'No Expiration' by admins.",
    "CSV exports include UTF-8 BOM for compatibility with Excel international characters.",
    "Mobile biometric unlock supports Face ID, Touch ID, and Android fingerprint sensors.",
    "Compliance certifications: SOC 2 Type II, ISO 27001, GDPR, and HIPAA eligible.",
    "Automated backups run daily at midnight UTC and are retained for 30 days.",
    "Video conferencing integrations supported: Zoom, Teams, Meet, and Webex.",
    "Usage analytics show active users, feature adoption, and session duration trends.",
    "Invitation emails are valid for 72 hours; expired invites must be resent.",
    "Custom fields can be added to user profiles via Admin Console > User Schema.",
    "Rate limit exceeded errors return HTTP 429 with Retry-After header guidance.",
    "Localization available in 28 languages; UI language follows browser preference.",
    "Document version history retains last 50 versions with restore capability.",
    "API keys should be rotated every 90 days; old keys are immediately invalidated.",
    "Offline sync conflicts are resolved using last-write-wins strategy by default.",
    "Email digest frequency options: real-time, daily summary, or weekly roundup.",
    "Hardware accessories ship separately and may arrive 3-5 days after main device.",
    "Beta features can be opted into via Labs section in Settings; feedback encouraged.",
    "GDPR data subject requests processed within 30 days per regulatory requirement.",
    "Load balancers distribute traffic across three availability zones for redundancy.",
    "Comment threads support @mentions, emoji reactions, and markdown formatting.",
    "Trial periods last 14 days with full feature access; no credit card required.",
    "DNS propagation for custom domains typically completes within 1-24 hours.",
    "Memory usage optimization tips: close unused tabs, reduce sync frequency.",
    "Incident reports published post-mortem within 5 business days of resolution.",
    "Third-party app marketplace contains 200+ verified integrations.",
    "User provisioning via SCIM automates onboarding/offboarding with IdP sync.",
    "Color-blind friendly palettes available in chart visualization settings.",
    "Maximum concurrent sessions per user: 5 devices simultaneously.",
    "Archive storage costs $0.004/GB/month after exceeding included quota.",
    "Penetration testing conducted quarterly by independent third-party firms.",
    "Calendar sync supports Google Calendar, Outlook, and Apple Calendar natively.",
    "Error messages include correlation IDs for faster support troubleshooting.",
    "Feature flags allow gradual rollout to percentage-based user cohorts.",
    "Print-friendly PDF exports respect page breaks and hide navigation elements.",
    "Network requirements: outbound HTTPS 443, WebSocket 8080, UDP 3478 for media.",
    "User impersonation audit trail logged for compliance and security reviews.",
    "Template library includes 50+ pre-built workflows for common use cases.",
    "Latency SLA: p99 < 200ms for API endpoints in primary region.",
    "Deprecation notices provided 6 months before feature removal with migration guides.",
    "Collaborative editing supports up to 25 simultaneous cursors per document.",
    "Tax exemption certificates uploaded via Billing > Tax Settings for validation.",
    "SDKs available for Python, Node.js, Go, Ruby, Java, and .NET.",
    "Disaster recovery RTO < 4 hours, RPO < 1 hour for critical systems.",
    "Feedback widget collects NPS scores and qualitative comments in-app.",
    "Role inheritance simplifies permission management across nested team structures.",
    "Certificate pinning enforced on mobile apps to prevent MITM attacks.",
    "Scheduled maintenance notifications sent 48 hours in advance via email and banner.",
    "Data anonymization options for analytics to comply with privacy regulations.",
    "CLI tool supports scripting automation with JSON output and exit codes.",
    "White-label options remove branding for agency and reseller partners.",
]

SAMPLE_DOCS = ORIGINAL_DOCS


def make_unique_docs(n: int) -> list[str]:
    """Build n unique texts by tagging copies of the samples (dedup removes exact repeats)."""
    return [f"{ORIGINAL_DOCS[i % len(ORIGINAL_DOCS)]} (ref {i})" for i in range(n)]


def benchmark(
    configs: list[tuple[int, int]],
    n_docs: int = 480,
    repeats: int = 3,
) -> None:
    """Compare (workers, batch_size) pairs. Reports the median of ``repeats`` runs."""
    previous_level = logger.level
    logger.setLevel(logging.WARNING)  # keep per-run output clean
    docs = make_unique_docs(n_docs)

    try:
        console.print("[dim]Warm-up run (not timed)...[/dim]")
        embed(docs[:32], prefix=DOC_PREFIX, show_progress=False)

        table = Table(
            title=f"Embedding benchmark: {n_docs} docs, median of {repeats} runs"
        )
        for col in ("Workers", "Batch", "In flight", "Median s", "Docs/sec"):
            table.add_column(col, justify="right")

        for workers, bs in configs:
            shutdown_embed_pool()  # pool size is fixed at first use
            configure_embed_pool(workers)
            times: list[float] = []
            for run in range(repeats):
                start = time.perf_counter()
                embed(docs, prefix=DOC_PREFIX, batch_size=bs, show_progress=False)
                times.append(time.perf_counter() - start)
                console.print(
                    f"[dim]workers={workers} batch={bs} run {run + 1}: "
                    f"{times[-1]:.2f}s[/dim]"
                )
            med = statistics.median(times)
            table.add_row(
                str(workers),
                str(bs),
                str(workers * bs),
                f"{med:.2f}",
                f"{n_docs / med:.1f}",
            )

        console.print(table)
    finally:
        logger.setLevel(previous_level)
        shutdown_embed_pool()


if __name__ == "__main__":
    # Show the concurrency report; keep every other library quiet.
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logger.setLevel(logging.INFO)

    console.rule("llama.cpp Embedding Server Performance Demo")
    console.print(
        "\n[bold cyan]Scenario:[/bold cyan] Indexing customer support articles "
        "for semantic search in a helpdesk RAG system.\n"
        "Goal: Measure embedding throughput and verify concurrency.\n"
    )
    console.print(f"[green]Dataset size:[/green] {len(SAMPLE_DOCS)} documents")
    console.print(
        f"[green]Client:[/green] {MAX_WORKERS} workers x batch_size={BATCH_SIZE} "
        f"= {MAX_WORKERS * BATCH_SIZE} texts in flight | "
        f"[green]Server:[/green] --parallel {SERVER_SLOTS}\n"
    )

    configure_embed_pool(MAX_WORKERS)  # must run before the first embed()
    embeddings, time_taken = timed_batch_embed(
        SAMPLE_DOCS, batch_size=BATCH_SIZE, max_workers=MAX_WORKERS
    )
    throughput = len(SAMPLE_DOCS) / time_taken if time_taken > 0 else 0
    console.print(
        f"→ Processed {len(SAMPLE_DOCS)} docs in {time_taken:.2f} seconds "
        f"| ~{throughput:.1f} docs/sec\n"
    )
    console.print(
        "[yellow]Tip:[/yellow] Run with [bold]--benchmark[/bold] to compare "
        "worker / batch-size settings on 480 unique texts."
    )

    if "--benchmark" in sys.argv:
        benchmark([(3, 2), (1, 8), (2, 8), (2, 16), (3, 8), (2, 32)])
    else:
        shutdown_embed_pool()
