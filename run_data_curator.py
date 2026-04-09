"""
run_data_curator.py
-----------

Processes all sample files, scores them, stores metadata in DynamoDB,
then queries the results back out to show the full loop working.

Run with:
    python run_data_curator.py               # full run, writes to DynamoDB
    python run_data_curator.py --dry-run     # analyze and score only, no DynamoDB writes
    python run_data_curator.py --query-only  # skip processing, just query existing DynamoDB data
"""

import sys
import logging
import argparse
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from data_curator.config import load_config
from data_curator.pipeline import Pipeline
from data_curator.logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)
console = Console()


def quality_colour(label: str):
    return {"high": "green", "medium": "yellow", "low": "red"}.get(label, "white")


def print_summary_table(summary):
    """Print a rich table summarising all pipeline results."""
    table = Table(title="Pipeline results", show_header=True, header_style="bold")
    table.add_column("File", style="cyan")
    table.add_column("Analyzer")
    table.add_column("Score", justify="right")
    table.add_column("Label")
    table.add_column("Stored")
    table.add_column("Status")

    for r in summary.results:
        label_colour = quality_colour(r.quality_label)
        table.add_row(
            Path(r.file_path).name,
            r.analyzer,
            f"{r.quality_score:.2f}" if r.success else "—",
            f"[{label_colour}]{r.quality_label}[/{label_colour}]" if r.success else "—",
            "[green]yes[/green]" if r.stored else "[dim]no[/dim]",
            "[green]OK[/green]" if r.success else f"[red]FAILED[/red]",
        )

    console.print(table)

    # Counts row
    console.print(
        f"\nTotal: [cyan]{summary.total}[/cyan]  "
        f"Succeeded: [green]{summary.succeeded}[/green]  "
        f"Failed: [red]{summary.failed}[/red]  "
        f"Stored: [cyan]{summary.stored}[/cyan]\n"
        f"Quality breakdown — "
        f"[green]High: {summary.high_quality}[/green]  "
        f"[yellow]Medium: {summary.medium_quality}[/yellow]  "
        f"[red]Low: {summary.low_quality}[/red]"
    )


def print_dynamo_results(items: list[dict]):
    """Print items retrieved from DynamoDB."""
    if not items:
        console.print("[dim]No high-quality items found in DynamoDB yet.[/dim]")
        return

    table = Table(title="High-quality items from DynamoDB", show_header=True, header_style="bold")
    table.add_column("File", style="cyan")
    table.add_column("Analyzer")
    table.add_column("Score", justify="right")
    table.add_column("Stored at")

    for item in items:
        table.add_row(
            item.get("file_id", "").split("/")[-1],
            item.get("analyzer", ""),
            str(item.get("quality_score", "")),
            item.get("analyzed_at", "")[:19],  # trim microseconds
        )

    console.print(table)


def main():
    parser = argparse.ArgumentParser(description="DataCurator full pipeline")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Analyze and score files without writing to DynamoDB",
    )
    parser.add_argument(
        "--query-only",
        action="store_true",
        help="Skip processing and just query existing DynamoDB data",
    )
    args = parser.parse_args()

    mode = "dry run" if args.dry_run else ("query only" if args.query_only else "full pipeline")
    console.print(Panel.fit(
        f"[bold]DataCurator[/bold]\nFull end-to-end pipeline ({mode})",
        border_style="cyan",
    ))

    try:
        config = load_config()
    except ValueError as exc:
        console.print(f"[red]Config error:[/red] {exc}")
        sys.exit(1)

    pipeline = Pipeline(config, dry_run=args.dry_run)
    pipeline.setup()

    # --- Query only mode ---
    if args.query_only:
        console.print("\n[bold]Querying DynamoDB for high-quality items…[/bold]")
        items = pipeline.query_high_quality(min_score=0.75)
        print_dynamo_results(items)
        return

    # --- Collect sample files ---
    sample_dir = Path("sample_files")
    supported_extensions = {".jpg", ".jpeg", ".png", ".mp3", ".mp4", ".wav", ".txt", ".pdf"}
    files = [
        f for f in sample_dir.iterdir()
        if f.is_file() and f.suffix.lower() in supported_extensions
    ]

    if not files:
        console.print(
            "[yellow]No sample files found in sample_files/[/yellow]\n"
            "Add images (.jpg), audio (.mp3), or text (.txt) files and rerun."
        )
        sys.exit(0)

    console.print(f"\nFound [cyan]{len(files)}[/cyan] file(s) to process:\n")
    for f in files:
        console.print(f"  [dim]•[/dim] {f.name}")

    # --- Run the pipeline ---
    console.print("\n[bold]Running pipeline…[/bold]\n")
    summary = pipeline.process_batch(files)

    # --- Print results ---
    console.print()
    print_summary_table(summary)

    # --- Query DynamoDB to show the full loop ---
    if not args.dry_run:
        console.print("\n[bold]Querying DynamoDB for high-quality results…[/bold]")
        items = pipeline.query_high_quality(min_score=0.0)
        print_dynamo_results(items)

    console.print(
        f"\n[green]Process complete.[/green] "
        "Run [cyan]pytest tests/ -v[/cyan] to verify all tests pass.\n"
    )


if __name__ == "__main__":
    main()
