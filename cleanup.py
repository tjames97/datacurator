"""
cleanup.py
----------
Deletes all DataCurator resources from AWS to stay within free tier limits.
Run this at the end of every session.

What it deletes:
  - All objects in your S3 bucket (raw files and transcripts)
  - All items in the DynamoDB table

What it does NOT delete:
  - The S3 bucket itself (keeping it avoids recreating it every session)
  - The DynamoDB table itself (same reason)

Run with:
    python cleanup.py              # interactive — asks for confirmation
    python cleanup.py --force      # skips confirmation prompt
"""

import argparse
import logging
import sys

import boto3
from botocore.exceptions import ClientError
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from data_curator.config import load_config
from data_curator.metadata_store import MetadataStore, TABLE_NAME
from data_curator.logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)
console = Console()


def count_s3_objects(s3_client, bucket: str) -> int:
    """Count how many objects are currently in the S3 bucket."""
    try:
        response = s3_client.list_objects_v2(Bucket=bucket)
        return response.get("KeyCount", 0)
    except ClientError:
        return 0


def count_dynamo_items(dynamodb_resource, table_name: str) -> int:
    """Count how many items are currently in the DynamoDB table."""
    try:
        table = dynamodb_resource.Table(table_name)
        return table.item_count
    except ClientError:
        return 0


def delete_s3_objects(s3_client, bucket: str) -> int:
    """
    Delete all objects from the S3 bucket.
    Uses paginator to handle buckets with more than 1000 objects.
    Returns number of objects deleted.
    """
    paginator = s3_client.get_paginator("list_objects_v2")
    deleted = 0

    for page in paginator.paginate(Bucket=bucket):
        objects = page.get("Contents", [])
        if not objects:
            continue

        delete_payload = {"Objects": [{"Key": obj["Key"]} for obj in objects]}
        s3_client.delete_objects(Bucket=bucket, Delete=delete_payload)
        deleted += len(objects)
        logger.info("Deleted %d S3 objects", len(objects))

    return deleted


def main() -> None:
    parser = argparse.ArgumentParser(description="DataCurator cleanup — delete all AWS resources")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Skip confirmation prompt",
    )
    args = parser.parse_args()

    console.print(Panel.fit(
        "[bold]DataCurator — Cleanup[/bold]\nDeletes all S3 objects and DynamoDB items",
        border_style="red",
    ))

    try:
        config = load_config()
    except ValueError as exc:
        console.print(f"[red]Config error:[/red] {exc}")
        sys.exit(1)

    session = boto3.Session(
        aws_access_key_id=config.access_key_id,
        aws_secret_access_key=config.secret_access_key,
        region_name=config.region,
    )
    s3_client = session.client("s3")
    dynamodb = session.resource("dynamodb")

    # --- Show what will be deleted ---
    s3_count = count_s3_objects(s3_client, config.bucket_name)
    dynamo_count = count_dynamo_items(dynamodb, TABLE_NAME)

    summary = Table(show_header=False, box=None, padding=(0, 2))
    summary.add_column("Resource", style="dim")
    summary.add_column("Count", style="cyan")
    summary.add_row("S3 bucket", config.bucket_name)
    summary.add_row("S3 objects to delete", str(s3_count))
    summary.add_row("DynamoDB table", TABLE_NAME)
    summary.add_row("DynamoDB items to delete", str(dynamo_count))
    console.print(summary)

    # --- Confirmation ---
    if not args.force:
        console.print("\n[yellow]This will permanently delete the above resources.[/yellow]")
        confirm = input("Type 'yes' to continue: ").strip().lower()
        if confirm != "yes":
            console.print("[dim]Cancelled.[/dim]")
            sys.exit(0)

    # --- Delete S3 objects ---
    console.print("\n[bold]Deleting S3 objects…[/bold]")
    try:
        deleted_s3 = delete_s3_objects(s3_client, config.bucket_name)
        console.print(f"[green]✓[/green] Deleted {deleted_s3} S3 objects")
    except ClientError as exc:
        console.print(f"[red]S3 cleanup failed:[/red] {exc}")

    # --- Delete DynamoDB items ---
    console.print("\n[bold]Deleting DynamoDB items…[/bold]")
    try:
        store = MetadataStore(config)
        store.ensure_table_exists()
        deleted_dynamo = store.delete_all_items()
        console.print(f"[green]✓[/green] Deleted {deleted_dynamo} DynamoDB items")
    except ClientError as exc:
        console.print(f"[red]DynamoDB cleanup failed:[/red] {exc}")

    console.print("\n[green]Cleanup complete.[/green] Your AWS account is tidy.\n")


if __name__ == "__main__":
    main()
