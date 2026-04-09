"""
metadata_store.py
-----------------
Storing and querying labelled metadata in AWS DynamoDB.

Key concepts demonstrated here:
  - DynamoDB single-table design: one table holds all data types
  - Partition key + sort key: how DynamoDB organises and retrieves data
  - Global Secondary Index (GSI): querying by attributes other than the primary key
  - Conditional writes: only write if a condition is met (prevents overwrites)
  - boto3 DynamoDB resource vs client: resource gives a higher-level interface
    that handles Python type serialisation automatically (no manual {'S': 'value'})
  - Decimal type: DynamoDB requires Decimal for numbers, not float
"""

import logging
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from typing import Any

import boto3
from boto3.dynamodb.conditions import Key, Attr
from botocore.exceptions import ClientError

from data_curator.config import AWSConfig

logger = logging.getLogger(__name__)

# DynamoDB table name — single table for all data types
TABLE_NAME = "DataCuratorMetadata"

# Global Secondary Index name — allows querying by quality score
QUALITY_INDEX = "quality-score-index"


class MetadataStore:
    """
    Handles all DynamoDB interactions for DataCurator.

    Table schema:
      Partition key: file_id (string) — e.g. "raw/photo.jpg"
      Sort key:      analyzed_at (string) — ISO timestamp of when it was analyzed

    This design lets you store multiple versions of the same file
    (e.g. if you re-analyze it after updating the scorer) and query
    all analyses of a specific file efficiently.

    Global Secondary Index (QUALITY_INDEX):
      Partition key: quality_label (string) — "high", "medium", "low"
      Sort key:      quality_score (number) — 0.0 to 1.0

    This lets you query "give me all high-quality images sorted by score"
    without scanning the entire table.

    Why boto3 resource instead of client here?
    The DynamoDB resource automatically converts Python types to DynamoDB's
    internal format. Without it you'd have to write:
      {"file_id": {"S": "raw/photo.jpg"}, "quality_score": {"N": "0.87"}}
    With it you just write:
      {"file_id": "raw/photo.jpg", "quality_score": Decimal("0.87")}
    Much cleaner for a data-heavy service like DynamoDB.
    """

    def __init__(self, config: AWSConfig):
        session = boto3.Session(
            aws_access_key_id=config.access_key_id,
            aws_secret_access_key=config.secret_access_key,
            region_name=config.region,
        )

        # Using resource (not client) for DynamoDB — cleaner type handling
        self._dynamodb = session.resource("dynamodb")
        self._table = None  # table is set after ensure_table_exists() is called
        self._config = config
        logger.info("MetadataStore initialised")

    # ------------------------------------------------------------------
    # Table management
    # ------------------------------------------------------------------

    def ensure_table_exists(self):
        """
        Create the DynamoDB table if it doesn't exist.
        Safe to call every run — checks first before creating.
        """
        try:
            table = self._dynamodb.Table(TABLE_NAME)
            table.load()  # raises ResourceNotFoundException if table doesn't exist
            self._table = table
            logger.info("DynamoDB table already exists: %s", TABLE_NAME)
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "ResourceNotFoundException":
                self._create_table()
            else:
                raise

    def _create_table(self):
        """
        Create the DynamoDB table with primary key and GSI.

        Key schema:
          - file_id (partition key): groups all analyses of the same file
          - analyzed_at (sort key): orders analyses chronologically
          - partition key + sort key = composite primary key

        GSI (quality-score-index):
          - quality_label (partition key): group by high/medium/low
          - quality_score (sort key): sort by score within each label group
        """
        logger.info("Creating DynamoDB table: %s", TABLE_NAME)

        table = self._dynamodb.create_table(
            TableName=TABLE_NAME,
            KeySchema=[
                {"AttributeName": "file_id",     "KeyType": "HASH"},   # hash key = partition key
                {"AttributeName": "analyzed_at",  "KeyType": "RANGE"},  # range key = sort key
            ],
            AttributeDefinitions=[
                {"AttributeName": "file_id",      "AttributeType": "S"},
                {"AttributeName": "analyzed_at",  "AttributeType": "S"},
                {"AttributeName": "quality_label","AttributeType": "S"},
                {"AttributeName": "quality_score","AttributeType": "N"},
            ],
            GlobalSecondaryIndexes=[
                {
                    "IndexName": QUALITY_INDEX,
                    "KeySchema": [
                        {"AttributeName": "quality_label", "KeyType": "HASH"},
                        {"AttributeName": "quality_score", "KeyType": "RANGE"},
                    ],
                    "Projection": {"ProjectionType": "ALL"}
                }
            ],
            BillingMode="PAY_PER_REQUEST",  # no need to provision throughput — free tier friendly
        )

        # Wait until the table is fully created before returning
        table.wait_until_exists()
        self._table = table
        logger.info("DynamoDB table created: %s", TABLE_NAME)

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def put_item(self, scored_result: dict[str, Any]):
        """
        Store a scored analyzer result in DynamoDB.

        Converts float values to Decimal (DynamoDB's required number type)
        and adds a timestamp for the sort key.

        Args:
            scored_result: The dict returned by QualityScorer.score()
        """
        if self._table is None:
            raise RuntimeError("Call ensure_table_exists() before put_item()")

        now = datetime.now(timezone(timedelta(hours=-7))).isoformat()

        item = {
            # Primary key
            "file_id":      scored_result["s3_key"],
            "analyzed_at":  now,

            # Analysis metadata
            "analyzer":     scored_result.get("analyzer", "unknown"),
            "quality_score": self._to_decimal(scored_result.get("quality_score", 0)),
            "quality_label": scored_result.get("quality_label", "unknown"),
            "quality_reason": scored_result.get("quality_reason", ""),

            # Type-specific fields
            **self._extract_type_fields(scored_result),
        }

        logger.info(
            "Writing to DynamoDB: %s (quality=%s, score=%s)",
            item["file_id"], item["quality_label"], item["quality_score"],
        )

        self._table.put_item(Item=item)
        logger.info("Item written successfully")

    def _extract_type_fields(self, result: dict):
        """
        Extract the most useful type-specific fields to store in DynamoDB.
        We don't store everything — just what's useful for querying and display.
        """
        analyzer = result.get("analyzer", "")

        if analyzer == "rekognition":
            return {
                "top_labels":  result.get("top_labels", []),
                "label_count": result.get("label_count", 0),
                "is_safe":     result.get("is_safe", True),
            }

        if analyzer in ("comprehend", "textract"):
            return {
                "word_count": result.get("word_count", 0),
                "confidence": self._to_decimal(result.get("confidence", 0)),
            }

        if analyzer == "transcribe":
            return {
                "transcript_preview": result.get("transcript", "")[:200],
                "word_count":         result.get("word_count", 0),
                "confidence":         self._to_decimal(result.get("confidence", 0)),
                "job_name":           result.get("job_name", ""),
            }

        return {}

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get_item(self, file_id: str, analyzed_at: str):
        """
        Retrieve a specific analysis result by its primary key.

        Args:
            file_id:     The S3 key of the file (partition key)
            analyzed_at: The ISO timestamp of the analysis (sort key)

        Returns:
            The item dict, or None if not found.
        """
        if self._table is None:
            raise RuntimeError("Call ensure_table_exists() before get_item()")

        response = self._table.get_item(
            Key={"file_id": file_id, "analyzed_at": analyzed_at}
        )
        return response.get("Item")

    def get_all_for_file(self, file_id: str):
        """
        Get all analysis records for a specific file (all timestamps).

        Uses DyionamoDB Query — efficient because it targets a single partitn.

        Args:
            file_id: The S3 key of the file.

        Returns:
            List of item dicts, sorted by analyzed_at ascending.
        """
        if self._table is None:
            raise RuntimeError("Call ensure_table_exists() before get_all_for_file()")

        response = self._table.query(
            KeyConditionExpression=Key("file_id").eq(file_id)
        )
        return response.get("Items", [])

    def query_by_quality(self, quality_label: str, min_score: float = 0.0):
        """
        Query all items with a given quality label above a minimum score.

        Uses the GSI (Global Secondary Index) — without this index, finding
        all "high" quality items would require a full table scan, which is
        slow and expensive. The GSI pre-sorts items by quality_label + quality_score
        so this query is fast regardless of table size.

        Args:
            quality_label: "high", "medium", or "low"
            min_score:     Minimum quality score (0.0–1.0)

        Returns:
            List of matching items, sorted by quality_score ascending.
        """
        if self._table is None:
            raise RuntimeError("Call ensure_table_exists() before query_by_quality()")

        logger.info(
            "Querying GSI for quality_label=%s, min_score=%.2f",
            quality_label, min_score,
        )

        response = self._table.query(
            IndexName=QUALITY_INDEX,
            KeyConditionExpression=(
                Key("quality_label").eq(quality_label) &
                Key("quality_score").gte(Decimal(str(min_score)))
            ),
        )

        items = response.get("Items", [])
        logger.info("Found %d items matching query", len(items))
        return items

    def delete_all_items(self):
        """
        Delete all items from the table — used by cleanup.py at end of session.
        Returns the number of items deleted.
        """
        if self._table is None:
            raise RuntimeError("Call ensure_table_exists() before delete_all_items()")

        response = self._table.scan()
        items = response.get("Items", [])
        count = 0

        with self._table.batch_writer() as batch:
            for item in items:
                batch.delete_item(
                    Key={
                        "file_id":     item["file_id"],
                        "analyzed_at": item["analyzed_at"],
                    }
                )
                count += 1

        logger.info("Deleted %d items from DynamoDB", count)
        return count

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_decimal(value: float | int):
        """
        Convert a float to Decimal for DynamoDB storage.

        DynamoDB does not accept Python floats — it requires Decimal.
        We convert via string to avoid floating-point precision issues.
        e.g. Decimal(0.87) might become Decimal('0.8699999999999...'),
        but Decimal("0.87") is exact.
        """
        return Decimal(str(value))
