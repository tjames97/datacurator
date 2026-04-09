"""
tests/test_metadata_store.py
-----------------------------
Unit tests for MetadataStore using moto to mock DynamoDB.

Key concepts:
  - @mock_dynamodb: intercepts all DynamoDB calls and runs them in-memory
  - Testing write then read (put_item → get_all_for_file)
  - Testing GSI queries (query_by_quality)
  - Testing the Decimal conversion helper
"""

import pytest
from decimal import Decimal
from moto import mock_dynamodb

from data_curator.config import AWSConfig
from data_curator.metadata_store import MetadataStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def aws_config() -> AWSConfig:
    return AWSConfig(
        region="us-east-1",
        bucket_name="test-bucket",
        access_key_id="fake-key",
        secret_access_key="fake-secret",
    )


@pytest.fixture
def image_result() -> dict:
    return {
        "analyzer":      "rekognition",
        "s3_key":        "raw/photo.jpg",
        "labels":        [{"name": "Cat", "confidence": 98.0}],
        "top_labels":    ["Cat", "Animal"],
        "label_count":   2,
        "is_safe":       True,
        "quality_score": 0.92,
        "quality_label": "high",
        "quality_reason": "High confidence labels detected",
    }


@pytest.fixture
def audio_result() -> dict:
    return {
        "analyzer":       "transcribe",
        "s3_key":         "raw/interview.mp3",
        "transcript":     "Hello this is a test recording",
        "word_count":     6,
        "confidence":     0.95,
        "job_name":       "datacurator-123-abc",
        "quality_score":  0.45,
        "quality_label":  "medium",
        "quality_reason": "Short transcript",
    }


@pytest.fixture
def low_quality_result() -> dict:
    return {
        "analyzer":      "rekognition",
        "s3_key":        "raw/blank.jpg",
        "labels":        [],
        "top_labels":    [],
        "label_count":   0,
        "is_safe":       True,
        "quality_score": 0.1,
        "quality_label": "low",
        "quality_reason": "No labels detected",
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@mock_dynamodb
def test_ensure_table_creates_table(aws_config):
    """ensure_table_exists() should create the DynamoDB table."""
    import boto3
    store = MetadataStore(aws_config)
    store.ensure_table_exists()

    dynamodb = boto3.resource("dynamodb", region_name="us-east-1")
    tables = [t.name for t in dynamodb.tables.all()]
    assert "DataCuratorMetadata" in tables


@mock_dynamodb
def test_ensure_table_idempotent(aws_config):
    """Calling ensure_table_exists() twice should not raise an error."""
    store = MetadataStore(aws_config)
    store.ensure_table_exists()
    store.ensure_table_exists()


@mock_dynamodb
def test_put_item_stores_image_result(aws_config, image_result):
    """put_item() should store a rekognition result in DynamoDB."""
    store = MetadataStore(aws_config)
    store.ensure_table_exists()
    store.put_item(image_result)

    items = store.get_all_for_file("raw/photo.jpg")
    assert len(items) == 1
    assert items[0]["file_id"] == "raw/photo.jpg"
    assert items[0]["quality_label"] == "high"
    assert items[0]["analyzer"] == "rekognition"


@mock_dynamodb
def test_put_item_stores_audio_result(aws_config, audio_result):
    """put_item() should store a transcribe result including transcript preview."""
    store = MetadataStore(aws_config)
    store.ensure_table_exists()
    store.put_item(audio_result)

    items = store.get_all_for_file("raw/interview.mp3")
    assert len(items) == 1
    assert "transcript_preview" in items[0]
    assert items[0]["analyzer"] == "transcribe"


@mock_dynamodb
def test_get_all_for_file_returns_multiple_versions(aws_config, image_result):
    """get_all_for_file() should return all analyzes of the same file."""
    store = MetadataStore(aws_config)
    store.ensure_table_exists()

    # Store the same file twice (simulating re-analysis)
    store.put_item(image_result)
    store.put_item(image_result)

    items = store.get_all_for_file("raw/photo.jpg")
    assert len(items) == 2


@mock_dynamodb
def test_query_by_quality_returns_high_items(aws_config, image_result, low_quality_result):
    """query_by_quality() should return only items matching the label."""
    store = MetadataStore(aws_config)
    store.ensure_table_exists()
    store.put_item(image_result)       # high quality
    store.put_item(low_quality_result) # low quality

    high_items = store.query_by_quality("high")
    assert len(high_items) == 1
    assert high_items[0]["quality_label"] == "high"


@mock_dynamodb
def test_query_by_quality_min_score_filter(aws_config, image_result, audio_result):
    """query_by_quality() should filter by minimum score within a label."""
    store = MetadataStore(aws_config)
    store.ensure_table_exists()

    # Store two medium items with different scores
    medium_low = {**audio_result, "quality_score": 0.41, "quality_label": "medium"}
    medium_high = {**audio_result, "s3_key": "raw/other.mp3", "quality_score": 0.70, "quality_label": "medium"}

    store.put_item(medium_low)
    store.put_item(medium_high)

    results = store.query_by_quality("medium", min_score=0.60)
    assert len(results) == 1
    assert float(results[0]["quality_score"]) >= 0.60


@mock_dynamodb
def test_delete_all_items(aws_config, image_result, audio_result):
    """delete_all_items() should remove everything from the table."""
    store = MetadataStore(aws_config)
    store.ensure_table_exists()
    store.put_item(image_result)
    store.put_item(audio_result)

    deleted = store.delete_all_items()
    assert deleted == 2

    items = store.get_all_for_file("raw/photo.jpg")
    assert len(items) == 0


def test_to_decimal_conversion(aws_config):
    """_to_decimal() should convert floats to Decimal without precision loss."""
    result = MetadataStore._to_decimal(0.87)
    assert result == Decimal("0.87")
    assert isinstance(result, Decimal)

