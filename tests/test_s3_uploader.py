"""
tests/test_s3_uploader.py
--------------------------
Unit tests for S3Uploader using moto — a library that intercepts boto3
calls and simulates AWS services locally.

Key testing concepts shown here:
  - @mock_s3 decorator: redirects all S3 API calls to an in-memory fake
  - pytest fixtures: set up shared state (bucket, uploader) before each test
  - tmp_path: pytest's built-in fixture for temporary files
  - Testing the "sad path" (file not found, wrong bucket)
"""

import pytest
import boto3
from moto import mock_s3
from pathlib import Path

from data_curator.config import AWSConfig
from data_curator.s3_uploader import S3Uploader


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def aws_config() -> AWSConfig:
    """Fake AWS config — moto doesn't care what the credentials are."""
    return AWSConfig(
        region="us-east-1",
        bucket_name="test-datacurator-bucket",
        access_key_id="fake-key",
        secret_access_key="fake-secret",
    )


@pytest.fixture
def sample_image(tmp_path: Path) -> Path:
    """Create a tiny fake image file for upload tests."""
    img = tmp_path / "test_photo.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 16)  # minimal JPEG header
    return img


@pytest.fixture
def sample_text(tmp_path: Path) -> Path:
    """Create a plain text file for upload tests."""
    doc = tmp_path / "report.txt"
    doc.write_text("This is a sample document for testing.")
    return doc


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@mock_s3
def test_ensure_bucket_creates_bucket(aws_config):
    """ensure_bucket_exists() should create the bucket if it doesn't exist."""
    uploader = S3Uploader(aws_config)
    uploader.ensure_bucket_exists()

    # Verify directly via a raw boto3 client
    s3 = boto3.client("s3", region_name="us-east-1")
    buckets = [b["Name"] for b in s3.list_buckets()["Buckets"]]
    assert aws_config.bucket_name in buckets


@mock_s3
def test_ensure_bucket_idempotent(aws_config):
    """Calling ensure_bucket_exists() twice should not raise an error."""
    uploader = S3Uploader(aws_config)
    uploader.ensure_bucket_exists()
    uploader.ensure_bucket_exists()  # second call — should be silent


@mock_s3
def test_upload_returns_correct_key(aws_config, sample_image):
    """upload() should return the expected S3 key."""
    uploader = S3Uploader(aws_config)
    uploader.ensure_bucket_exists()

    key = uploader.upload(sample_image, prefix="raw")

    assert key == "raw/test_photo.jpg"


@mock_s3
def test_upload_file_exists_in_s3(aws_config, sample_text):
    """After upload(), the object should be retrievable from S3."""
    uploader = S3Uploader(aws_config)
    uploader.ensure_bucket_exists()
    key = uploader.upload(sample_text, prefix="raw")

    # Verify the object is actually there
    s3 = boto3.client("s3", region_name="us-east-1")
    response = s3.get_object(Bucket=aws_config.bucket_name, Key=key)
    content = response["Body"].read().decode()
    assert "sample document" in content


@mock_s3
def test_upload_sets_content_type(aws_config, sample_image):
    """upload() should set the ContentType metadata correctly."""
    uploader = S3Uploader(aws_config)
    uploader.ensure_bucket_exists()
    key = uploader.upload(sample_image, prefix="raw")

    s3 = boto3.client("s3", region_name="us-east-1")
    head = s3.head_object(Bucket=aws_config.bucket_name, Key=key)
    assert head["ContentType"] == "image/jpeg"


@mock_s3
def test_upload_stores_original_filename_in_metadata(aws_config, sample_image):
    """upload() should store the original filename in S3 object metadata."""
    uploader = S3Uploader(aws_config)
    uploader.ensure_bucket_exists()
    key = uploader.upload(sample_image, prefix="raw")

    s3 = boto3.client("s3", region_name="us-east-1")
    head = s3.head_object(Bucket=aws_config.bucket_name, Key=key)
    assert head["Metadata"]["original-filename"] == "test_photo.jpg"


@mock_s3
def test_upload_missing_file_raises(aws_config):
    """upload() should raise FileNotFoundError for non-existent files."""
    uploader = S3Uploader(aws_config)
    uploader.ensure_bucket_exists()

    with pytest.raises(FileNotFoundError, match="does_not_exist.jpg"):
        uploader.upload("/tmp/does_not_exist.jpg", prefix="raw")


@mock_s3
def test_presigned_url_is_string(aws_config, sample_text):
    """generate_presigned_url() should return a non-empty URL string."""
    uploader = S3Uploader(aws_config)
    uploader.ensure_bucket_exists()
    key = uploader.upload(sample_text, prefix="raw")

    url = uploader.generate_presigned_url(key, expires_in=600)

    assert isinstance(url, str)
    assert url.startswith("https://")
