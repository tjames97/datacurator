"""
s3_uploader.py
--------------
S3Uploader wraps boto3's S3 client with two jobs:
  1. Upload a local file to S3 and return its object key.
  2. Generate a pre-signed URL so the file can be shared without making it public.

Key boto3 concepts demonstrated here:
  - boto3.client vs boto3.resource (we use client — lower level, more control)
  - boto3.Session — the recommended way to pass credentials explicitly
  - ExtraArgs for metadata and ContentType
  - Pre-signed URLs (time-limited access without changing bucket policy)
"""

import os
import mimetypes
import logging
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

from data_curator.config import AWSConfig

logger = logging.getLogger(__name__)


class S3Uploader:
    """
    Handles all S3 interactions for DataCurator.

    Why a class instead of bare functions?
    The boto3 client is expensive to create (it resolves endpoints, loads
    credentials, etc.).  By storing it on self we create it once and reuse
    it across many uploads — important when processing large batches.
    """

    def __init__(self, config: AWSConfig):
        self.bucket = config.bucket_name

        # boto3.Session lets us pass credentials explicitly.
        # In production on AWS you'd omit the keys and rely on the instance
        # role instead — boto3 checks env vars → ~/.aws → instance metadata.
        session = boto3.Session(
            aws_access_key_id=config.access_key_id,
            aws_secret_access_key=config.secret_access_key,
            region_name=config.region,
        )

        # client gives us fine-grained API access.
        # resource (e.g. session.resource("s3")) is a higher-level OOP wrapper —
        # useful for simple bucket/object operations but less flexible.
        self._client = session.client("s3")

        logger.info("S3Uploader initialised for bucket: %s", self.bucket)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def upload(self, local_path: str | Path, prefix: str):
        """
        Upload a file to S3 and return the object key.

        Args:
            local_path: Path to the file on disk.
            prefix:     S3 "folder" prefix (no leading slash).

        Returns:
            The S3 object key, e.g. "raw/photo.jpg".

        Raises:
            FileNotFoundError: If local_path doesn't exist.
            ClientError:       If the upload fails (permissions, bucket missing…).
        """
        path = Path(local_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {local_path}")

        key = f"{prefix}/{path.name}"
        content_type = self._guess_content_type(path)

        logger.info("Uploading %s → s3://%s/%s", path.name, self.bucket, key)

        self._client.upload_file(
            Filename=str(path),
            Bucket=self.bucket,
            Key=key,
            ExtraArgs={
                "ContentType": content_type,
                # Store the original filename as metadata — useful later
                "Metadata": {"original-filename": path.name},
            },
        )

        logger.info("Upload complete: %s", key)
        return key

    def generate_presigned_url(self, key: str, expires_in: int):
        """
        Create a time-limited URL for an S3 object.

        Pre-signed URLs are perfect for sharing files temporarily without
        making them public.  They expire after `expires_in` seconds.

        Args:
            key:        The S3 object key returned by upload().
            expires_in: How long the URL is valid (default 1 hour).

        Returns:
            A https:// URL string.
        """
        try:
            url = self._client.generate_presigned_url(
                ClientMethod="get_object",
                Params={"Bucket": self.bucket, "Key": key},
                ExpiresIn=expires_in,
            )
            logger.info("Pre-signed URL generated for %s (expires in %ds)", key, expires_in)
            return url
        except ClientError as exc:
            logger.error("Failed to generate pre-signed URL: %s", exc)
            raise

    def ensure_bucket_exists(self):
        """
        Create the S3 bucket if it doesn't already exist.
        Safe to call every run — it's idempotent.
        """
        try:
            self._client.head_bucket(Bucket=self.bucket)
            logger.info("Bucket already exists: %s", self.bucket)
        except ClientError as exc:
            error_code = exc.response["Error"]["Code"]
            if error_code == "404":
                self._create_bucket()
            else:
                raise

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _create_bucket(self):
        region = self._client.meta.region_name
        logger.info("Creating bucket %s in %s", self.bucket, region)

        # us-east-1 is special — it doesn't accept a LocationConstraint.
        if region == "us-east-1":
            self._client.create_bucket(Bucket=self.bucket)
        else:
            self._client.create_bucket(
                Bucket=self.bucket,
                CreateBucketConfiguration={"LocationConstraint": region},
            )
        logger.info("Bucket created: %s", self.bucket)

    @staticmethod
    def _guess_content_type(path: Path):
        """Return a MIME type for the file, defaulting to octet-stream."""
        mime, _ = mimetypes.guess_type(str(path))
        return mime or "application/octet-stream"
