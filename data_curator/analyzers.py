"""
analyzers.py
------------
Image and document analysis using AWS Rekognition and Textract.

Key concepts demonstrated here:
  - Abstract Base Classes (ABC): enforcing a common interface across analyzers
  - @abstractmethod: any subclass MUST implement this method or Python raises an error
  - Polymorphism: ImageAnalyzer and DocumentAnalyzer share the same interface
    so the rest of the pipeline can call .analyze(key) without caring which one it is
  - boto3 client for Rekognition and Textract
  - ClientError handling with exponential back-off
"""

import time
import logging
from abc import ABC, abstractmethod
from typing import Any

import boto3
from botocore.exceptions import ClientError

from data_curator.config import AWSConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class Analyzer(ABC):
    """
    Abstract base class for all DataCurator analyzers.

    Why use an ABC?
    By defining analyze() as @abstractmethod, Python guarantees that every
    subclass implements it. If you forget, Python raises a TypeError the
    moment you try to instantiate the class — catching the mistake early
    rather than at runtime deep inside the pipeline.

    All analyzers share the same constructor pattern: they take an AWSConfig
    and a bucket name, create their own boto3 client, and expose .analyze(key).
    """

    def __init__(self, config: AWSConfig):
        self.bucket = config.bucket_name
        self._config = config

    @abstractmethod
    def analyze(self, key: str):
        """
        Analyze an S3 object and return structured results.

        Args:
            key: The S3 object key (e.g. "raw/photo.jpg")

        Returns:
            A dictionary of analysis results. Structure varies by subclass.
        """
        ...

    # ------------------------------------------------------------------
    # Shared helper — exponential back-off retry
    # ------------------------------------------------------------------

    def _call_with_retry(self, fn, **kwargs):
        
        max_attempts = 3
        
        """
        Call a boto3 API function with exponential back-off on throttling.

        AWS free-tier accounts have rate limits. If you send too many requests
        too quickly, AWS returns a ThrottlingException. This helper retries
        automatically with increasing delays: 1s, 2s, 4s…

        Args:
            fn:           The boto3 client method to call (e.g. client.detect_labels)
            max_attempts: How many times to try before giving up
            **kwargs:     Arguments to pass to fn

        Returns:
            The API response dictionary.
        """
        for attempt in range(1, max_attempts + 1):
            try:
                return fn(**kwargs)
            except ClientError as exc:
                error_code = exc.response["Error"]["Code"]
                if error_code in ("ThrottlingException", "ProvisionedThroughputExceededException"):
                    if attempt == max_attempts:
                        logger.error("Max retries reached. Giving up.")
                        raise
                    wait = 2 ** (attempt - 1)  # 1s, 2s, 4s
                    logger.warning(
                        "Throttled by AWS (attempt %d/%d). Retrying in %ds…",
                        attempt, max_attempts, wait,
                    )
                    time.sleep(wait)
                else:
                    # Not a throttling error — don't retry, just raise
                    logger.error("AWS API error: %s", exc)
                    raise


# ---------------------------------------------------------------------------
# Image analyzer — AWS Rekognition
# ---------------------------------------------------------------------------

class ImageAnalyzer(Analyzer):
    """
    Analyzes images using AWS Rekognition.
    AWS Rekognition is a cloud-based computer vision service — you send it an image or video and it tells you what's in it.

    Makes two API calls:
      1. detect_labels         — what objects/scenes are in the image
      2. detect_moderation_labels — whether the image contains inappropriate content

    KEY: Rekognition works directly on S3 objects — you pass it the bucket + key
    rather than uploading the raw bytes. This is more efficient and avoids
    the 5MB inline image limit.
    """

    def __init__(self, config: AWSConfig):
        super().__init__(config)

        session = boto3.Session(
            aws_access_key_id=config.access_key_id,
            aws_secret_access_key=config.secret_access_key,
            region_name=config.region,
        )
        self._client = session.client("rekognition")
        logger.info("ImageAnalyzer initialised (Rekognition)")

    def analyze(self, key: str):
        """
        Run label detection and moderation checks on an S3 image.

        Args:
            key: S3 object key for the image (e.g. "raw/photo.jpg")

        Returns:
            {
                "labels": [{"name": "Cat", "confidence": 98.5}, ...],
                "moderation_labels": [{"name": "Explicit", "confidence": 90.1}, ...],
                "label_count": 12,
                "is_safe": True,
                "top_labels": ["Cat", "Animal", "Pet"]
            }
        """
        s3_ref = {"S3Object": {"Bucket": self.bucket, "Name": key}}

        logger.info("Running Rekognition label detection on: %s", key)

        # --- Call 1: detect what's in the image ---
        labels_response = self._call_with_retry(
            self._client.detect_labels,
            Image=s3_ref,
            MaxLabels=20,        # cap at 20 labels
            MinConfidence=70.0,  # only include labels Rekognition is >70% confident about
        )

        labels = [
            {
                "name": label["Name"],
                "confidence": round(label["Confidence"], 2),
            }
            for label in labels_response.get("Labels", [])
        ]

        # --- Call 2: check for inappropriate content ---
        logger.info("Running Rekognition moderation check on: %s", key)

        moderation_response = self._call_with_retry(
            self._client.detect_moderation_labels,
            Image=s3_ref,
            MinConfidence=70.0,
        )

        moderation_labels = [
            {
                "name": label["Name"],
                "confidence": round(label["Confidence"], 2),
            }
            for label in moderation_response.get("ModerationLabels", [])
        ]

        result = {
            "analyzer": "rekognition",
            "s3_key": key,
            "labels": labels,
            "moderation_labels": moderation_labels,
            "label_count": len(labels),
            "is_safe": len(moderation_labels) == 0,
            "top_labels": [l["name"] for l in labels[:3]],
        }

        logger.info(
            "Rekognition complete: %d labels detected, safe=%s",
            result["label_count"],
            result["is_safe"],
        )

        return result


# ---------------------------------------------------------------------------
# Document analyzer — AWS Textract
# ---------------------------------------------------------------------------

class DocumentAnalyzer(Analyzer):
    """
    Extracts text from documents using AWS Textract.

    Uses detect_document_text — the synchronous (non-async) Textract API.
    This works on:
      - Images containing text (JPG, PNG)
      - Single-page PDFs

    For multi-page PDFs you'd need start_document_text_detection (async)

    Textract returns a list of "Blocks" — each Block is a unit of detected
    content (page, line, or word). We filter for LINE blocks to reconstruct
    readable text.
    """

    def __init__(self, config: AWSConfig):
        super().__init__(config)

        session = boto3.Session(
            aws_access_key_id=config.access_key_id,
            aws_secret_access_key=config.secret_access_key,
            region_name=config.region,
        )
        self._client = session.client("textract")
        logger.info("DocumentAnalyzer initialised (Textract)")

    def analyze(self, key: str):
        """
        Extract text from an S3 document.

        Args:
            key: S3 object key for the document (e.g. "raw/report.pdf")

        Returns:
            {
                "text": "Full extracted text as a single string...",
                "line_count": 42,
                "word_count": 310,
                "char_count": 1820,
                "confidence": 98.3,   # average Textract confidence across all lines
                "blocks_detected": 150
            }
        """
        logger.info("Running Textract text detection on: %s", key)

        response = self._call_with_retry(
            self._client.detect_document_text,
            Document={"S3Object": {"Bucket": self.bucket, "Name": key}},
        )

        blocks = response.get("Blocks", [])

        # Textract returns three block types: PAGE, LINE, WORD
        # We join LINE blocks to reconstruct readable paragraphs.
        # Using WORD blocks would give us more granular data but messier text.
        line_blocks = [b for b in blocks if b["BlockType"] == "LINE"]

        lines = [block["Text"] for block in line_blocks]
        full_text = "\n".join(lines)

        # Average confidence score across all detected lines
        confidences = [b["Confidence"] for b in line_blocks if "Confidence" in b]
        avg_confidence = round(sum(confidences) / len(confidences), 2) if confidences else 0.0

        word_count = len(full_text.split())

        result = {
            "analyzer": "textract",
            "s3_key": key,
            "text": full_text,
            "line_count": len(lines),
            "word_count": word_count,
            "char_count": len(full_text),
            "confidence": avg_confidence,
            "blocks_detected": len(blocks),
        }

        logger.info(
            "Textract complete: %d lines, %d words, avg confidence=%.1f%%",
            result["line_count"],
            result["word_count"],
            result["confidence"],
        )

        return result
