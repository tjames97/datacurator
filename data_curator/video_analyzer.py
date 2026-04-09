"""
video_analyzer.py
-----------------
Day 5 extension: Video analysis using AWS Rekognition Video.

Key concepts demonstrated here:
  - Async polling pattern (same as AudioAnalyzer but with Rekognition Video)
  - JobId vs JobName: Rekognition Video returns a JobId (auto-generated UUID),
    unlike Transcribe which uses a JobName you provide yourself
  - Timestamp-based results: video labels include millisecond timestamps
    showing exactly when each object appears in the video
  - Supported formats: .mp4, .mov, .avi
"""

import time
import uuid
import logging
from typing import Any

import boto3
from botocore.exceptions import ClientError

from data_curator.config import AWSConfig
from data_curator.analyzers import Analyzer

logger = logging.getLogger(__name__)


class VideoAnalyzer(Analyzer):
    """
    Analyzes video files using AWS Rekognition Video.

    Rekognition Video is async — like Transcribe, you start a job and
    poll until complete. The key difference from ImageAnalyzer is that
    results include timestamps showing when each label appears in the video.

    For example, analyzing a cooking video might return:
      - {"label": "Knife",  "timestamp_ms": 4200,  "confidence": 94.2}
      - {"label": "Food",   "timestamp_ms": 1500,  "confidence": 98.1}
      - {"label": "Person", "timestamp_ms": 0,     "confidence": 99.5}

    Supported video formats: .mp4, .mov, .avi
    Free tier: 60 minutes of video analysis per month for 12 months.

    Workflow:
      1. start_label_detection()  — submits the job, returns a JobId
      2. get_label_detection()    — poll until JobStatus == SUCCEEDED
      3. Parse labels + timestamps from the response
    """

    POLL_INTERVAL = 5   # seconds between status checks
    MAX_WAIT = 300       # give up after 5 minutes

    def __init__(self, config: AWSConfig):
        super().__init__(config)

        session = boto3.Session(
            aws_access_key_id=config.access_key_id,
            aws_secret_access_key=config.secret_access_key,
            region_name=config.region,
        )
        self._client = session.client("rekognition")
        logger.info("VideoAnalyzer initialised (Rekognition Video)")

    def analyze(self, key: str):
        """
        Detect labels in a video stored in S3.

        Args:
            key: S3 object key for the video (e.g. "raw/clip.mp4")

        Returns:
            {
                "analyser":        "rekognition-video",
                "s3_key":          "raw/clip.mp4",
                "job_id":          "abc123...",
                "labels":          [{"name": "Car", "confidence": 97.2,
                                     "timestamp_ms": 1500}, ...],
                "unique_labels":   ["Car", "Person", "Road"],
                "label_count":     42,
                "unique_count":    12,
                "top_labels":      ["Person", "Car", "Road"],
                "is_safe":         True,
                "duration_polled": 20,
            }
        """
        # Use a UUID as the ClientRequestToken — prevents duplicate jobs
        # if the same call is made twice accidentally
        client_token = f"datacurator-{uuid.uuid4().hex[:16]}"

        logger.info("Starting Rekognition Video label detection for: %s", key)

        # --- Step 1: Start the job ---
        # Unlike Transcribe where YOU provide the job name,
        # Rekognition Video auto-generates a JobId and returns it.
        response = self._client.start_label_detection(
            Video={
                "S3Object": {
                    "Bucket": self.bucket,
                    "Name":   key,
                }
            },
            ClientRequestToken=client_token,
            MinConfidence=70.0,
            Features=["GENERAL_LABELS"],
        )

        job_id = response["JobId"]
        logger.info("Rekognition Video job started: %s", job_id)

        # --- Step 2: Poll until complete ---
        start = time.time()
        labels_data = self._wait_for_job(job_id, start)
        duration_polled = int(time.time() - start)

        # --- Step 3: Parse results ---
        result = self._parse_labels(labels_data, job_id, key, duration_polled)

        logger.info(
            "Rekognition Video complete: %d detections, %d unique labels, safe=%s",
            result["label_count"],
            result["unique_count"],
            result["is_safe"],
        )

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _wait_for_job(self, job_id: str, start: float):
        """
        Poll get_label_detection until the job succeeds or fails.

        Note: Rekognition Video uses JobStatus (not TranscriptionJobStatus),
        and the success value is "SUCCEEDED" (not "COMPLETED" like Transcribe).
        These subtle API differences are common across AWS services.

        Returns:
            The full list of label detection result dicts.

        Raises:
            RuntimeError: If the job fails or times out.
        """
        poll_count = 0
        all_labels = []
        next_token = None

        while True:
            elapsed = time.time() - start

            if elapsed > self.MAX_WAIT:
                raise RuntimeError(
                    f"Rekognition Video job '{job_id}' timed out after {self.MAX_WAIT}s"
                )

            # Build the poll request — include NextToken for pagination
            # if there are more results than fit in one response
            kwargs = {
                "JobId":      job_id,
                "MaxResults": 100,
                "SortBy":     "TIMESTAMP",
            }
            if next_token:
                kwargs["NextToken"] = next_token

            response = self._client.get_label_detection(**kwargs)
            status = response["JobStatus"]
            poll_count += 1

            logger.info(
                "Job '%s' status: %s (elapsed: %.0fs, poll #%d)",
                job_id, status, elapsed, poll_count,
            )

            if status == "SUCCEEDED":
                all_labels.extend(response.get("Labels", []))

                # Handle pagination — if there are more results fetch them
                next_token = response.get("NextToken")
                if next_token:
                    logger.info("Fetching next page of results…")
                    continue  # loop again with next_token set

                logger.info("Job complete. Total label detections: %d", len(all_labels))
                return all_labels

            if status == "FAILED":
                raise RuntimeError(
                    f"Rekognition Video job failed: {response.get('StatusMessage', 'Unknown reason')}"
                )

            # Still IN_PROGRESS — wait before polling again
            time.sleep(self.POLL_INTERVAL)

    def _parse_labels(
        self,
        labels_data: list[dict],
        job_id: str,
        original_key: str,
        duration_polled: int,
    ):
        """
        Parse the raw Rekognition Video response into a clean structured dict.

        Each item in labels_data looks like:
        {
            "Timestamp": 1500,       # milliseconds from start of video
            "Label": {
                "Name":       "Car",
                "Confidence": 97.2,
                "Parents":    [{"Name": "Vehicle"}],
                "Instances":  [{"BoundingBox": {...}, "Confidence": 97.2}]
            }
        }
        """
        parsed_labels = []
        seen_names = set()

        for item in labels_data:
            label = item.get("Label", {})
            name = label.get("Name", "")
            confidence = round(label.get("Confidence", 0), 2)
            timestamp_ms = item.get("Timestamp", 0)

            parsed_labels.append({
                "name":         name,
                "confidence":   confidence,
                "timestamp_ms": timestamp_ms,
            })
            seen_names.add(name)

        # Sort by confidence descending for top_labels
        sorted_by_confidence = sorted(
            parsed_labels, key=lambda x: x["confidence"], reverse=True
        )

        # Deduplicate for top_labels — take highest confidence occurrence per label
        seen = set()
        unique_top = []
        for item in sorted_by_confidence:
            if item["name"] not in seen:
                unique_top.append(item["name"])
                seen.add(item["name"])

        return {
            "analyzer":        "rekognition-video",
            "s3_key":          original_key,
            "job_id":          job_id,
            "labels":          parsed_labels,
            "unique_labels":   list(seen_names),
            "label_count":     len(parsed_labels),
            "unique_count":    len(seen_names),
            "top_labels":      unique_top[:5],
            "is_safe":         True,  # extend with start_content_moderation if needed
            "duration_polled": duration_polled,
        }
