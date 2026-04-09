"""
audio_analyzer.py
-----------------
Audio transcription using AWS Transcribe.

Key concepts demonstrated here:
  - Async job pattern: Transcribe doesn't return results immediately.
    You start a job, then poll until it completes — a very common pattern
    in cloud APIs for long-running operations.
  - Polling with exponential back-off: wait between polls so you don't
    hammer the API unnecessarily.
  - Fetching results from S3: Transcribe writes its output JSON to an S3
    bucket, which you then download and parse.
  - Unique job names: Transcribe requires every job to have a unique name,
    so we use a timestamp + UUID to guarantee this.
"""

import json
import time
import uuid
import logging
from datetime import datetime
from typing import Any

import boto3
from botocore.exceptions import ClientError

from data_curator.config import AWSConfig
from data_curator.analyzers import Analyzer

logger = logging.getLogger(__name__)


class AudioAnalyzer(Analyzer):
    """
    Transcribes audio files using AWS Transcribe.

    Transcribe is an async service — unlike Rekognition which responds
    immediately, Transcribe starts a background job and you have to wait
    for it to finish. This is common for services that process large files.

    The workflow is:
      1. Start a transcription job (point it at your S3 audio file)
      2. Poll every few seconds until the job status is COMPLETED or FAILED
      3. Fetch the output JSON from S3 (Transcribe writes results there)
      4. Parse the transcript and confidence scores

    Supported audio formats: MP3, MP4, WAV, FLAC, OGG, AMR, WebM
    """

    # How long to wait between status polls (seconds)
    POLL_INTERVAL = 5

    # Maximum time to wait for a job before giving up (seconds)
    MAX_WAIT = 300  # 5 minutes

    def __init__(self, config: AWSConfig):
        super().__init__(config)

        session = boto3.Session(
            aws_access_key_id=config.access_key_id,
            aws_secret_access_key=config.secret_access_key,
            region_name=config.region,
        )

        self._transcribe = session.client("transcribe")
        self._s3 = session.client("s3")
        logger.info("AudioAnalyzer initialised (Transcribe)")

    def analyze(self, key: str):
        """
        Transcribe an audio file stored in S3.

        Args:
            key: S3 object key for the audio file (e.g. "raw/interview.mp3")

        Returns:
            {
                "transcript":        "The full transcribed text...",
                "word_count":        142,
                "confidence":        0.97,   # average word-level confidence
                "job_name":          "datacurator-1712345678-abc123",
                "duration_polled":   15,     # seconds spent waiting
                "language_code":     "en-US",
                "items":             [{"word": "hello", "confidence": 0.99}, ...]
            }
        """
        # Each Transcribe job needs a globally unique name.
        # We combine a prefix, Unix timestamp, and a short UUID fragment.
        job_name = f"datacurator-{int(datetime.now().timestamp())}-{uuid.uuid4().hex[:8]}"
        s3_uri = f"s3://{self.bucket}/{key}"

        # Transcribe infers the media format from the file extension.
        media_format = self._infer_media_format(key)

        logger.info("Starting Transcribe job '%s' for: %s", job_name, key)

        # --- Step 1: Start the job ---
        self._transcribe.start_transcription_job(
            TranscriptionJobName=job_name,
            Media={"MediaFileUri": s3_uri},
            MediaFormat=media_format,
            LanguageCode="en-US",
            # Tell Transcribe to write output back to our own S3 bucket
            # so we control where the results go.
            OutputBucketName=self.bucket,
            OutputKey=f"transcripts/{job_name}.json",
        )

        # --- Step 2: Poll until complete ---
        transcript_data = self._wait_for_job(job_name)

        # --- Step 3: Parse the results ---
        result = self._parse_transcript(transcript_data, job_name, key)

        logger.info(
            "Transcribe complete: %d words, avg confidence=%.2f",
            result["word_count"],
            result["confidence"],
        )

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _wait_for_job(self, job_name: str):
        """
        Poll Transcribe until the job is COMPLETED or FAILED.

        This is the async polling pattern — a fundamental cloud pattern
        you'll see with many AWS services (Textract async, Batch, Glue, etc.)

        Returns:
            The raw Transcribe job response dict.

        Raises:
            RuntimeError: If the job fails or times out.
        """
        start = time.time()
        poll_count = 0

        while True:
            elapsed = time.time() - start

            if elapsed > self.MAX_WAIT:
                raise RuntimeError(
                    f"Transcribe job '{job_name}' timed out after {self.MAX_WAIT}s"
                )

            response = self._transcribe.get_transcription_job(
                TranscriptionJobName=job_name
            )
            job = response["TranscriptionJob"]
            status = job["TranscriptionJobStatus"]
            poll_count += 1

            logger.info(
                "Job '%s' status: %s (elapsed: %.0fs, poll #%d)",
                job_name, status, elapsed, poll_count,
            )

            if status == "COMPLETED":
                logger.info("Transcribe job completed in %.0fs", elapsed)
                return job

            if status == "FAILED":
                reason = job.get("FailureReason", "Unknown reason")
                raise RuntimeError(
                    f"Transcribe job failed: {reason}"
                )

            # Job is still IN_PROGRESS — wait before polling again.
            # We use a fixed interval here. In production you might use
            # exponential back-off to reduce API calls for long jobs.
            time.sleep(self.POLL_INTERVAL)

    def _parse_transcript(self, job: dict, job_name: str, original_key: str):
        """
        Download the Transcribe output JSON from S3 and extract the transcript.

        Transcribe writes a JSON file with this structure:
        {
            "results": {
                "transcripts": [{"transcript": "full text here"}],
                "items": [
                    {
                        "type": "pronunciation",
                        "alternatives": [{"confidence": "0.99", "content": "hello"}],
                        "start_time": "0.0",
                        "end_time": "0.5"
                    },
                    {
                        "type": "punctuation",
                        "alternatives": [{"content": "."}]
                    }
                ]
            }
        }
        """
        output_key = f"transcripts/{job_name}.json"
        logger.info("Fetching transcript from S3: %s", output_key)

        response = self._s3.get_object(Bucket=self.bucket, Key=output_key)
        transcript_json = json.loads(response["Body"].read().decode("utf-8"))

        results = transcript_json.get("results", {})

        # Full transcript text
        transcripts = results.get("transcripts", [])
        full_text = transcripts[0]["transcript"] if transcripts else ""

        # Word-level items — filter out punctuation items which have no confidence
        raw_items = results.get("items", [])
        word_items = [
            item for item in raw_items
            if item.get("type") == "pronunciation"
        ]

        # Parse word-level confidence scores
        # Transcribe returns confidence as a string ("0.9873"), so we convert to float
        parsed_items = []
        confidences = []
        for item in word_items:
            alternatives = item.get("alternatives", [])
            if alternatives:
                word = alternatives[0].get("content", "")
                conf = float(alternatives[0].get("confidence", 0))
                parsed_items.append({"word": word, "confidence": round(conf, 3)})
                confidences.append(conf)

        avg_confidence = round(sum(confidences) / len(confidences), 3) if confidences else 0.0

        return {
            "analyzer": "transcribe",
            "s3_key": original_key,
            "job_name": job_name,
            "transcript": full_text,
            "word_count": len(full_text.split()) if full_text else 0,
            "confidence": avg_confidence,
            "language_code": "en-US",
            "items": parsed_items[:20],  # include first 20 words for inspection
        }

    @staticmethod
    def _infer_media_format(key: str):
        """
        Infer the Transcribe media format string from the S3 key extension.
        Transcribe requires an explicit format — it doesn't auto-detect.
        """
        ext = key.rsplit(".", 1)[-1].lower()
        
        # format_map = {
        #     "mp3": "mp3",
        #     "mp4": "mp4",
        #     "wav": "wav",
        #     "flac": "flac",
        #     "ogg": "ogg",
        #     "amr": "amr",
        #     "webm": "webm",
        # }
        
        # fmt = format_map.get(ext)
        
        supported = ["mp3", "mp4", "wav", "flac", "ogg", "amr", "webm"]

        # if not fmt:
        if ext not in supported:
            raise ValueError(
                f"Unsupported audio format: .{ext}\n"
                "Supported formats: mp3, mp4, wav, flac, ogg, amr, webm"
            )
            
        # return fmt
        return ext