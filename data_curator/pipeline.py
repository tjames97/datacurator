"""
pipeline.py
-----------
End-to-end pipeline orchestration.

S3Uploader → get_analyzer → Analyzer.analyze() → QualityScorer → MetadataStore

Key concepts demonstrated here:
  - Pipeline / orchestration pattern: one class coordinates many smaller classes
  - Dry run mode: run the full pipeline without writing to DynamoDB
  - Batch processing: handle multiple files in one call
  - Result aggregation: collect and summarise results across all files
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from data_curator.config import AWSConfig, load_config
from data_curator.s3_uploader import S3Uploader
from data_curator.quality_scorer import QualityScorer, get_analyzer
from data_curator.metadata_store import MetadataStore

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """
    Holds the outcome of processing a single file through the pipeline.

    Using a dataclass here instead of a plain dict gives us:
      - Type hints on every field
      - A clean __repr__ for printing
      - Default values without boilerplate
    """
    file_path: str
    s3_key: str = ""
    quality_score: float = 0.0
    quality_label: str = "unknown"
    analyzer: str = "unknown"
    success: bool = True
    error: str = ""
    stored: bool = False


@dataclass
class PipelineSummary:
    """Aggregated stats across all files processed in a batch run."""
    total: int = 0
    succeeded: int = 0
    failed: int = 0
    stored: int = 0
    high_quality: int = 0
    medium_quality: int = 0
    low_quality: int = 0
    results: list[PipelineResult] = field(default_factory=list)

    def add(self, result: PipelineResult):
        self.total += 1
        if result.success:
            self.succeeded += 1
            label_counts = {
                "high":   "high_quality",
                "medium": "medium_quality",
                "low":    "low_quality",
            }
            attr = label_counts.get(result.quality_label)
            if attr:
                setattr(self, attr, getattr(self, attr) + 1)
        else:
            self.failed += 1
        if result.stored:
            self.stored += 1
        self.results.append(result)


class Pipeline:
    """
    Orchestrates the full DataCurator pipeline for one or more files.

    For each file:
      1. Upload to S3
      2. Auto-detect file type and get the right Analyzer
      3. Run the analysis (Rekognition / Comprehend / Transcribe)
      4. Score the result with QualityScorer
      5. Store the scored metadata in DynamoDB (unless dry_run=True)

    This is the class you'd expose as a library or CLI entry point in
    a real production system. The calling code doesn't need to know
    anything about S3, DynamoDB, or which AWS services are used internally.
    """

    def __init__(self, config: AWSConfig, dry_run: bool = False):
        """
        Args:
            config:  AWS configuration loaded from .env
            dry_run: If True, skip writing to DynamoDB — useful for testing
                     the pipeline without persisting any data.
        """
        self.config = config
        self.dry_run = dry_run

        self._uploader = S3Uploader(config)
        self._scorer = QualityScorer()
        self._store = MetadataStore(config)

        logger.info(
            "Pipeline initialised (dry_run=%s)",
            dry_run,
        )

    def setup(self):
        """
        Ensure all AWS resources exist before processing.
        Call this once before running process_file() or process_batch().
        """
        self._uploader.ensure_bucket_exists()
        if not self.dry_run:
            self._store.ensure_table_exists()
        logger.info("Pipeline setup complete")

    def process_file(self, local_path: str | Path):
        """
        Run the full pipeline for a single local file.

        Args:
            local_path: Path to a local file (image, text, video, or audio)

        Returns:
            A PipelineResult describing what happened.
        """
        path = Path(local_path)
        result = PipelineResult(file_path=str(path))

        try:
            # Step 1 — upload to S3
            logger.info("Processing: %s", path.name)
            s3_key = self._uploader.upload(path, prefix="raw")
            result.s3_key = s3_key

            # Step 2 — get the right analyzer for this file type
            analyzer, _ = get_analyzer(str(path), self.config)
            logger.info("Using %s for %s", type(analyzer).__name__, path.name)

            # Step 3 — analyze
            analyzed = analyzer.analyze(s3_key)
            result.analyzer = analyzed.get("analyzer", "unknown")

            # Step 4 — score
            scored = self._scorer.score(analyzed)
            result.quality_score = scored["quality_score"]
            result.quality_label = scored["quality_label"]

            # Step 5 — store (unless dry run)
            if self.dry_run:
                logger.info(
                    "Dry run — skipping DynamoDB write for %s (score=%.2f)",
                    path.name, result.quality_score,
                )
            else:
                self._store.put_item(scored)
                result.stored = True
                logger.info("Stored metadata for %s", path.name)

        except FileNotFoundError as exc:
            result.success = False
            result.error = str(exc)
            logger.error("File not found: %s", exc)

        except Exception as exc:
            result.success = False
            result.error = str(exc)
            logger.error("Pipeline failed for %s: %s", path.name, exc)

        return result

    def process_batch(self, file_paths: list[str | Path]):
        """
        Run the pipeline for a list of files and return aggregated stats.

        Args:
            file_paths: List of local file paths to process.

        Returns:
            A PipelineSummary with counts and individual results.
        """
        summary = PipelineSummary()

        for path in file_paths:
            result = self.process_file(path)
            summary.add(result)
            status = "OK" if result.success else f"FAILED: {result.error}"
            logger.info(
                "%s → %s | quality=%s (%.2f) | %s",
                Path(path).name,
                result.analyzer,
                result.quality_label,
                result.quality_score,
                status,
            )

        logger.info(
            "Batch complete: %d/%d succeeded, %d stored",
            summary.succeeded, summary.total, summary.stored,
        )
        return summary

    def query_high_quality(self, min_score: float = 0.75):
        """
        Retrieve all high-quality items from DynamoDB above a minimum score.

        Args:
            min_score: Minimum quality score threshold (default 0.75)

        Returns:
            List of metadata dicts from DynamoDB.
        """
        if self.dry_run:
            logger.warning("query_high_quality() called in dry_run mode — no data stored")
            return []
        return self._store.query_by_quality("high", min_score=min_score)
