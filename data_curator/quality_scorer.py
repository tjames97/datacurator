"""
quality_scorer.py
-----------------
Quality scoring — combines signals from all analyzers into a
normalised 0.0–1.0 quality score for each piece of data.

Key concepts demonstrated here:
  - Single responsibility: QualityScorer does one thing only — scoring
  - DataType enum: a clean way to represent a fixed set of categories
  - Factory pattern: get_analyzer() picks the right class automatically
  - Pure functions: scoring logic has no side effects, easy to test
"""

import logging
import mimetypes
from enum import Enum
from typing import Any

from data_curator.config import AWSConfig
from data_curator.analyzers import Analyzer, ImageAnalyzer, DocumentAnalyzer
from data_curator.audio_analyzer import AudioAnalyzer
from data_curator.video_analyzer import VideoAnalyzer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DataType enum
# ---------------------------------------------------------------------------

class DataType(Enum):
    """
    Represents the supported data types in DataCurator.

    Why use an Enum instead of plain strings?
    Enums prevent typos ("imge" vs "image"), make valid values
    discoverable via autocomplete, and let you use them in match/if
    statements without worrying about case sensitivity.
    """
    IMAGE = "image"
    DOCUMENT = "document"
    AUDIO = "audio"
    VIDEO = "video"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------


# Video MIME types and extensions that Rekognition Video supports
VIDEO_MIME_TYPES = {"video/mp4", "video/quicktime", "video/x-msvideo"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi"}

def get_analyzer(file_path: str, config: AWSConfig):
    """
    Factory function: inspect a file's extension and return the right
    Analyzer subclass along with its DataType.

    This is the Factory Pattern — instead of the calling code deciding
    which analyzer to instantiate, it delegates that decision here.
    The pipeline can then just call analyzer.analyze(key) without caring
    what type of file it's dealing with.

    Args:
        file_path: Local path or S3 key with a file extension.
        config:    AWS config passed to the chosen analyzer.

    Returns:
        A tuple of (analyzer_instance, DataType)
        
    
    Routing logic:
        .mp4 / .mov / .avi  → VideoAnalyzer  (Rekognition Video)
        .jpg / .png         → ImageAnalyzer  (Rekognition Image)
        .mp3 / .wav / .flac → AudioAnalyzer  (Transcribe)
        .txt / .pdf         → DocumentAnalyzer (Textract)
        
    """
    from pathlib import Path
    ext = Path(file_path).suffix.lower()

    # Check video extensions explicitly first — more reliable than MIME
    # because mimetypes.guess_type() can map .mp4 to "video/mp4" OR
    # "audio/mp4" depending on the OS, which would send it to AudioAnalyzer.
    if ext in VIDEO_EXTENSIONS:
        return VideoAnalyzer(config), DataType.VIDEO

    mime, _ = mimetypes.guess_type(file_path)

    if mime is None:
        logger.warning("Could not determine MIME type for: %s", file_path)
        return ImageAnalyzer(config), DataType.UNKNOWN

    if mime in VIDEO_MIME_TYPES:
        return VideoAnalyzer(config), DataType.VIDEO

    if mime.startswith("image/"):
        return ImageAnalyzer(config), DataType.IMAGE

    if mime.startswith("audio/"):
        return AudioAnalyzer(config), DataType.AUDIO

    if mime in ("text/plain", "application/pdf", "application/msword"):
        return DocumentAnalyzer(config), DataType.DOCUMENT

    # Default to image for unrecognised types
    logger.warning("Unrecognised MIME type '%s', defaulting to ImageAnalyzer", mime)
    return ImageAnalyzer(config), DataType.UNKNOWN
    


# ---------------------------------------------------------------------------
# QualityScorer
# ---------------------------------------------------------------------------

class QualityScorer:
    """
    Converts raw analyzer output into a normalised quality score (0.0–1.0).

    Quality scoring is subjective — what counts as "high quality" depends
    on the use case. Here we define quality as a weighted combination of:

      For images:
        - AWS confidence in its label detections (higher = clearer image)
        - Whether the image passed the safety/moderation check
        - How many distinct labels were detected (more = richer content)

      For documents/audio:
        - Average word-level or line-level confidence from the AI service
        - Word count (very short texts score lower — likely low content value)

    All scores are normalised to 0.0–1.0 so they're comparable across types.
    """

    # Minimum word count for a document/audio to be considered non-trivial
    MIN_WORD_COUNT = 20

    def score(self, result: dict[str, Any]):
        """
        Score an analyzer result and return an enriched dict with quality fields.

        Args:
            result: The dict returned by any Analyzer.analyze() call.

        Returns:
            The original result dict plus:
            {
                "quality_score":  0.87,          # 0.0–1.0
                "quality_label":  "high",        # "high" / "medium" / "low"
                "quality_reason": "explanation"  # human-readable explanation
            }
        """
        analyzer = result.get("analyzer", "unknown")

        if analyzer == "rekognition":
            score, reason = self._score_image(result)
        elif analyzer == "rekognition-video":
            score, reason = self._score_video(result)
        elif analyzer in ("comprehend", "textract"):
            score, reason = self._score_document(result)
        elif analyzer == "transcribe":
            score, reason = self._score_audio(result)
        else:
            score, reason = 0.5, "Unknown analyzer — defaulting to neutral score"

        score = round(max(0.0, min(1.0, score)), 3)  # clamp to [0, 1]
        label = self._label(score)

        logger.info(
            "Quality score for %s: %.3f (%s) — %s",
            result.get("s3_key", "?"), score, label, reason,
        )

        return {
            **result,
            "quality_score": score,
            "quality_label": label,
            "quality_reason": reason,
        }

    # ------------------------------------------------------------------
    # Scoring logic per data type
    # ------------------------------------------------------------------

    def _score_image(self, result: dict):
        """
        Score an image based on Rekognition output.

        Formula:
          - Start with average confidence across detected labels (0–1)
          - Penalise -0.4 if the image failed the safety/moderation check
          - Penalise -0.1 if fewer than 3 labels were detected (sparse image)
        """
        labels = result.get("labels", [])

        if not labels:
            return 0.1, "No labels detected — image may be blank or unrecognisable"

        avg_confidence = sum(l["confidence"] for l in labels) / len(labels) / 100.0

        score = avg_confidence

        if not result.get("is_safe", True):
            score -= 0.4
            reason = f"Unsafe content detected — base confidence {avg_confidence:.2f}, penalised -0.40"
        elif len(labels) < 3:
            score -= 0.1
            reason = f"Few labels detected ({len(labels)}) — image may lack content richness"
        else:
            reason = (
                f"Avg label confidence {avg_confidence:.2f}, "
                f"{len(labels)} labels detected, content is safe"
            )

        return score, reason

    def _score_document(self, result: dict):
        """
        Score a document based on Comprehend or Textract output.

        Formula:
          - Start with average confidence (0–1)
          - Scale down if word count is below minimum threshold
        """
        confidence = result.get("confidence", 0)

        # Comprehend returns confidence as 0–1, Textract as 0–100
        if confidence > 1.0:
            confidence = confidence / 100.0

        word_count = result.get("word_count", 0)

        if word_count == 0:
            return 0.0, "No text detected — document may be empty or unreadable"

        # Scale confidence down proportionally for short documents
        length_factor = min(1.0, word_count / self.MIN_WORD_COUNT)
        score = confidence * length_factor

        reason = (
            f"Confidence {confidence:.2f}, word count {word_count} "
            f"(length factor {length_factor:.2f})"
        )

        return score, reason

    def _score_audio(self, result: dict):
        """
        Score an audio file based on Transcribe output.

        Formula:
          - Start with average word confidence (0–1)
          - Scale down if transcript is very short (low content value)
        """
        confidence = result.get("confidence", 0.0)
        word_count = result.get("word_count", 0)

        if word_count == 0:
            return 0.0, "No words transcribed — audio may be silent or too noisy"

        length_factor = min(1.0, word_count / self.MIN_WORD_COUNT)
        score = confidence * length_factor

        reason = (
            f"Avg word confidence {confidence:.2f}, word count {word_count} "
            f"(length factor {length_factor:.2f})"
        )

        return score, reason
    
    def _score_video(self, result: dict):
        """
        Score a video based on Rekognition Video output.

        Formula:
          - Start with average confidence across all label detections (0–1)
          - Bonus for richness: more unique labels = more content diversity
          - Penalise if very few unique labels detected (sparse video)
        """
        labels = result.get("labels", [])
        unique_count = result.get("unique_count", 0)

        if not labels:
            return 0.1, "No labels detected — video may be blank or unprocessable"

        avg_confidence = sum(l["confidence"] for l in labels) / len(labels) / 100.0

        # Richness bonus: reward videos with diverse content
        # Cap at 10 unique labels for full bonus (0.1 max bonus)
        richness_bonus = min(0.1, unique_count / 100.0)
        score = avg_confidence + richness_bonus

        if unique_count < 3:
            score -= 0.1
            reason = (
                f"Few unique labels ({unique_count}) — video may lack content diversity. "
                f"Avg confidence {avg_confidence:.2f}"
            )
        else:
            reason = (
                f"Avg confidence {avg_confidence:.2f}, "
                f"{unique_count} unique labels across {len(labels)} detections"
            )

        return score, reason

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    @staticmethod
    def _label(score: float):
        """Convert a numeric score to a human-readable quality label."""
        if score >= 0.75:
            return "high"
        if score >= 0.4:
            return "medium"
        return "low"
