"""
tests/test_quality_scorer.py
-----------------------------
Unit tests for QualityScorer and get_analyzer factory function.

QualityScorer is pure Python with no AWS calls, so no mocking needed —
these tests are fast and simple.
"""

import pytest
from unittest.mock import patch

from data_curator.config import AWSConfig
from data_curator.quality_scorer import QualityScorer, DataType, get_analyzer
from data_curator.analyzers import ImageAnalyzer, DocumentAnalyzer
from data_curator.audio_analyzer import AudioAnalyzer


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def scorer() -> QualityScorer:
    return QualityScorer()


@pytest.fixture
def aws_config() -> AWSConfig:
    return AWSConfig(
        region="us-east-1",
        bucket_name="test-bucket",
        access_key_id="fake",
        secret_access_key="fake",
    )


# ---------------------------------------------------------------------------
# Image scoring tests
# ---------------------------------------------------------------------------

def test_image_high_quality_score(scorer):
    """High-confidence, many labels, safe content → high score."""
    result = {
        "analyzer": "rekognition",
        "s3_key": "raw/photo.jpg",
        "labels": [
            {"name": "Cat", "confidence": 98.0},
            {"name": "Animal", "confidence": 96.0},
            {"name": "Pet", "confidence": 94.0},
            {"name": "Fur", "confidence": 90.0},
        ],
        "is_safe": True,
        "moderation_labels": [],
        "label_count": 4,
    }
    scored = scorer.score(result)
    assert scored["quality_score"] >= 0.75
    assert scored["quality_label"] == "high"


def test_image_unsafe_content_penalised(scorer):
    """Unsafe content should result in a low quality score."""
    result = {
        "analyzer": "rekognition",
        "s3_key": "raw/photo.jpg",
        "labels": [{"name": "Person", "confidence": 95.0}],
        "is_safe": False,
        "moderation_labels": [{"name": "Explicit", "confidence": 90.0}],
        "label_count": 1,
    }
    scored = scorer.score(result)
    assert scored["quality_score"] < 0.75
    assert scored["quality_label"] in ("low", "medium")


def test_image_no_labels_scores_low(scorer):
    """No labels detected → very low score."""
    result = {
        "analyzer": "rekognition",
        "s3_key": "raw/blank.jpg",
        "labels": [],
        "is_safe": True,
        "moderation_labels": [],
        "label_count": 0,
    }
    scored = scorer.score(result)
    assert scored["quality_score"] <= 0.1
    assert scored["quality_label"] == "low"


# ---------------------------------------------------------------------------
# Document scoring tests
# ---------------------------------------------------------------------------

def test_document_high_quality_score(scorer):
    """High confidence and adequate word count → high score."""
    result = {
        "analyzer": "comprehend",
        "s3_key": "raw/article.txt",
        "confidence": 0.97,
        "word_count": 150,
    }
    scored = scorer.score(result)
    assert scored["quality_score"] >= 0.75
    assert scored["quality_label"] == "high"


def test_document_zero_words_scores_zero(scorer):
    """Empty document → score of 0.0."""
    result = {
        "analyzer": "comprehend",
        "s3_key": "raw/empty.txt",
        "confidence": 0.0,
        "word_count": 0,
    }
    scored = scorer.score(result)
    assert scored["quality_score"] == 0.0
    assert scored["quality_label"] == "low"


def test_document_short_text_penalised(scorer):
    """Very short text is penalised via the length factor."""
    result = {
        "analyzer": "comprehend",
        "s3_key": "raw/short.txt",
        "confidence": 0.99,
        "word_count": 5,  # well below MIN_WORD_COUNT of 20
    }
    scored = scorer.score(result)
    # length_factor = 5/20 = 0.25, score = 0.99 * 0.25 ≈ 0.25
    assert scored["quality_score"] < 0.4
    assert scored["quality_label"] == "low"


# ---------------------------------------------------------------------------
# Audio scoring tests
# ---------------------------------------------------------------------------

def test_audio_high_quality_score(scorer):
    """High confidence and adequate word count → high score."""
    result = {
        "analyzer": "transcribe",
        "s3_key": "raw/interview.mp3",
        "confidence": 0.96,
        "word_count": 80,
        "transcript": "This is a long and clear recording with many words.",
    }
    scored = scorer.score(result)
    assert scored["quality_score"] >= 0.75
    assert scored["quality_label"] == "high"


def test_audio_silent_scores_zero(scorer):
    """Silent audio with no transcript → score of 0.0."""
    result = {
        "analyzer": "transcribe",
        "s3_key": "raw/silent.mp3",
        "confidence": 0.0,
        "word_count": 0,
        "transcript": "",
    }
    scored = scorer.score(result)
    assert scored["quality_score"] == 0.0


# ---------------------------------------------------------------------------
# Score clamping tests
# ---------------------------------------------------------------------------

def test_score_never_exceeds_1(scorer):
    """Quality score should always be clamped to [0, 1]."""
    result = {
        "analyzer": "rekognition",
        "s3_key": "raw/test.jpg",
        "labels": [{"name": "X", "confidence": 100.0}] * 20,
        "is_safe": True,
        "moderation_labels": [],
        "label_count": 20,
    }
    scored = scorer.score(result)
    assert scored["quality_score"] <= 1.0


def test_score_never_below_0(scorer):
    """Quality score should always be clamped to [0, 1]."""
    result = {
        "analyzer": "rekognition",
        "s3_key": "raw/test.jpg",
        "labels": [{"name": "X", "confidence": 10.0}],
        "is_safe": False,
        "moderation_labels": [{"name": "Explicit", "confidence": 99.0}],
        "label_count": 1,
    }
    scored = scorer.score(result)
    assert scored["quality_score"] >= 0.0


# ---------------------------------------------------------------------------
# Factory function tests
# ---------------------------------------------------------------------------

@patch("data_curator.analyzers.boto3.Session")
def test_factory_image_file(mock_session, aws_config):
    """get_analyzer() should return ImageAnalyzer for image files."""
    analyzer, data_type = get_analyzer("photo.jpg", aws_config)
    assert isinstance(analyzer, ImageAnalyzer)
    assert data_type == DataType.IMAGE

@patch("data_curator.analyzers.boto3.Session")
def test_factory_audio_file(mock_session, aws_config):
    """get_analyzer() should return AudioAnalyzer for audio files."""
    analyzer, data_type = get_analyzer("recording.mp3", aws_config)
    assert isinstance(analyzer, AudioAnalyzer)
    assert data_type == DataType.AUDIO

@patch("data_curator.analyzers.boto3.Session")
def test_factory_text_file(mock_session, aws_config):
    """get_analyzer() should return DocumentAnalyzer for text files."""
    analyzer, data_type = get_analyzer("report.txt", aws_config)
    assert isinstance(analyzer, DocumentAnalyzer)
    assert data_type == DataType.DOCUMENT
