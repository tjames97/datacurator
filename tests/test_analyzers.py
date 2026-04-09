"""
tests/test_analyzers.py
------------------------
Unit tests for ImageAnalyzer and DocumentAnalyzer.

Because Rekognition and Textract aren't fully supported by moto, we use
unittest.mock to patch the boto3 client and return fake API responses.

Key concepts:
  - unittest.mock.patch: temporarily replaces a real object with a fake one
  - MagicMock: a flexible fake object that records how it was called
  - Testing that your code correctly parses API responses
    (the logic YOU wrote, not AWS's API itself)
"""

import pytest
from unittest.mock import MagicMock, patch

from data_curator.config import AWSConfig
from data_curator.analyzers import ImageAnalyzer, DocumentAnalyzer, Analyzer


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


# Fake Rekognition response that mirrors the real AWS API structure
FAKE_REKOGNITION_LABELS = {
    "Labels": [
        {"Name": "Cat", "Confidence": 98.5},
        {"Name": "Animal", "Confidence": 97.2},
        {"Name": "Pet", "Confidence": 95.0},
        {"Name": "Furniture", "Confidence": 72.1},
    ]
}

FAKE_REKOGNITION_MODERATION = {
    "ModerationLabels": []  # empty = safe content
}

FAKE_REKOGNITION_MODERATION_UNSAFE = {
    "ModerationLabels": [
        {"Name": "Explicit Nudity", "Confidence": 91.0}
    ]
}

# Fake Textract response
FAKE_TEXTRACT_RESPONSE = {
    "Blocks": [
        {"BlockType": "PAGE", "Text": "", "Confidence": 99.0},
        {"BlockType": "LINE", "Text": "Hello from DataCurator", "Confidence": 99.1},
        {"BlockType": "LINE", "Text": "This is a test document", "Confidence": 98.5},
        {"BlockType": "WORD", "Text": "Hello", "Confidence": 99.0},
        {"BlockType": "WORD", "Text": "from", "Confidence": 99.0},
    ]
}


# ---------------------------------------------------------------------------
# Abstract base class tests
# ---------------------------------------------------------------------------

def test_analyzer_cannot_be_instantiated_directly(aws_config):
    """Analyzer is abstract — instantiating it directly should raise TypeError."""
    with pytest.raises(TypeError):
        Analyzer(aws_config)


def test_analyzer_subclass_must_implement_analyze(aws_config):
    """A subclass that doesn't implement analyze() should raise TypeError."""
    class IncompleteAnalyzer(Analyzer):
        pass  # forgot to implement analyze()

    with pytest.raises(TypeError):
        IncompleteAnalyzer(aws_config)


# ---------------------------------------------------------------------------
# ImageAnalyzer tests
# ---------------------------------------------------------------------------

@patch("data_curator.analyzers.boto3.Session")
def test_image_analyzer_returns_labels(mock_session, aws_config):
    """analyze() should parse Rekognition labels into the expected format."""
    mock_client = MagicMock()
    mock_client.detect_labels.return_value = FAKE_REKOGNITION_LABELS
    mock_client.detect_moderation_labels.return_value = FAKE_REKOGNITION_MODERATION
    mock_session.return_value.client.return_value = mock_client

    analyzer = ImageAnalyzer(aws_config)
    result = analyzer.analyze("raw/photo.jpg")

    assert result["label_count"] == 4
    assert result["top_labels"] == ["Cat", "Animal", "Pet"]
    assert result["is_safe"] is True
    assert result["analyzer"] == "rekognition"
    assert result["s3_key"] == "raw/photo.jpg"


@patch("data_curator.analyzers.boto3.Session")
def test_image_analyzer_detects_unsafe_content(mock_session, aws_config):
    """is_safe should be False when moderation labels are returned."""
    mock_client = MagicMock()
    mock_client.detect_labels.return_value = FAKE_REKOGNITION_LABELS
    mock_client.detect_moderation_labels.return_value = FAKE_REKOGNITION_MODERATION_UNSAFE
    mock_session.return_value.client.return_value = mock_client

    analyzer = ImageAnalyzer(aws_config)
    result = analyzer.analyze("raw/photo.jpg")

    assert result["is_safe"] is False
    assert len(result["moderation_labels"]) == 1
    assert result["moderation_labels"][0]["name"] == "Explicit Nudity"


@patch("data_curator.analyzers.boto3.Session")
def test_image_analyzer_empty_response(mock_session, aws_config):
    """analyze() should handle an empty Rekognition response gracefully."""
    mock_client = MagicMock()
    mock_client.detect_labels.return_value = {"Labels": []}
    mock_client.detect_moderation_labels.return_value = {"ModerationLabels": []}
    mock_session.return_value.client.return_value = mock_client

    analyzer = ImageAnalyzer(aws_config)
    result = analyzer.analyze("raw/blank.jpg")

    assert result["label_count"] == 0
    assert result["top_labels"] == []
    assert result["is_safe"] is True


# ---------------------------------------------------------------------------
# DocumentAnalyzer tests
# ---------------------------------------------------------------------------

@patch("data_curator.analyzers.boto3.Session")
def test_document_analyzer_extracts_text(mock_session, aws_config):
    """analyze() should join LINE blocks into readable text."""
    mock_client = MagicMock()
    mock_client.detect_document_text.return_value = FAKE_TEXTRACT_RESPONSE
    mock_session.return_value.client.return_value = mock_client

    analyzer = DocumentAnalyzer(aws_config)
    result = analyzer.analyze("raw/report.pdf")

    assert "Hello from DataCurator" in result["text"]
    assert "This is a test document" in result["text"]
    assert result["line_count"] == 2   # only LINE blocks counted
    assert result["word_count"] == 8   # "Hello from DataCurator\nThis is a test document"
    assert result["analyzer"] == "textract"


@patch("data_curator.analyzers.boto3.Session")
def test_document_analyzer_calculates_confidence(mock_session, aws_config):
    """analyze() should return the average confidence across LINE blocks."""
    mock_client = MagicMock()
    mock_client.detect_document_text.return_value = FAKE_TEXTRACT_RESPONSE
    mock_session.return_value.client.return_value = mock_client

    analyzer = DocumentAnalyzer(aws_config)
    result = analyzer.analyze("raw/report.pdf")

    # Average of 99.1 and 98.5 = 98.8
    assert result["confidence"] == 98.8


@patch("data_curator.analyzers.boto3.Session")
def test_document_analyzer_empty_document(mock_session, aws_config):
    """analyze() should handle a document with no detected text."""
    mock_client = MagicMock()
    mock_client.detect_document_text.return_value = {"Blocks": []}
    mock_session.return_value.client.return_value = mock_client

    analyzer = DocumentAnalyzer(aws_config)
    result = analyzer.analyze("raw/blank.pdf")

    assert result["text"] == ""
    assert result["line_count"] == 0
    assert result["word_count"] == 0
    assert result["confidence"] == 0.0
