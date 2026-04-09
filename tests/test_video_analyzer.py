"""
tests/test_video_analyzer.py
-----------------------------
Unit tests for VideoAnalyzer and video routing in get_analyzer().

Key things tested:
  - Factory correctly routes .mp4, .mov, .avi to VideoAnalyzer
  - _parse_labels correctly structures the Rekognition Video response
  - QualityScorer correctly scores rekognition-video results
  - Video files are not accidentally routed to AudioAnalyzer
"""

import pytest
from unittest.mock import MagicMock, patch

from data_curator.config import AWSConfig
from data_curator.video_analyzer import VideoAnalyzer
from data_curator.quality_scorer import QualityScorer, DataType, get_analyzer
from data_curator.audio_analyzer import AudioAnalyzer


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
def scorer() -> QualityScorer:
    return QualityScorer()


# Fake Rekognition Video response from get_label_detection
FAKE_VIDEO_LABELS = [
    {"Timestamp": 0,    "Label": {"Name": "Person",  "Confidence": 99.1, "Parents": [], "Instances": []}},
    {"Timestamp": 500,  "Label": {"Name": "Car",     "Confidence": 97.3, "Parents": [], "Instances": []}},
    {"Timestamp": 1000, "Label": {"Name": "Road",    "Confidence": 95.8, "Parents": [], "Instances": []}},
    {"Timestamp": 1500, "Label": {"Name": "Person",  "Confidence": 98.2, "Parents": [], "Instances": []}},
    {"Timestamp": 2000, "Label": {"Name": "Vehicle", "Confidence": 94.5, "Parents": [], "Instances": []}},
]


# ---------------------------------------------------------------------------
# Factory routing tests
# ---------------------------------------------------------------------------

@patch("data_curator.video_analyzer.boto3.Session")
def test_factory_routes_mp4_to_video_analyzer(mock_session, aws_config):
    """get_analyzer() should route .mp4 files to VideoAnalyzer."""
    analyzer, data_type = get_analyzer("clip.mp4", aws_config)
    assert isinstance(analyzer, VideoAnalyzer)
    assert data_type == DataType.VIDEO


@patch("data_curator.video_analyzer.boto3.Session")
def test_factory_routes_mov_to_video_analyzer(mock_session, aws_config):
    """get_analyzer() should route .mov files to VideoAnalyzer."""
    analyzer, data_type = get_analyzer("recording.mov", aws_config)
    assert isinstance(analyzer, VideoAnalyzer)
    assert data_type == DataType.VIDEO


@patch("data_curator.video_analyzer.boto3.Session")
def test_factory_routes_avi_to_video_analyzer(mock_session, aws_config):
    """get_analyzer() should route .avi files to VideoAnalyzer."""
    analyzer, data_type = get_analyzer("footage.avi", aws_config)
    assert isinstance(analyzer, VideoAnalyzer)
    assert data_type == DataType.VIDEO


@patch("data_curator.audio_analyzer.boto3.Session")
def test_factory_does_not_route_mp4_to_audio(mock_session, aws_config):
    """
    .mp4 files should NOT go to AudioAnalyzer.
    This was a real routing bug — video/mp4 MIME type can be ambiguous.
    The factory checks file extension first to avoid this.
    """
    analyzer, data_type = get_analyzer("clip.mp4", aws_config)
    assert not isinstance(analyzer, AudioAnalyzer)


# ---------------------------------------------------------------------------
# VideoAnalyzer parsing tests
# ---------------------------------------------------------------------------

@patch("data_curator.video_analyzer.boto3.Session")
def test_video_analyzer_parses_labels(mock_session, aws_config):
    """analyze() should parse Rekognition Video labels into structured format."""
    mock_client = MagicMock()
    mock_client.start_label_detection.return_value = {"JobId": "test-job-123"}
    mock_client.get_label_detection.return_value = {
        "JobStatus": "SUCCEEDED",
        "Labels": FAKE_VIDEO_LABELS,
    }
    mock_session.return_value.client.return_value = mock_client

    analyzer = VideoAnalyzer(aws_config)
    result = analyzer.analyze("raw/clip.mp4")

    assert result["analyzer"] == "rekognition-video"
    assert result["label_count"] == 5
    assert result["unique_count"] == 4   # Person, Car, Road, Vehicle
    assert result["s3_key"] == "raw/clip.mp4"
    assert result["job_id"] == "test-job-123"


@patch("data_curator.video_analyzer.boto3.Session")
def test_video_analyzer_includes_timestamps(mock_session, aws_config):
    """Parsed labels should include millisecond timestamps."""
    mock_client = MagicMock()
    mock_client.start_label_detection.return_value = {"JobId": "test-job-123"}
    mock_client.get_label_detection.return_value = {
        "JobStatus": "SUCCEEDED",
        "Labels": FAKE_VIDEO_LABELS,
    }
    mock_session.return_value.client.return_value = mock_client

    analyzer = VideoAnalyzer(aws_config)
    result = analyzer.analyze("raw/clip.mp4")

    first_label = result["labels"][0]
    assert "timestamp_ms" in first_label
    assert "name" in first_label
    assert "confidence" in first_label


@patch("data_curator.video_analyzer.boto3.Session")
def test_video_analyzer_deduplicates_top_labels(mock_session, aws_config):
    """top_labels should list each label name only once."""
    mock_client = MagicMock()
    mock_client.start_label_detection.return_value = {"JobId": "test-job-123"}
    mock_client.get_label_detection.return_value = {
        "JobStatus": "SUCCEEDED",
        "Labels": FAKE_VIDEO_LABELS,
    }
    mock_session.return_value.client.return_value = mock_client

    analyzer = VideoAnalyzer(aws_config)
    result = analyzer.analyze("raw/clip.mp4")

    # Person appears twice in FAKE_VIDEO_LABELS but should only appear once in top_labels
    assert result["top_labels"].count("Person") == 1


@patch("data_curator.video_analyzer.boto3.Session")
def test_video_analyzer_empty_response(mock_session, aws_config):
    """analyze() should handle a video with no detected labels."""
    mock_client = MagicMock()
    mock_client.start_label_detection.return_value = {"JobId": "test-job-empty"}
    mock_client.get_label_detection.return_value = {
        "JobStatus": "SUCCEEDED",
        "Labels": [],
    }
    mock_session.return_value.client.return_value = mock_client

    analyzer = VideoAnalyzer(aws_config)
    result = analyzer.analyze("raw/blank.mp4")

    assert result["label_count"] == 0
    assert result["unique_count"] == 0
    assert result["top_labels"] == []


# ---------------------------------------------------------------------------
# Quality scoring tests
# ---------------------------------------------------------------------------

def test_video_scores_high_with_rich_content(scorer):
    """High confidence + many unique labels → high quality score."""
    result = {
        "analyzer":      "rekognition-video",
        "s3_key":        "raw/clip.mp4",
        "labels":        [{"name": l, "confidence": 95.0, "timestamp_ms": i * 500}
                          for i, l in enumerate(["Person", "Car", "Road", "Tree", "Sky"])],
        "unique_count":  5,
        "unique_labels": ["Person", "Car", "Road", "Tree", "Sky"],
        "top_labels":    ["Person", "Car", "Road"],
    }
    scored = scorer.score(result)
    assert scored["quality_score"] >= 0.75
    assert scored["quality_label"] == "high"


def test_video_scores_low_with_no_labels(scorer):
    """No labels detected → low quality score."""
    result = {
        "analyzer":      "rekognition-video",
        "s3_key":        "raw/blank.mp4",
        "labels":        [],
        "unique_count":  0,
        "unique_labels": [],
        "top_labels":    [],
    }
    scored = scorer.score(result)
    assert scored["quality_score"] <= 0.2
    assert scored["quality_label"] == "low"


def test_video_score_clamped_to_one(scorer):
    """Quality score should never exceed 1.0."""
    result = {
        "analyzer":      "rekognition-video",
        "s3_key":        "raw/perfect.mp4",
        "labels":        [{"name": "X", "confidence": 100.0, "timestamp_ms": i}
                          for i in range(50)],
        "unique_count":  50,
        "unique_labels": [f"Label{i}" for i in range(50)],
        "top_labels":    ["Label0"],
    }
    scored = scorer.score(result)
    assert scored["quality_score"] <= 1.0
