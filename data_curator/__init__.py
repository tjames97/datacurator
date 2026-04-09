"""
DataCurator — a Python project for learning AWS SDKs, APIs, and cloud integrations.

"""

from data_curator.config import load_config, AWSConfig
from data_curator.s3_uploader import S3Uploader
from data_curator.analyzers import ImageAnalyzer, DocumentAnalyzer
from data_curator.audio_analyzer import AudioAnalyzer
from data_curator.video_analyzer import VideoAnalyzer
from data_curator.quality_scorer import QualityScorer, DataType, get_analyzer
from data_curator.metadata_store import MetadataStore
from data_curator.pipeline import Pipeline, PipelineResult, PipelineSummary

## MENU: declare which classes/functions get exported from datacurator package
__all__ = [
    "load_config", "AWSConfig", 
    "S3Uploader", 
    "ImageAnalyzer", "DocumentAnalyzer",
    "AudioAnalyzer",
    "VideoAnalyzer",
    "QualityScorer", "DataType", "get_analyzer",
    "MetadataStore",
    "Pipeline", "PipelineResult", "PipelineSummary"
           ]
