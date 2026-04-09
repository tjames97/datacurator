"""
logging_config.py
-----------------
Centralised logging configuration for DataCurator.

Import and call setup_logging() at the top of any run script
instead of repeating basicConfig() everywhere.

Usage:
    from data_curator.logging_config import setup_logging
    setup_logging()          # logs to console only
    setup_logging("run.log") # logs to console + file
"""

import logging
import sys
from pathlib import Path


def setup_logging(log_file: str | None = None, level: int = logging.INFO):
    """
    Configure logging for the DataCurator pipeline.

    Args:
        log_file: Optional path to write logs to a file as well as console.
        level:    Logging level (default INFO). Use logging.DEBUG for verbose output.
    """
    fmt = "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s"
    datefmt = "%H:%M:%S"

    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout)
    ]

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format=fmt,
        datefmt=datefmt,
        handlers=handlers,
        force=True,  # override any existing config
    )

    # Silence noisy boto3/botocore debug logs unless we're in DEBUG mode
    if level > logging.DEBUG:
        logging.getLogger("boto3").setLevel(logging.WARNING)
        logging.getLogger("botocore").setLevel(logging.WARNING)
        logging.getLogger("urllib3").setLevel(logging.WARNING)
