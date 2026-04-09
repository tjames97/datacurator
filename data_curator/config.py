"""
config.py
---------
Centralised configuration for DataCurator.
All AWS settings are read from environment variables (or a .env file).
Nothing is hard-coded — this is the pattern you'll use in every real project.
"""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

# Load variables from .env into the process environment.
# In production you'd use AWS Secrets Manager or Parameter Store instead.
load_dotenv()


@dataclass(frozen=True)
class AWSConfig:
    """Immutable snapshot of AWS settings for the current run."""
    region: str
    bucket_name: str
    access_key_id: str
    secret_access_key: str


def load_config():
    """
    Build an AWSConfig from environment variables.
    Raises a clear ValueError if anything required is missing,
    rather than failing mysteriously deep inside boto3.
    """
    required = {
        "AWS_REGION": os.getenv("AWS_REGION"),
        "S3_BUCKET_NAME": os.getenv("S3_BUCKET_NAME"),
        "AWS_ACCESS_KEY_ID": os.getenv("AWS_ACCESS_KEY_ID"),
        "AWS_SECRET_ACCESS_KEY": os.getenv("AWS_SECRET_ACCESS_KEY"),
    }

    missing = [k for k, v in required.items() if not v]
    if missing:
        raise ValueError(
            f"Missing required environment variables: {', '.join(missing)}\n"
            "Copy .env.example to .env and fill in your values."
        )

    return AWSConfig(
        region=required["AWS_REGION"],
        bucket_name=required["S3_BUCKET_NAME"],
        access_key_id=required["AWS_ACCESS_KEY_ID"],
        secret_access_key=required["AWS_SECRET_ACCESS_KEY"],
    )
