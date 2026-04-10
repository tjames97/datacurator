# Intro

A self-directed project to rapidly get hands-on with Python SDKs, REST APIs, and AWS AI services - built from zero to a working multimodal data pipeline

# DataCurator

A Python CLI pipeline that ingests raw files (images, documents, audio), routes them through AWS AI services, scores their quality, and stores structured metadata in DynamoDB.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        DataCurator Pipeline                     │
│                                                                 │
│   Local files                                                   │
│       │                                                         │
│       ▼                                                         │
│   S3Uploader ──────────────────────► S3 Bucket                  │
│       │                                  │                      │
│       ▼                                  │                      │
│   get_analyzer()                         │                      │
│       │                                  │                      │
│       ├── ImageAnalyzer ◄────────── Rekognition                 │
│       │   (labels, moderation)           │                      │
│       │                                  │                      │
│       ├── DocumentAnalyzer ◄─────── Textract                    │
│       │   (text, confidence)             │                      │
│       │                                  │                      │
│       └── AudioAnalyzer ◄─────────  Transcribe ◄── S3 Bucket    │
│           (transcript, words)                                   │
│               │                                                 │
│               ▼                                                 │
│         QualityScorer                                           │
│         (0.0–1.0 score)                                         │
│               │                                                 │
│               ▼                                                 │
│         MetadataStore ─────────────► DynamoDB                   │
│         (put, query GSI)                                        │
└─────────────────────────────────────────────────────────────────┘
```

---

## AWS services used

| Service | Purpose | Free tier |
|---------|---------|-----------|
| S3 | File storage, Transcribe output | 5GB, 2k PUT, 20k GET/month |
| Rekognition | Image label and moderation detection | Credits-based |
| Textract | Document text extraction | 1,000 pages/month (3 months) |
| Transcribe | Audio transcription | 60 mins/month (12 months) |
| DynamoDB | Metadata storage and querying | 25GB, 200M requests/month (always free) |

---

## Project structure

```
datacurator/
├── data_curator/               # Main package
│   ├── config.py               # Settings loaded from .env
│   ├── s3_uploader.py          # S3 upload + pre-signed URLs
│   ├── analyzers.py            # Base Analyzer ABC + ImageAnalyzer + DocumentAnalyzer
│   ├── audio_analyzer.py       # AudioAnalyzer (async Transcribe polling)
│   ├── quality_scorer.py       # QualityScorer + DataType enum + get_analyzer factory
│   ├── metadata_store.py       # DynamoDB read/write + GSI queries
│   ├── pipeline.py             # End-to-end orchestration
│   └── logging_config.py       # Centralised logging setup
├── tests/
│   ├── test_s3_uploader.py     # S3 tests (moto mock)
│   ├── test_analyzers.py       # Rekognition + Textract tests (unittest.mock)
│   ├── test_quality_scorer.py  # QualityScorer + factory tests
│   └── test_metadata_store.py  # DynamoDB tests (moto mock)
├── sample_files/               # Drop test images, audio, text files here
├── run_data_curator.py         # Full end-to-end pipeline: S3 upload, Image/Document/Audio analysis, and quality scoring
├── cleanup.py                  # Delete all AWS resources (run after each session)
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/yourusername/datacurator.git
cd datacurator
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure AWS credentials

```bash
cp .env.example .env
# Edit .env with your AWS credentials
```

Create an IAM user with the following permissions:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "s3:CreateBucket", "s3:PutObject", "s3:GetObject",
        "s3:HeadBucket", "s3:HeadObject", "s3:DeleteObject",
        "s3:ListBucket"
      ],
      "Resource": "*"
    },
    {
      "Effect": "Allow",
      "Action": [
        "rekognition:DetectLabels",
        "rekognition:DetectModerationLabels"
      ],
      "Resource": "*"
    },
    {
      "Effect": "Allow",
      "Action": [
        "textract:DetectDocumentText",
        "textract:AnalyzeDocument"
      ],
      "Resource": "*"
    },
    {
      "Effect": "Allow",
      "Action": [
        "transcribe:StartTranscriptionJob",
        "transcribe:GetTranscriptionJob"
      ],
      "Resource": "*"
    },
    {
      "Effect": "Allow",
      "Action": [
        "dynamodb:CreateTable", "dynamodb:PutItem", "dynamodb:GetItem",
        "dynamodb:Query", "dynamodb:Scan", "dynamodb:DescribeTable",
        "dynamodb:DeleteItem", "dynamodb:BatchWriteItem"
      ],
      "Resource": "*"
    }
  ]
}
```

### 3. Add sample files

Drop files into `sample_files/`:

|   Type   |    Extension   | Analyzed by |
|----------|----------------|-------------|
| Image    | `.jpg`, `.png` | Rekognition |
| Video    | `.mp4`, `.mov` | Rekognition |
| Document | `.txt`, `.pdf` | Textract    |
| Audio    | `.mp3`, `.wav` | Transcribe  |

---

## Running the pipeline

```bash

# Full end-to-end pipeline
python run_data_curator.py               # S3 upload and pre-signed URLs, image and document analysis, audio transcription, quality scoring, writes to DynamoDB
python run_data_curator.py --dry-run     # analyze and score only, no DynamoDB writes
python run_data_curator.py --query-only  # query existing DynamoDB data

# Cleanup — run at end of every session to stay within free tier
python cleanup.py
python cleanup.py --force        # skip confirmation prompt
```

---

## Running tests

```bash
pytest tests/ -v
pytest tests/ -v --cov=data_curator   # with coverage report
```

All tests use `moto` and `unittest.mock` to simulate AWS — no real API calls, no cost.

```
tests/test_s3_uploader.py      7 tests
tests/test_analyzers.py        8 tests
tests/test_quality_scorer.py  12 tests
tests/test_metadata_store.py   9 tests
─────────────────────────────────────
Total                         36 tests
```

---

## Key design decisions

**Why DynamoDB instead of a SQL database?**
The data shape varies per file type — images have labels, documents have word counts, audio has transcripts. DynamoDB's schemaless design lets each item store only the fields relevant to its type without nullable columns or multiple tables. The always-free tier also makes it ideal for a learning project.

**Why an abstract base class for Analyzer?**
`Analyzer` defines a contract — any subclass must implement `analyze(key)`. This means the pipeline can call `analyzer.analyze(key)` without knowing whether it's talking to Rekognition, Textract, or Transcribe. Adding a new data type requires only a new class, not changes to the pipeline.

**Why a GSI for quality queries?**
Without the GSI, finding all high-quality items would require a full table scan — reading every item regardless of relevance. The GSI pre-sorts items by `quality_label` + `quality_score` so the query jumps directly to the right items, staying fast as the table grows.

**Why async polling for Transcribe?**
Transcribing audio takes real processing time. Holding an open HTTP connection for 30–60 seconds would be fragile and wasteful. The async pattern — start job, poll until complete, fetch results — is the standard approach for long-running cloud operations and appears across many AWS services (Batch, Glue, SageMaker).

**Why Decimal instead of float for DynamoDB?**
DynamoDB rejects Python floats. Converting via string (`Decimal(str(value))`) avoids floating-point precision issues that arise from converting directly (`Decimal(0.87)` can produce `Decimal('0.86999999...')`).

---

## Known limitations

- `get_analyzer()` routes by MIME type, so a JPEG of a scanned document is treated as an image rather than a document. A production system would ask the user to explicitly tag the data type at upload time.
- Transcribe only supports `en-US` in the current implementation. Language detection could be added using the `IdentifyLanguage` parameter.
- The quality scoring weights are arbitrary starting points — a real system would tune these based on downstream model performance on the curated data.
- Multi-page PDFs require Textract's async API (`start_document_text_detection`) rather than the synchronous `detect_document_text` used here.

---

## Cost awareness

Run `python cleanup.py` after every session to delete S3 objects and DynamoDB items.

## Next Steps

While this project was purely for self-education purposes, I found an interesting use case to expand this project to. I'm a huge football fan. One of the coolest things I've seen watching football in recent years is how games presented on Amazon Prime will predict the probability of an offensive or defensive play using the live positions of the players on the broadcase.

My goal is to discover how to recreate that on a smaller scale and, obviously, with less training data than Prime has access to. It's intimidating but also exciting.
