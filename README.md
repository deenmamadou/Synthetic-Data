# Synthetic Data QA Pipeline

A scalable quality assurance pipeline for validating synthetic audio-transcript pairs. Designed for high-volume synthetic speech data production.

## Overview

This pipeline validates (audio, transcript) pairs through three stages:

1. **Stage 0: Transcript Validation** - Fast, text-only style guide compliance
2. **Stage 1: Audio Validation** - Signal quality checks (clipping, silence, duration)
3. **Stage 2: ASR Alignment** - Verify audio matches transcript using ASR

Files are scored and bucketed into: `ACCEPT`, `ACCEPT_LOW_SCORE`, `QUARANTINE`, or `REJECT`.

## Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/synthetic-data-qa.git
cd synthetic-data-qa

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### GPU Support (Recommended)

For faster ASR processing, install PyTorch with CUDA:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

## Quick Start

### 1. Initialize the database

```bash
python scripts/run_qa.py init
```

### 2. Process audio-transcript pairs

```bash
# Process a directory of pairs (assumes matching filenames: file1.wav <-> file1.txt)
python scripts/run_qa.py process --input-dir ./data/pairs

# With separate transcript directory
python scripts/run_qa.py process \
    --input-dir ./data/audio \
    --transcript-dir ./data/transcripts

# Skip ASR alignment (faster, but less accurate)
python scripts/run_qa.py process --input-dir ./data/pairs --no-alignment
```

### 3. Generate reports

```bash
# Text report
python scripts/run_qa.py report --batch-id 20240101_120000

# JSON report
python scripts/run_qa.py report --batch-id 20240101_120000 --format json
```

### 4. Sample for human review

```bash
python scripts/run_qa.py sample \
    --batch-id 20240101_120000 \
    --output-dir ./review \
    --strategy stratified
```

### 5. Validate a single pair (for testing)

```bash
python scripts/run_qa.py validate-single ./audio.wav ./transcript.txt
```

## Configuration

### Style Rules (`config/style_rules.yaml`)

Define transcript style requirements:
- Punctuation rules
- Casing rules  
- Number formatting (spoken vs written)
- Forbidden patterns
- Repetition limits
- Length constraints

### Thresholds (`config/thresholds.yaml`)

Configure quality thresholds:
- Audio: duration, clipping, silence ratios
- ASR: WER/CER accept/reject thresholds
- Scoring weights
- Bucket boundaries

### Error Taxonomy (`config/taxonomy.yaml`)

Defines all error codes and their severity levels for systematic tracking.

## Project Structure

```
synthetic-data-qa/
├── config/
│   ├── style_rules.yaml      # Transcript style guide
│   ├── thresholds.yaml       # QA thresholds
│   └── taxonomy.yaml         # Error code definitions
├── src/
│   ├── pipeline.py           # Main orchestrator
│   ├── validators/
│   │   ├── transcript.py     # Stage 0: Text validation
│   │   ├── audio.py          # Stage 1: Audio validation
│   │   └── alignment.py      # Stage 2: ASR alignment
│   ├── scoring/
│   │   └── scorer.py         # Combined scoring
│   ├── sampling/
│   │   └── sampler.py        # Human review sampling
│   ├── reporting/
│   │   └── dashboard.py      # Reports & drift detection
│   └── utils/
│       ├── db.py             # Database models
│       ├── text_normalizer.py
│       └── audio_utils.py
├── scripts/
│   └── run_qa.py             # CLI entry point
├── tests/
├── requirements.txt
└── README.md
```

## Python API

```python
from src.pipeline import Pipeline, AudioTranscriptPair

# Initialize pipeline
pipeline = Pipeline(
    use_alignment=True,
    asr_model_size="base",  # tiny, base, small, medium, large
    max_workers=4,
)

# Process a single pair
pair = AudioTranscriptPair(
    audio_path="./audio.wav",
    transcript_path="./transcript.txt",
    voice_id="voice_1",
    batch_id="batch_001",
)
result = pipeline.process_single(pair)

print(f"Bucket: {result.scoring_result.bucket}")
print(f"Score: {result.scoring_result.overall_score}")
print(f"WER: {result.scoring_result.alignment_result.wer}")

# Process a batch
pairs = [AudioTranscriptPair(...), ...]
results = pipeline.process_batch(pairs, batch_id="batch_001")
```

## Database

Results are stored in SQLite by default (`qa_results.db`). For production, use PostgreSQL:

```bash
export QA_DATABASE_URL="postgresql://user:pass@localhost/qa_db"
```

### Schema

- `qa_results`: Per-file validation results
- `batch_summaries`: Aggregated batch statistics
- `drift_alerts`: Quality drift notifications

## Scoring

Default scoring weights:
- ASR Agreement (WER): 40%
- Alignment Quality: 30%
- Audio Health: 20%
- Transcript Style: 10%

Bucket thresholds:
- **ACCEPT**: score ≥ 0.85, WER ≤ 10%
- **ACCEPT_LOW_SCORE**: score ≥ 0.70, WER ≤ 20%
- **QUARANTINE**: score ≥ 0.50, WER ≤ 30%
- **REJECT**: everything else

## Error Codes

Common error codes:
- `TEXT_STYLE_*`: Transcript style violations
- `AUDIO_CLIPPING`: Audio clipping detected
- `AUDIO_NO_SPEECH`: No speech in audio
- `PAIR_MISMATCH`: Audio doesn't match transcript
- `PAIR_SEVERE_MISMATCH`: WER > 50%

See `config/taxonomy.yaml` for the complete list.

## Performance Tips

1. **Use GPU for ASR**: Significantly faster with CUDA
2. **Adjust model size**: Use `tiny` or `base` for speed, `medium` or `large` for accuracy
3. **Skip alignment for pre-filtering**: Use `--no-alignment` for initial filtering, then run full pipeline on passing files
4. **Increase workers**: Use `--workers 8` on multi-core machines

## License

MIT
