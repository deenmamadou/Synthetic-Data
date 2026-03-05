"""
Database models and utilities for storing QA results.

Uses SQLAlchemy for ORM with SQLite (dev) or PostgreSQL (prod).
"""

import os
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Float,
    Boolean,
    DateTime,
    Text,
    JSON,
    ForeignKey,
    Index,
    Enum as SQLEnum,
)
from sqlalchemy.orm import (
    declarative_base,
    sessionmaker,
    relationship,
    Session,
)
import enum


Base = declarative_base()


class BucketType(enum.Enum):
    """QA result bucket classification."""
    ACCEPT = "accept"
    ACCEPT_LOW_SCORE = "accept_low_score"
    QUARANTINE = "quarantine"
    REJECT = "reject"


class QAResult(Base):
    """Main table storing QA results for each audio-transcript pair."""
    
    __tablename__ = "qa_results"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    
    # File identification
    file_id = Column(String(255), unique=True, nullable=False, index=True)
    audio_path = Column(Text, nullable=False)
    transcript_path = Column(Text, nullable=False)
    
    # Metadata (for stratification and analysis)
    voice_id = Column(String(100), index=True)
    synthesis_config = Column(String(100), index=True)
    source_type = Column(String(100), index=True)
    batch_id = Column(String(100), index=True)
    
    # Stage 0: Transcript validation results
    transcript_text = Column(Text)
    normalized_text = Column(Text)
    style_pass = Column(Boolean)
    text_quality_score = Column(Float)
    transcript_violations = Column(JSON)  # List of violation dicts
    
    # Stage 1: Audio validation results
    duration_sec = Column(Float)
    sample_rate = Column(Integer)
    peak_amplitude = Column(Float)
    rms = Column(Float)
    clipping_ratio = Column(Float)
    speech_ratio = Column(Float)
    leading_silence_sec = Column(Float)
    trailing_silence_sec = Column(Float)
    audio_pass = Column(Boolean)
    
    # Stage 2: ASR alignment results
    asr_hypothesis = Column(Text)
    wer = Column(Float)
    cer = Column(Float)
    keyword_coverage = Column(Float)
    length_ratio = Column(Float)
    avg_confidence = Column(Float)
    alignment_gaps = Column(Integer)
    alignment_pass = Column(Boolean)
    
    # Overall results
    overall_score = Column(Float, index=True)
    bucket = Column(SQLEnum(BucketType), index=True)
    error_codes = Column(JSON)  # List of error code strings
    
    # Processing metadata
    processed_at = Column(DateTime, default=datetime.utcnow, index=True)
    processing_time_ms = Column(Integer)
    pipeline_version = Column(String(50))
    
    # Human review (if sampled)
    sampled_for_review = Column(Boolean, default=False, index=True)
    human_judgment = Column(String(50))  # "correct", "incorrect", "borderline"
    human_notes = Column(Text)
    reviewed_at = Column(DateTime)
    reviewer_id = Column(String(100))
    
    # Indexes for common queries
    __table_args__ = (
        Index("ix_qa_results_bucket_processed", "bucket", "processed_at"),
        Index("ix_qa_results_voice_bucket", "voice_id", "bucket"),
        Index("ix_qa_results_batch_bucket", "batch_id", "bucket"),
    )
    
    def __repr__(self):
        return f"<QAResult(file_id='{self.file_id}', bucket={self.bucket}, score={self.overall_score})>"
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "file_id": self.file_id,
            "audio_path": self.audio_path,
            "transcript_path": self.transcript_path,
            "voice_id": self.voice_id,
            "synthesis_config": self.synthesis_config,
            "source_type": self.source_type,
            "batch_id": self.batch_id,
            "style_pass": self.style_pass,
            "text_quality_score": self.text_quality_score,
            "audio_pass": self.audio_pass,
            "duration_sec": self.duration_sec,
            "wer": self.wer,
            "alignment_pass": self.alignment_pass,
            "overall_score": self.overall_score,
            "bucket": self.bucket.value if self.bucket else None,
            "error_codes": self.error_codes,
            "processed_at": self.processed_at.isoformat() if self.processed_at else None,
        }


class BatchSummary(Base):
    """Aggregated statistics per batch for drift detection and reporting."""
    
    __tablename__ = "batch_summaries"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    batch_id = Column(String(100), unique=True, nullable=False, index=True)
    
    # Counts
    total_files = Column(Integer, default=0)
    accept_count = Column(Integer, default=0)
    accept_low_score_count = Column(Integer, default=0)
    quarantine_count = Column(Integer, default=0)
    reject_count = Column(Integer, default=0)
    
    # Rates
    accept_rate = Column(Float)
    reject_rate = Column(Float)
    
    # Score statistics
    avg_score = Column(Float)
    min_score = Column(Float)
    max_score = Column(Float)
    std_score = Column(Float)
    
    # WER statistics
    avg_wer = Column(Float)
    median_wer = Column(Float)
    p95_wer = Column(Float)
    
    # Error code frequencies
    error_code_counts = Column(JSON)  # {"TEXT_STYLE": 10, "AUDIO_CLIPPING": 5, ...}
    
    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    voice_breakdown = Column(JSON)  # {"voice_1": {"accept": 10, ...}, ...}
    
    def __repr__(self):
        return f"<BatchSummary(batch_id='{self.batch_id}', total={self.total_files}, accept_rate={self.accept_rate})>"


class DriftAlert(Base):
    """Alerts triggered when quality metrics drift from baseline."""
    
    __tablename__ = "drift_alerts"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    
    alert_type = Column(String(100), nullable=False)  # "reject_rate_spike", "wer_increase", etc.
    dimension = Column(String(100))  # "voice_id", "synthesis_config", etc.
    dimension_value = Column(String(255))  # Specific value that triggered alert
    
    baseline_value = Column(Float)
    current_value = Column(Float)
    threshold = Column(Float)
    
    severity = Column(String(50))  # "warning", "critical"
    message = Column(Text)
    
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    acknowledged = Column(Boolean, default=False)
    acknowledged_at = Column(DateTime)
    acknowledged_by = Column(String(100))
    resolution_notes = Column(Text)
    
    def __repr__(self):
        return f"<DriftAlert(type='{self.alert_type}', severity={self.severity})>"


def get_database_url() -> str:
    """Get database URL from environment or use default SQLite."""
    return os.environ.get(
        "QA_DATABASE_URL",
        "sqlite:///qa_results.db"
    )


def get_engine(database_url: Optional[str] = None):
    """Create SQLAlchemy engine."""
    url = database_url or get_database_url()
    
    if url.startswith("sqlite"):
        return create_engine(url, echo=False)
    else:
        return create_engine(
            url,
            echo=False,
            pool_size=5,
            max_overflow=10,
            pool_pre_ping=True,
        )


def get_session(engine=None) -> Session:
    """Create a new database session."""
    if engine is None:
        engine = get_engine()
    SessionLocal = sessionmaker(bind=engine)
    return SessionLocal()


def init_db(engine=None):
    """Initialize database tables."""
    if engine is None:
        engine = get_engine()
    Base.metadata.create_all(engine)
    return engine
