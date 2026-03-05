"""
Sampling strategies for human review.

Implements stratified and active sampling to select representative
samples for manual QA validation.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import random

import yaml
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..utils.db import QAResult, BucketType


@dataclass
class SampleSet:
    """A set of samples selected for human review."""
    samples: list[QAResult]
    strategy: str
    bucket_counts: dict[str, int]
    total_count: int


class Sampler:
    """
    Selects samples for human review using various strategies.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize sampler with configuration.
        
        Args:
            config_path: Path to thresholds.yaml (uses default if None)
        """
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config" / "thresholds.yaml"
        
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        self.sampling_config = self.config.get("sampling", {})
    
    def stratified_sample(
        self,
        session: Session,
        batch_id: Optional[str] = None,
        samples_per_bucket: Optional[dict[str, int]] = None,
    ) -> SampleSet:
        """
        Select stratified samples across buckets.
        
        Args:
            session: Database session
            batch_id: Optional batch to sample from
            samples_per_bucket: Override default samples per bucket
            
        Returns:
            SampleSet with selected samples
        """
        if samples_per_bucket is None:
            samples_per_bucket = self.sampling_config.get("samples_per_bucket", {
                "accept": 5,
                "accept_low_score": 10,
                "quarantine": 20,
                "reject": 5,
            })
        
        samples = []
        bucket_counts = {}
        
        for bucket_name, count in samples_per_bucket.items():
            try:
                bucket_type = BucketType(bucket_name)
            except ValueError:
                continue
            
            query = session.query(QAResult).filter(
                QAResult.bucket == bucket_type,
                QAResult.sampled_for_review == False,
            )
            
            if batch_id:
                query = query.filter(QAResult.batch_id == batch_id)
            
            available = query.all()
            
            selected = random.sample(available, min(count, len(available)))
            
            for sample in selected:
                sample.sampled_for_review = True
            
            samples.extend(selected)
            bucket_counts[bucket_name] = len(selected)
        
        session.commit()
        
        return SampleSet(
            samples=samples,
            strategy="stratified",
            bucket_counts=bucket_counts,
            total_count=len(samples),
        )
    
    def active_sample(
        self,
        session: Session,
        count: int = 20,
        batch_id: Optional[str] = None,
    ) -> SampleSet:
        """
        Select samples near decision boundaries (active learning).
        
        Prioritizes samples with scores close to bucket thresholds.
        
        Args:
            session: Database session
            count: Number of samples to select
            batch_id: Optional batch to sample from
            
        Returns:
            SampleSet with selected samples
        """
        margin = self.sampling_config.get("active_sampling", {}).get("threshold_margin", 0.05)
        
        bucket_config = self.config.get("buckets", {})
        thresholds = [
            bucket_config.get("accept", {}).get("min_score", 0.85),
            bucket_config.get("accept_low_score", {}).get("min_score", 0.70),
            bucket_config.get("quarantine", {}).get("min_score", 0.50),
        ]
        
        samples = []
        
        for threshold in thresholds:
            lower = threshold - margin
            upper = threshold + margin
            
            query = session.query(QAResult).filter(
                QAResult.overall_score >= lower,
                QAResult.overall_score <= upper,
                QAResult.sampled_for_review == False,
            )
            
            if batch_id:
                query = query.filter(QAResult.batch_id == batch_id)
            
            near_threshold = query.limit(count // len(thresholds)).all()
            samples.extend(near_threshold)
        
        for sample in samples:
            sample.sampled_for_review = True
        
        session.commit()
        
        bucket_counts = {}
        for sample in samples:
            bucket_name = sample.bucket.value if sample.bucket else "unknown"
            bucket_counts[bucket_name] = bucket_counts.get(bucket_name, 0) + 1
        
        return SampleSet(
            samples=samples,
            strategy="active",
            bucket_counts=bucket_counts,
            total_count=len(samples),
        )
    
    def stratified_by_dimension(
        self,
        session: Session,
        dimension: str,
        samples_per_value: int = 5,
        batch_id: Optional[str] = None,
    ) -> SampleSet:
        """
        Sample stratified by a specific dimension (voice_id, synthesis_config, etc.).
        
        Args:
            session: Database session
            dimension: Column name to stratify by
            samples_per_value: Samples per unique value
            batch_id: Optional batch to sample from
            
        Returns:
            SampleSet with selected samples
        """
        column = getattr(QAResult, dimension, None)
        if column is None:
            raise ValueError(f"Unknown dimension: {dimension}")
        
        query = session.query(column).distinct()
        if batch_id:
            query = query.filter(QAResult.batch_id == batch_id)
        
        unique_values = [row[0] for row in query.all() if row[0] is not None]
        
        samples = []
        
        for value in unique_values:
            query = session.query(QAResult).filter(
                column == value,
                QAResult.sampled_for_review == False,
            )
            
            if batch_id:
                query = query.filter(QAResult.batch_id == batch_id)
            
            available = query.all()
            selected = random.sample(available, min(samples_per_value, len(available)))
            
            for sample in selected:
                sample.sampled_for_review = True
            
            samples.extend(selected)
        
        session.commit()
        
        bucket_counts = {}
        for sample in samples:
            bucket_name = sample.bucket.value if sample.bucket else "unknown"
            bucket_counts[bucket_name] = bucket_counts.get(bucket_name, 0) + 1
        
        return SampleSet(
            samples=samples,
            strategy=f"stratified_by_{dimension}",
            bucket_counts=bucket_counts,
            total_count=len(samples),
        )
    
    def export_for_review(
        self,
        sample_set: SampleSet,
        output_dir: str,
        include_audio: bool = True,
    ) -> str:
        """
        Export samples to a directory for human review.
        
        Args:
            sample_set: SampleSet to export
            output_dir: Directory to export to
            include_audio: Whether to copy audio files
            
        Returns:
            Path to manifest file
        """
        import json
        import shutil
        from datetime import datetime
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        manifest = {
            "created_at": datetime.utcnow().isoformat(),
            "strategy": sample_set.strategy,
            "total_count": sample_set.total_count,
            "bucket_counts": sample_set.bucket_counts,
            "samples": [],
        }
        
        for i, sample in enumerate(sample_set.samples):
            sample_info = {
                "index": i,
                "file_id": sample.file_id,
                "bucket": sample.bucket.value if sample.bucket else None,
                "overall_score": sample.overall_score,
                "wer": sample.wer,
                "transcript": sample.transcript_text,
                "error_codes": sample.error_codes,
            }
            
            if include_audio and sample.audio_path:
                audio_src = Path(sample.audio_path)
                if audio_src.exists():
                    audio_dst = output_path / f"{i:04d}_{audio_src.name}"
                    shutil.copy(audio_src, audio_dst)
                    sample_info["audio_file"] = audio_dst.name
            
            manifest["samples"].append(sample_info)
        
        manifest_path = output_path / "manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        
        return str(manifest_path)
