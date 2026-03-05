"""
Reporting and dashboard generation.

Aggregates QA metrics and generates reports for monitoring.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import yaml
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..utils.db import QAResult, BatchSummary, DriftAlert, BucketType


@dataclass
class QAMetrics:
    """Aggregated QA metrics."""
    total_files: int
    accept_count: int
    accept_low_score_count: int
    quarantine_count: int
    reject_count: int
    
    accept_rate: float
    reject_rate: float
    
    avg_score: float
    avg_wer: float
    
    error_code_counts: dict[str, int]
    
    by_voice: Optional[dict] = None
    by_config: Optional[dict] = None


class Dashboard:
    """
    Generates QA reports and monitors for drift.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize dashboard with configuration.
        
        Args:
            config_path: Path to thresholds.yaml (uses default if None)
        """
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config" / "thresholds.yaml"
        
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        self.drift_config = self.config.get("drift", {})
    
    def compute_metrics(
        self,
        session: Session,
        batch_id: Optional[str] = None,
        since: Optional[datetime] = None,
    ) -> QAMetrics:
        """
        Compute aggregated metrics from QA results.
        
        Args:
            session: Database session
            batch_id: Optional batch to filter by
            since: Optional datetime to filter results after
            
        Returns:
            QAMetrics with aggregated statistics
        """
        query = session.query(QAResult)
        
        if batch_id:
            query = query.filter(QAResult.batch_id == batch_id)
        if since:
            query = query.filter(QAResult.processed_at >= since)
        
        total = query.count()
        
        if total == 0:
            return QAMetrics(
                total_files=0,
                accept_count=0,
                accept_low_score_count=0,
                quarantine_count=0,
                reject_count=0,
                accept_rate=0.0,
                reject_rate=0.0,
                avg_score=0.0,
                avg_wer=0.0,
                error_code_counts={},
            )
        
        bucket_counts = dict(
            session.query(QAResult.bucket, func.count(QAResult.id))
            .filter(QAResult.batch_id == batch_id if batch_id else True)
            .filter(QAResult.processed_at >= since if since else True)
            .group_by(QAResult.bucket)
            .all()
        )
        
        accept_count = bucket_counts.get(BucketType.ACCEPT, 0)
        accept_low_count = bucket_counts.get(BucketType.ACCEPT_LOW_SCORE, 0)
        quarantine_count = bucket_counts.get(BucketType.QUARANTINE, 0)
        reject_count = bucket_counts.get(BucketType.REJECT, 0)
        
        avg_score = session.query(func.avg(QAResult.overall_score)).filter(
            QAResult.batch_id == batch_id if batch_id else True,
            QAResult.processed_at >= since if since else True,
        ).scalar() or 0.0
        
        avg_wer = session.query(func.avg(QAResult.wer)).filter(
            QAResult.batch_id == batch_id if batch_id else True,
            QAResult.processed_at >= since if since else True,
            QAResult.wer.isnot(None),
        ).scalar() or 0.0
        
        error_code_counts = self._count_error_codes(session, batch_id, since)
        
        return QAMetrics(
            total_files=total,
            accept_count=accept_count,
            accept_low_score_count=accept_low_count,
            quarantine_count=quarantine_count,
            reject_count=reject_count,
            accept_rate=(accept_count + accept_low_count) / total if total > 0 else 0.0,
            reject_rate=reject_count / total if total > 0 else 0.0,
            avg_score=float(avg_score),
            avg_wer=float(avg_wer),
            error_code_counts=error_code_counts,
        )
    
    def _count_error_codes(
        self,
        session: Session,
        batch_id: Optional[str],
        since: Optional[datetime],
    ) -> dict[str, int]:
        """Count occurrences of each error code."""
        query = session.query(QAResult.error_codes)
        
        if batch_id:
            query = query.filter(QAResult.batch_id == batch_id)
        if since:
            query = query.filter(QAResult.processed_at >= since)
        
        counts = {}
        for (error_codes,) in query.all():
            if error_codes:
                for code in error_codes:
                    counts[code] = counts.get(code, 0) + 1
        
        return dict(sorted(counts.items(), key=lambda x: -x[1]))
    
    def check_drift(
        self,
        session: Session,
        current_batch_id: str,
    ) -> list[DriftAlert]:
        """
        Check for quality drift compared to baseline.
        
        Args:
            session: Database session
            current_batch_id: Batch to check for drift
            
        Returns:
            List of DriftAlert objects for any detected drift
        """
        alerts = []
        
        baseline_hours = self.drift_config.get("baseline_window_hours", 24)
        baseline_since = datetime.utcnow() - timedelta(hours=baseline_hours)
        
        baseline_metrics = self.compute_metrics(session, since=baseline_since)
        current_metrics = self.compute_metrics(session, batch_id=current_batch_id)
        
        min_samples = self.drift_config.get("min_samples_for_alert", 100)
        if current_metrics.total_files < min_samples:
            return alerts
        
        threshold = self.drift_config.get("alert_threshold", 0.10)
        
        if baseline_metrics.reject_rate > 0:
            reject_increase = (current_metrics.reject_rate - baseline_metrics.reject_rate) / baseline_metrics.reject_rate
            if reject_increase > threshold:
                alert = DriftAlert(
                    alert_type="reject_rate_spike",
                    dimension="batch",
                    dimension_value=current_batch_id,
                    baseline_value=baseline_metrics.reject_rate,
                    current_value=current_metrics.reject_rate,
                    threshold=threshold,
                    severity="warning" if reject_increase < 0.25 else "critical",
                    message=f"Reject rate increased by {reject_increase:.1%} from baseline",
                )
                alerts.append(alert)
                session.add(alert)
        
        if baseline_metrics.avg_wer > 0:
            wer_increase = (current_metrics.avg_wer - baseline_metrics.avg_wer) / baseline_metrics.avg_wer
            if wer_increase > threshold:
                alert = DriftAlert(
                    alert_type="wer_increase",
                    dimension="batch",
                    dimension_value=current_batch_id,
                    baseline_value=baseline_metrics.avg_wer,
                    current_value=current_metrics.avg_wer,
                    threshold=threshold,
                    severity="warning" if wer_increase < 0.25 else "critical",
                    message=f"Average WER increased by {wer_increase:.1%} from baseline",
                )
                alerts.append(alert)
                session.add(alert)
        
        session.commit()
        return alerts
    
    def save_batch_summary(
        self,
        session: Session,
        batch_id: str,
    ) -> BatchSummary:
        """
        Compute and save summary statistics for a batch.
        
        Args:
            session: Database session
            batch_id: Batch to summarize
            
        Returns:
            BatchSummary object
        """
        import numpy as np
        
        metrics = self.compute_metrics(session, batch_id=batch_id)
        
        scores = [
            r.overall_score for r in
            session.query(QAResult.overall_score)
            .filter(QAResult.batch_id == batch_id)
            .all()
            if r.overall_score is not None
        ]
        
        wers = [
            r.wer for r in
            session.query(QAResult.wer)
            .filter(QAResult.batch_id == batch_id, QAResult.wer.isnot(None))
            .all()
        ]
        
        summary = BatchSummary(
            batch_id=batch_id,
            total_files=metrics.total_files,
            accept_count=metrics.accept_count,
            accept_low_score_count=metrics.accept_low_score_count,
            quarantine_count=metrics.quarantine_count,
            reject_count=metrics.reject_count,
            accept_rate=metrics.accept_rate,
            reject_rate=metrics.reject_rate,
            avg_score=metrics.avg_score,
            min_score=min(scores) if scores else None,
            max_score=max(scores) if scores else None,
            std_score=float(np.std(scores)) if scores else None,
            avg_wer=metrics.avg_wer,
            median_wer=float(np.median(wers)) if wers else None,
            p95_wer=float(np.percentile(wers, 95)) if wers else None,
            error_code_counts=metrics.error_code_counts,
        )
        
        existing = session.query(BatchSummary).filter(
            BatchSummary.batch_id == batch_id
        ).first()
        
        if existing:
            for key, value in summary.__dict__.items():
                if not key.startswith("_") and key != "id":
                    setattr(existing, key, value)
            summary = existing
        else:
            session.add(summary)
        
        session.commit()
        return summary
    
    def generate_report(
        self,
        session: Session,
        batch_id: Optional[str] = None,
        format: str = "text",
    ) -> str:
        """
        Generate a human-readable QA report.
        
        Args:
            session: Database session
            batch_id: Optional batch to report on
            format: Output format ("text", "html", "json")
            
        Returns:
            Report as string
        """
        metrics = self.compute_metrics(session, batch_id=batch_id)
        
        if format == "json":
            import json
            return json.dumps({
                "total_files": metrics.total_files,
                "accept_count": metrics.accept_count,
                "accept_low_score_count": metrics.accept_low_score_count,
                "quarantine_count": metrics.quarantine_count,
                "reject_count": metrics.reject_count,
                "accept_rate": metrics.accept_rate,
                "reject_rate": metrics.reject_rate,
                "avg_score": metrics.avg_score,
                "avg_wer": metrics.avg_wer,
                "error_code_counts": metrics.error_code_counts,
            }, indent=2)
        
        lines = [
            "=" * 60,
            "SYNTHETIC DATA QA REPORT",
            f"Batch: {batch_id or 'All batches'}",
            f"Generated: {datetime.utcnow().isoformat()}",
            "=" * 60,
            "",
            "SUMMARY",
            "-" * 40,
            f"Total files processed: {metrics.total_files:,}",
            "",
            "BUCKET DISTRIBUTION",
            f"  Accept:          {metrics.accept_count:,} ({metrics.accept_count/metrics.total_files*100:.1f}%)" if metrics.total_files else "  Accept:          0",
            f"  Accept (low):    {metrics.accept_low_score_count:,} ({metrics.accept_low_score_count/metrics.total_files*100:.1f}%)" if metrics.total_files else "  Accept (low):    0",
            f"  Quarantine:      {metrics.quarantine_count:,} ({metrics.quarantine_count/metrics.total_files*100:.1f}%)" if metrics.total_files else "  Quarantine:      0",
            f"  Reject:          {metrics.reject_count:,} ({metrics.reject_count/metrics.total_files*100:.1f}%)" if metrics.total_files else "  Reject:          0",
            "",
            "QUALITY METRICS",
            f"  Average score:   {metrics.avg_score:.3f}",
            f"  Average WER:     {metrics.avg_wer:.2%}",
            f"  Accept rate:     {metrics.accept_rate:.1%}",
            f"  Reject rate:     {metrics.reject_rate:.1%}",
            "",
        ]
        
        if metrics.error_code_counts:
            lines.append("TOP ERROR CODES")
            for code, count in list(metrics.error_code_counts.items())[:10]:
                pct = count / metrics.total_files * 100 if metrics.total_files else 0
                lines.append(f"  {code}: {count:,} ({pct:.1f}%)")
        
        lines.append("")
        lines.append("=" * 60)
        
        return "\n".join(lines)
