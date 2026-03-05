"""
Scoring and bucketing logic.

Combines metrics from all validation stages into a final score and bucket.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from ..validators.transcript import TranscriptValidationResult
from ..validators.audio import AudioValidationResult
from ..validators.alignment import AlignmentValidationResult
from ..utils.db import BucketType


@dataclass
class ScoringResult:
    """Final scoring result for an audio-transcript pair."""
    file_id: str
    
    overall_score: float
    bucket: BucketType
    
    component_scores: dict[str, float]
    all_error_codes: list[str]
    rejection_reasons: list[str]
    
    transcript_result: Optional[TranscriptValidationResult]
    audio_result: Optional[AudioValidationResult]
    alignment_result: Optional[AlignmentValidationResult]


class Scorer:
    """
    Combines validation results into final score and bucket assignment.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize scorer with thresholds.
        
        Args:
            config_path: Path to thresholds.yaml (uses default if None)
        """
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config" / "thresholds.yaml"
        
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        self.scoring_config = self.config.get("scoring", {})
        self.bucket_config = self.config.get("buckets", {})
    
    def score(
        self,
        transcript_result: Optional[TranscriptValidationResult],
        audio_result: Optional[AudioValidationResult],
        alignment_result: Optional[AlignmentValidationResult],
        use_alignment: bool = True,
    ) -> ScoringResult:
        """
        Compute final score and bucket from validation results.
        
        Args:
            transcript_result: Result from Stage 0
            audio_result: Result from Stage 1
            alignment_result: Result from Stage 2 (optional)
            use_alignment: Whether to include alignment in scoring
            
        Returns:
            ScoringResult with overall score and bucket
        """
        file_id = ""
        if transcript_result:
            file_id = transcript_result.file_id
        elif audio_result:
            file_id = audio_result.file_id
        elif alignment_result:
            file_id = alignment_result.file_id
        
        all_error_codes = []
        rejection_reasons = []
        
        if transcript_result:
            all_error_codes.extend(transcript_result.error_codes)
        if audio_result:
            all_error_codes.extend(audio_result.error_codes)
            rejection_reasons.extend(audio_result.rejection_reasons)
        if alignment_result:
            all_error_codes.extend(alignment_result.error_codes)
            rejection_reasons.extend(alignment_result.rejection_reasons)
        
        all_error_codes = list(set(all_error_codes))
        
        if use_alignment and alignment_result:
            weights = self.scoring_config.get("weights", {})
        else:
            weights = self.scoring_config.get("weights_no_alignment", {})
        
        component_scores = {}
        
        if transcript_result:
            component_scores["transcript_style"] = transcript_result.text_quality_score
        else:
            component_scores["transcript_style"] = 0.0
        
        if audio_result:
            component_scores["audio_health"] = self._compute_audio_score(audio_result)
        else:
            component_scores["audio_health"] = 0.0
        
        if alignment_result and use_alignment:
            component_scores["asr_agreement"] = self._compute_asr_score(alignment_result)
            component_scores["alignment_quality"] = component_scores["asr_agreement"]
        else:
            component_scores["asr_agreement"] = 0.0
            component_scores["alignment_quality"] = 0.0
        
        overall_score = 0.0
        for component, weight in weights.items():
            if component in component_scores:
                overall_score += weight * component_scores[component]
        
        bucket = self._determine_bucket(
            overall_score,
            alignment_result.wer if alignment_result else None,
            all_error_codes,
        )
        
        return ScoringResult(
            file_id=file_id,
            overall_score=overall_score,
            bucket=bucket,
            component_scores=component_scores,
            all_error_codes=all_error_codes,
            rejection_reasons=rejection_reasons,
            transcript_result=transcript_result,
            audio_result=audio_result,
            alignment_result=alignment_result,
        )
    
    def _compute_audio_score(self, result: AudioValidationResult) -> float:
        """Compute audio health score from metrics."""
        if not result.audio_pass:
            return 0.0
        
        score = 1.0
        
        if result.clipping_ratio > 0:
            score -= min(0.3, result.clipping_ratio * 10)
        
        if result.speech_ratio < 0.5:
            score -= (0.5 - result.speech_ratio) * 0.5
        
        silence_penalty = (result.leading_silence_sec + result.trailing_silence_sec) * 0.02
        score -= min(0.2, silence_penalty)
        
        return max(0.0, score)
    
    def _compute_asr_score(self, result: AlignmentValidationResult) -> float:
        """Compute ASR agreement score from WER."""
        wer = result.wer
        
        if wer <= 0.05:
            return 1.0
        elif wer <= 0.10:
            return 0.95 - (wer - 0.05) * 1.0
        elif wer <= 0.20:
            return 0.90 - (wer - 0.10) * 2.0
        elif wer <= 0.30:
            return 0.70 - (wer - 0.20) * 2.0
        elif wer <= 0.50:
            return 0.50 - (wer - 0.30) * 1.5
        else:
            return max(0.0, 0.20 - (wer - 0.50) * 0.4)
    
    def _determine_bucket(
        self,
        score: float,
        wer: Optional[float],
        error_codes: list[str],
    ) -> BucketType:
        """Determine bucket based on score, WER, and error codes."""
        critical_errors = {
            "AUDIO_CLIPPING",
            "AUDIO_TOO_SHORT",
            "AUDIO_NO_SPEECH",
            "AUDIO_FORMAT_ERROR",
            "PAIR_SEVERE_MISMATCH",
            "TEXT_ENCODING",
            "SYSTEM_FILE_NOT_FOUND",
        }
        
        if any(code in critical_errors for code in error_codes):
            return BucketType.REJECT
        
        accept_config = self.bucket_config.get("accept", {})
        accept_low_config = self.bucket_config.get("accept_low_score", {})
        quarantine_config = self.bucket_config.get("quarantine", {})
        
        accept_min_score = accept_config.get("min_score", 0.85)
        accept_max_wer = accept_config.get("max_wer", 0.10)
        
        accept_low_min_score = accept_low_config.get("min_score", 0.70)
        accept_low_max_wer = accept_low_config.get("max_wer", 0.20)
        
        quarantine_min_score = quarantine_config.get("min_score", 0.50)
        quarantine_max_wer = quarantine_config.get("max_wer", 0.30)
        
        wer_ok = wer is None or wer <= accept_max_wer
        if score >= accept_min_score and wer_ok:
            return BucketType.ACCEPT
        
        wer_ok = wer is None or wer <= accept_low_max_wer
        if score >= accept_low_min_score and wer_ok:
            return BucketType.ACCEPT_LOW_SCORE
        
        wer_ok = wer is None or wer <= quarantine_max_wer
        if score >= quarantine_min_score and wer_ok:
            return BucketType.QUARANTINE
        
        return BucketType.REJECT
