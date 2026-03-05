"""
Alignment validation (Stage 2).

ASR-based verification that audio matches transcript.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class AlignmentValidationResult:
    """Result of ASR alignment validation."""
    file_id: str
    
    reference_text: str
    asr_hypothesis: str
    
    wer: float
    cer: float
    keyword_coverage: float
    length_ratio: float
    avg_confidence: Optional[float]
    
    alignment_pass: bool
    bucket_suggestion: str  # "accept", "quarantine", "reject"
    error_codes: list[str] = field(default_factory=list)
    rejection_reasons: list[str] = field(default_factory=list)


class AlignmentValidator:
    """
    Validates audio-transcript alignment using ASR.
    
    Stage 2 of the QA pipeline - runs after audio validation passes.
    This is the most valuable check for synthetic data.
    """
    
    def __init__(
        self,
        config_path: Optional[str] = None,
        model_size: str = "base",
        device: str = "auto",
    ):
        """
        Initialize validator with ASR model.
        
        Args:
            config_path: Path to thresholds.yaml (uses default if None)
            model_size: Whisper model size ("tiny", "base", "small", "medium", "large")
            device: Device for inference ("auto", "cpu", "cuda")
        """
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config" / "thresholds.yaml"
        
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        self.asr_config = self.config.get("asr", {})
        self.model_size = model_size
        self.device = device
        self._model = None
    
    def _load_model(self):
        """Lazy-load the ASR model."""
        if self._model is None:
            from faster_whisper import WhisperModel
            
            device = self.device
            if device == "auto":
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            
            compute_type = "float16" if device == "cuda" else "int8"
            
            self._model = WhisperModel(
                self.model_size,
                device=device,
                compute_type=compute_type,
            )
        
        return self._model
    
    def validate(
        self,
        audio_path: str,
        reference_text: str,
        file_id: str = "",
        keywords: Optional[list[str]] = None,
    ) -> AlignmentValidationResult:
        """
        Validate that audio matches the reference transcript.
        
        Args:
            audio_path: Path to audio file
            reference_text: Expected transcript
            file_id: Identifier for the file
            keywords: Optional list of important words to check coverage
            
        Returns:
            AlignmentValidationResult with WER and other metrics
        """
        from jiwer import wer as compute_wer, cer as compute_cer
        from ..utils.text_normalizer import TextNormalizer
        
        error_codes = []
        rejection_reasons = []
        
        try:
            model = self._load_model()
            segments, info = model.transcribe(audio_path, beam_size=5)
            hypothesis = " ".join(segment.text for segment in segments).strip()
        except Exception as e:
            return AlignmentValidationResult(
                file_id=file_id,
                reference_text=reference_text,
                asr_hypothesis="",
                wer=1.0,
                cer=1.0,
                keyword_coverage=0.0,
                length_ratio=0.0,
                avg_confidence=None,
                alignment_pass=False,
                bucket_suggestion="reject",
                error_codes=["SYSTEM_ASR_ERROR"],
                rejection_reasons=[f"ASR failed: {e}"],
            )
        
        normalizer = TextNormalizer(
            lowercase=True,
            remove_punctuation=True,
            normalize_whitespace=True,
        )
        
        ref_normalized = normalizer.normalize(reference_text)
        hyp_normalized = normalizer.normalize(hypothesis)
        
        if not ref_normalized:
            return AlignmentValidationResult(
                file_id=file_id,
                reference_text=reference_text,
                asr_hypothesis=hypothesis,
                wer=1.0,
                cer=1.0,
                keyword_coverage=0.0,
                length_ratio=0.0,
                avg_confidence=None,
                alignment_pass=False,
                bucket_suggestion="reject",
                error_codes=["TEXT_LENGTH_VIOLATION"],
                rejection_reasons=["Reference text is empty after normalization"],
            )
        
        try:
            wer_score = compute_wer(ref_normalized, hyp_normalized)
            cer_score = compute_cer(ref_normalized, hyp_normalized)
        except Exception:
            wer_score = 1.0
            cer_score = 1.0
        
        ref_len = len(ref_normalized.split())
        hyp_len = len(hyp_normalized.split())
        length_ratio = hyp_len / ref_len if ref_len > 0 else 0.0
        
        if keywords:
            keyword_set = set(w.lower() for w in keywords)
        else:
            ref_words = ref_normalized.split()
            keyword_set = set(w for w in ref_words if len(w) > 4)
        
        if keyword_set:
            hyp_words = set(hyp_normalized.split())
            matched = len(keyword_set & hyp_words)
            keyword_coverage = matched / len(keyword_set)
        else:
            keyword_coverage = 1.0
        
        avg_confidence = None
        
        wer_accept = self.asr_config.get("wer_accept", 0.10)
        wer_quarantine = self.asr_config.get("wer_quarantine", 0.30)
        min_length_ratio = self.asr_config.get("min_length_ratio", 0.7)
        max_length_ratio = self.asr_config.get("max_length_ratio", 1.3)
        min_keyword_coverage = self.asr_config.get("min_keyword_coverage", 0.8)
        
        if wer_score > 0.50:
            error_codes.append("PAIR_SEVERE_MISMATCH")
            rejection_reasons.append(f"WER {wer_score:.2%} indicates severe mismatch")
            bucket = "reject"
        elif wer_score > wer_quarantine:
            error_codes.append("PAIR_MISMATCH")
            rejection_reasons.append(f"WER {wer_score:.2%} > quarantine threshold {wer_quarantine:.0%}")
            bucket = "reject"
        elif wer_score > wer_accept:
            error_codes.append("PAIR_MISMATCH")
            rejection_reasons.append(f"WER {wer_score:.2%} > accept threshold {wer_accept:.0%}")
            bucket = "quarantine"
        else:
            bucket = "accept"
        
        if length_ratio < min_length_ratio:
            error_codes.append("PAIR_LENGTH_MISMATCH")
            rejection_reasons.append(f"Length ratio {length_ratio:.2f} < minimum {min_length_ratio}")
            if bucket == "accept":
                bucket = "quarantine"
        
        if length_ratio > max_length_ratio:
            error_codes.append("PAIR_LENGTH_MISMATCH")
            rejection_reasons.append(f"Length ratio {length_ratio:.2f} > maximum {max_length_ratio}")
            if bucket == "accept":
                bucket = "quarantine"
        
        if keyword_coverage < min_keyword_coverage:
            error_codes.append("PAIR_MISSING_WORDS")
            rejection_reasons.append(f"Keyword coverage {keyword_coverage:.2%} < minimum {min_keyword_coverage:.0%}")
            if bucket == "accept":
                bucket = "quarantine"
        
        alignment_pass = bucket != "reject"
        
        return AlignmentValidationResult(
            file_id=file_id,
            reference_text=reference_text,
            asr_hypothesis=hypothesis,
            wer=wer_score,
            cer=cer_score,
            keyword_coverage=keyword_coverage,
            length_ratio=length_ratio,
            avg_confidence=avg_confidence,
            alignment_pass=alignment_pass,
            bucket_suggestion=bucket,
            error_codes=error_codes,
            rejection_reasons=rejection_reasons,
        )
