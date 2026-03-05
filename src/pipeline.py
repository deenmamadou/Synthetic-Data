"""
Main QA pipeline orchestrator.

Coordinates all validation stages and manages parallel processing.
"""

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

from rich.progress import Progress, TaskID

from .validators.transcript import TranscriptValidator, TranscriptValidationResult
from .validators.audio import AudioValidator, AudioValidationResult
from .validators.alignment import AlignmentValidator, AlignmentValidationResult
from .scoring.scorer import Scorer, ScoringResult
from .utils.db import QAResult, BucketType, get_session, init_db


@dataclass
class AudioTranscriptPair:
    """Input pair for QA processing."""
    audio_path: str
    transcript_path: str
    file_id: Optional[str] = None
    voice_id: Optional[str] = None
    synthesis_config: Optional[str] = None
    source_type: Optional[str] = None
    batch_id: Optional[str] = None
    
    def __post_init__(self):
        if self.file_id is None:
            content = f"{self.audio_path}:{self.transcript_path}"
            self.file_id = hashlib.md5(content.encode()).hexdigest()[:16]


@dataclass
class PipelineResult:
    """Result from processing a single pair."""
    file_id: str
    scoring_result: ScoringResult
    processing_time_ms: int
    stages_completed: list[str]


class Pipeline:
    """
    Main QA pipeline for processing audio-transcript pairs.
    
    Orchestrates:
    - Stage 0: Transcript validation (fast, parallel)
    - Stage 1: Audio validation (fast, parallel)
    - Stage 2: ASR alignment (slower, GPU-accelerated)
    
    With early termination: if Stage 0 or 1 fails, Stage 2 is skipped.
    """
    
    def __init__(
        self,
        config_dir: Optional[str] = None,
        use_alignment: bool = True,
        asr_model_size: str = "base",
        asr_device: str = "auto",
        max_workers: int = 4,
    ):
        """
        Initialize pipeline with validators.
        
        Args:
            config_dir: Directory containing config files
            use_alignment: Whether to run ASR alignment (Stage 2)
            asr_model_size: Whisper model size for ASR
            asr_device: Device for ASR inference
            max_workers: Maximum parallel workers
        """
        if config_dir is None:
            config_dir = Path(__file__).parent.parent / "config"
        
        style_rules_path = Path(config_dir) / "style_rules.yaml"
        thresholds_path = Path(config_dir) / "thresholds.yaml"
        
        self.transcript_validator = TranscriptValidator(str(style_rules_path))
        self.audio_validator = AudioValidator(str(thresholds_path))
        self.scorer = Scorer(str(thresholds_path))
        
        self.use_alignment = use_alignment
        self.asr_model_size = asr_model_size
        self.asr_device = asr_device
        self.max_workers = max_workers
        
        self._alignment_validator = None
    
    def _get_alignment_validator(self) -> AlignmentValidator:
        """Lazy-load alignment validator."""
        if self._alignment_validator is None:
            config_dir = Path(__file__).parent.parent / "config"
            self._alignment_validator = AlignmentValidator(
                config_path=str(config_dir / "thresholds.yaml"),
                model_size=self.asr_model_size,
                device=self.asr_device,
            )
        return self._alignment_validator
    
    def process_single(
        self,
        pair: AudioTranscriptPair,
        skip_alignment_on_failure: bool = True,
    ) -> PipelineResult:
        """
        Process a single audio-transcript pair through all stages.
        
        Args:
            pair: AudioTranscriptPair to process
            skip_alignment_on_failure: Skip Stage 2 if Stage 0/1 fails
            
        Returns:
            PipelineResult with all validation results
        """
        start_time = time.time()
        stages_completed = []
        
        try:
            with open(pair.transcript_path, "r", encoding="utf-8") as f:
                transcript_text = f.read().strip()
        except Exception as e:
            transcript_result = TranscriptValidationResult(
                file_id=pair.file_id,
                original_text="",
                normalized_text="",
                style_pass=False,
                text_quality_score=0.0,
                violations=[],
                error_codes=["SYSTEM_FILE_READ_ERROR"],
            )
            scoring_result = self.scorer.score(
                transcript_result=transcript_result,
                audio_result=None,
                alignment_result=None,
                use_alignment=False,
            )
            return PipelineResult(
                file_id=pair.file_id,
                scoring_result=scoring_result,
                processing_time_ms=int((time.time() - start_time) * 1000),
                stages_completed=stages_completed,
            )
        
        transcript_result = self.transcript_validator.validate(
            transcript_text,
            file_id=pair.file_id,
        )
        stages_completed.append("transcript")
        
        audio_result = self.audio_validator.validate(
            pair.audio_path,
            file_id=pair.file_id,
        )
        stages_completed.append("audio")
        
        alignment_result = None
        
        should_run_alignment = self.use_alignment
        if skip_alignment_on_failure:
            if not transcript_result.style_pass or not audio_result.audio_pass:
                should_run_alignment = False
        
        if should_run_alignment:
            alignment_validator = self._get_alignment_validator()
            alignment_result = alignment_validator.validate(
                pair.audio_path,
                transcript_text,
                file_id=pair.file_id,
            )
            stages_completed.append("alignment")
        
        scoring_result = self.scorer.score(
            transcript_result=transcript_result,
            audio_result=audio_result,
            alignment_result=alignment_result,
            use_alignment=self.use_alignment and alignment_result is not None,
        )
        
        processing_time_ms = int((time.time() - start_time) * 1000)
        
        return PipelineResult(
            file_id=pair.file_id,
            scoring_result=scoring_result,
            processing_time_ms=processing_time_ms,
            stages_completed=stages_completed,
        )
    
    def process_batch(
        self,
        pairs: list[AudioTranscriptPair],
        batch_id: Optional[str] = None,
        save_to_db: bool = True,
        show_progress: bool = True,
    ) -> list[PipelineResult]:
        """
        Process a batch of pairs with parallel execution.
        
        Args:
            pairs: List of AudioTranscriptPairs to process
            batch_id: Optional batch identifier
            save_to_db: Whether to save results to database
            show_progress: Whether to show progress bar
            
        Returns:
            List of PipelineResults
        """
        if batch_id is None:
            batch_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        
        for pair in pairs:
            if pair.batch_id is None:
                pair.batch_id = batch_id
        
        results = []
        
        if show_progress:
            with Progress() as progress:
                task = progress.add_task("Processing pairs...", total=len(pairs))
                
                with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                    futures = {
                        executor.submit(self.process_single, pair): pair
                        for pair in pairs
                    }
                    
                    for future in as_completed(futures):
                        pair = futures[future]
                        try:
                            result = future.result()
                            results.append(result)
                        except Exception as e:
                            scoring_result = ScoringResult(
                                file_id=pair.file_id,
                                overall_score=0.0,
                                bucket=BucketType.REJECT,
                                component_scores={},
                                all_error_codes=["SYSTEM_UNKNOWN"],
                                rejection_reasons=[str(e)],
                                transcript_result=None,
                                audio_result=None,
                                alignment_result=None,
                            )
                            results.append(PipelineResult(
                                file_id=pair.file_id,
                                scoring_result=scoring_result,
                                processing_time_ms=0,
                                stages_completed=[],
                            ))
                        
                        progress.update(task, advance=1)
        else:
            for pair in pairs:
                try:
                    result = self.process_single(pair)
                    results.append(result)
                except Exception as e:
                    scoring_result = ScoringResult(
                        file_id=pair.file_id,
                        overall_score=0.0,
                        bucket=BucketType.REJECT,
                        component_scores={},
                        all_error_codes=["SYSTEM_UNKNOWN"],
                        rejection_reasons=[str(e)],
                        transcript_result=None,
                        audio_result=None,
                        alignment_result=None,
                    )
                    results.append(PipelineResult(
                        file_id=pair.file_id,
                        scoring_result=scoring_result,
                        processing_time_ms=0,
                        stages_completed=[],
                    ))
        
        if save_to_db:
            self._save_results_to_db(results, pairs)
        
        return results
    
    def _save_results_to_db(
        self,
        results: list[PipelineResult],
        pairs: list[AudioTranscriptPair],
    ):
        """Save results to database."""
        engine = init_db()
        session = get_session(engine)
        
        pair_map = {p.file_id: p for p in pairs}
        
        try:
            for result in results:
                pair = pair_map.get(result.file_id)
                sr = result.scoring_result
                
                qa_result = QAResult(
                    file_id=result.file_id,
                    audio_path=pair.audio_path if pair else "",
                    transcript_path=pair.transcript_path if pair else "",
                    voice_id=pair.voice_id if pair else None,
                    synthesis_config=pair.synthesis_config if pair else None,
                    source_type=pair.source_type if pair else None,
                    batch_id=pair.batch_id if pair else None,
                    overall_score=sr.overall_score,
                    bucket=sr.bucket,
                    error_codes=sr.all_error_codes,
                    processing_time_ms=result.processing_time_ms,
                    pipeline_version="0.1.0",
                )
                
                if sr.transcript_result:
                    qa_result.transcript_text = sr.transcript_result.original_text
                    qa_result.normalized_text = sr.transcript_result.normalized_text
                    qa_result.style_pass = sr.transcript_result.style_pass
                    qa_result.text_quality_score = sr.transcript_result.text_quality_score
                    qa_result.transcript_violations = [
                        {"rule": v.rule, "message": v.message, "severity": v.severity}
                        for v in sr.transcript_result.violations
                    ]
                
                if sr.audio_result:
                    qa_result.duration_sec = sr.audio_result.duration_sec
                    qa_result.sample_rate = sr.audio_result.sample_rate
                    qa_result.peak_amplitude = sr.audio_result.peak_amplitude
                    qa_result.rms = sr.audio_result.rms
                    qa_result.clipping_ratio = sr.audio_result.clipping_ratio
                    qa_result.speech_ratio = sr.audio_result.speech_ratio
                    qa_result.leading_silence_sec = sr.audio_result.leading_silence_sec
                    qa_result.trailing_silence_sec = sr.audio_result.trailing_silence_sec
                    qa_result.audio_pass = sr.audio_result.audio_pass
                
                if sr.alignment_result:
                    qa_result.asr_hypothesis = sr.alignment_result.asr_hypothesis
                    qa_result.wer = sr.alignment_result.wer
                    qa_result.cer = sr.alignment_result.cer
                    qa_result.keyword_coverage = sr.alignment_result.keyword_coverage
                    qa_result.length_ratio = sr.alignment_result.length_ratio
                    qa_result.avg_confidence = sr.alignment_result.avg_confidence
                    qa_result.alignment_pass = sr.alignment_result.alignment_pass
                
                session.merge(qa_result)
            
            session.commit()
        finally:
            session.close()
    
    def process_directory(
        self,
        audio_dir: str,
        transcript_dir: Optional[str] = None,
        audio_extension: str = ".wav",
        transcript_extension: str = ".txt",
        batch_id: Optional[str] = None,
        **kwargs,
    ) -> list[PipelineResult]:
        """
        Process all pairs from directories.
        
        Assumes matching filenames (e.g., file1.wav <-> file1.txt).
        
        Args:
            audio_dir: Directory containing audio files
            transcript_dir: Directory containing transcripts (defaults to audio_dir)
            audio_extension: Audio file extension
            transcript_extension: Transcript file extension
            batch_id: Optional batch identifier
            **kwargs: Additional arguments for process_batch
            
        Returns:
            List of PipelineResults
        """
        audio_path = Path(audio_dir)
        transcript_path = Path(transcript_dir) if transcript_dir else audio_path
        
        pairs = []
        
        for audio_file in audio_path.glob(f"*{audio_extension}"):
            stem = audio_file.stem
            transcript_file = transcript_path / f"{stem}{transcript_extension}"
            
            if transcript_file.exists():
                pairs.append(AudioTranscriptPair(
                    audio_path=str(audio_file),
                    transcript_path=str(transcript_file),
                    batch_id=batch_id,
                ))
        
        if not pairs:
            raise ValueError(f"No matching pairs found in {audio_dir}")
        
        return self.process_batch(pairs, batch_id=batch_id, **kwargs)
