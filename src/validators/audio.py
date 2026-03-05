"""
Audio validation (Stage 1).

Fast signal-level checks on audio files without ASR.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import yaml


@dataclass
class AudioValidationResult:
    """Result of audio signal validation."""
    file_id: str
    audio_path: str
    
    duration_sec: float
    sample_rate: int
    peak_amplitude: float
    rms: float
    clipping_ratio: float
    speech_ratio: float
    leading_silence_sec: float
    trailing_silence_sec: float
    dc_offset: float
    
    audio_pass: bool
    error_codes: list[str] = field(default_factory=list)
    rejection_reasons: list[str] = field(default_factory=list)


class AudioValidator:
    """
    Validates audio files for signal quality issues.
    
    Stage 1 of the QA pipeline - runs after transcript validation,
    before ASR alignment.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize validator with thresholds.
        
        Args:
            config_path: Path to thresholds.yaml (uses default if None)
        """
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config" / "thresholds.yaml"
        
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        self.audio_config = self.config.get("audio", {})
    
    def validate(self, audio_path: str, file_id: str = "") -> AudioValidationResult:
        """
        Validate an audio file for signal quality.
        
        Args:
            audio_path: Path to audio file
            file_id: Identifier for the file
            
        Returns:
            AudioValidationResult with metrics and pass/fail
        """
        from ..utils.audio_utils import (
            load_audio,
            get_audio_info,
            compute_rms,
            compute_peak_amplitude,
            compute_clipping_ratio,
            compute_dc_offset,
            detect_silence_boundaries,
            compute_speech_ratio_vad,
        )
        
        error_codes = []
        rejection_reasons = []
        
        try:
            info = get_audio_info(audio_path)
        except FileNotFoundError:
            return AudioValidationResult(
                file_id=file_id,
                audio_path=audio_path,
                duration_sec=0,
                sample_rate=0,
                peak_amplitude=0,
                rms=0,
                clipping_ratio=0,
                speech_ratio=0,
                leading_silence_sec=0,
                trailing_silence_sec=0,
                dc_offset=0,
                audio_pass=False,
                error_codes=["SYSTEM_FILE_NOT_FOUND"],
                rejection_reasons=["Audio file not found"],
            )
        except Exception as e:
            return AudioValidationResult(
                file_id=file_id,
                audio_path=audio_path,
                duration_sec=0,
                sample_rate=0,
                peak_amplitude=0,
                rms=0,
                clipping_ratio=0,
                speech_ratio=0,
                leading_silence_sec=0,
                trailing_silence_sec=0,
                dc_offset=0,
                audio_pass=False,
                error_codes=["AUDIO_FORMAT_ERROR"],
                rejection_reasons=[f"Failed to read audio info: {e}"],
            )
        
        try:
            audio, sr = load_audio(audio_path, mono=True)
        except Exception as e:
            return AudioValidationResult(
                file_id=file_id,
                audio_path=audio_path,
                duration_sec=info.duration_sec,
                sample_rate=info.sample_rate,
                peak_amplitude=0,
                rms=0,
                clipping_ratio=0,
                speech_ratio=0,
                leading_silence_sec=0,
                trailing_silence_sec=0,
                dc_offset=0,
                audio_pass=False,
                error_codes=["AUDIO_FORMAT_ERROR"],
                rejection_reasons=[f"Failed to load audio: {e}"],
            )
        
        duration = info.duration_sec
        sample_rate = info.sample_rate
        peak = compute_peak_amplitude(audio)
        rms = compute_rms(audio)
        clipping = compute_clipping_ratio(audio, self.audio_config.get("clipping_threshold", 0.99))
        dc = compute_dc_offset(audio)
        
        try:
            leading_silence, trailing_silence = detect_silence_boundaries(audio, sr)
        except Exception:
            leading_silence, trailing_silence = 0.0, 0.0
        
        try:
            speech_ratio = compute_speech_ratio_vad(audio, sr)
        except Exception:
            speech_ratio = 1.0
        
        min_duration = self.audio_config.get("min_duration", 0.5)
        max_duration = self.audio_config.get("max_duration", 300.0)
        
        if duration < min_duration:
            error_codes.append("AUDIO_TOO_SHORT")
            rejection_reasons.append(f"Duration {duration:.2f}s < minimum {min_duration}s")
        
        if duration > max_duration:
            error_codes.append("AUDIO_TOO_LONG")
            rejection_reasons.append(f"Duration {duration:.2f}s > maximum {max_duration}s")
        
        max_clipping = self.audio_config.get("max_clipping_ratio", 0.01)
        if clipping > max_clipping:
            error_codes.append("AUDIO_CLIPPING")
            rejection_reasons.append(f"Clipping ratio {clipping:.4f} > maximum {max_clipping}")
        
        min_speech = self.audio_config.get("min_speech_ratio", 0.2)
        if speech_ratio < min_speech:
            error_codes.append("AUDIO_NO_SPEECH")
            rejection_reasons.append(f"Speech ratio {speech_ratio:.2f} < minimum {min_speech}")
        
        min_rms = self.audio_config.get("min_rms", 0.001)
        if rms < min_rms:
            error_codes.append("AUDIO_LOW_VOLUME")
            rejection_reasons.append(f"RMS {rms:.6f} < minimum {min_rms}")
        
        max_leading = self.audio_config.get("max_leading_silence", 2.0)
        max_trailing = self.audio_config.get("max_trailing_silence", 3.0)
        
        if leading_silence > max_leading:
            error_codes.append("AUDIO_EXCESSIVE_SILENCE")
            rejection_reasons.append(f"Leading silence {leading_silence:.2f}s > maximum {max_leading}s")
        
        if trailing_silence > max_trailing:
            error_codes.append("AUDIO_EXCESSIVE_SILENCE")
            rejection_reasons.append(f"Trailing silence {trailing_silence:.2f}s > maximum {max_trailing}s")
        
        max_dc = self.audio_config.get("max_dc_offset", 0.1)
        if abs(dc) > max_dc:
            error_codes.append("AUDIO_DC_OFFSET")
            rejection_reasons.append(f"DC offset {dc:.4f} > maximum {max_dc}")
        
        min_sr = self.audio_config.get("min_sample_rate", 8000)
        if sample_rate < min_sr:
            error_codes.append("AUDIO_SAMPLE_RATE")
            rejection_reasons.append(f"Sample rate {sample_rate} < minimum {min_sr}")
        
        critical_codes = {"AUDIO_TOO_SHORT", "AUDIO_CLIPPING", "AUDIO_NO_SPEECH", "AUDIO_FORMAT_ERROR"}
        audio_pass = not any(code in critical_codes for code in error_codes)
        
        return AudioValidationResult(
            file_id=file_id,
            audio_path=audio_path,
            duration_sec=duration,
            sample_rate=sample_rate,
            peak_amplitude=peak,
            rms=rms,
            clipping_ratio=clipping,
            speech_ratio=speech_ratio,
            leading_silence_sec=leading_silence,
            trailing_silence_sec=trailing_silence,
            dc_offset=dc,
            audio_pass=audio_pass,
            error_codes=error_codes,
            rejection_reasons=rejection_reasons,
        )
