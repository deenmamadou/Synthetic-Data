"""
Audio loading and utility functions.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np


@dataclass
class AudioInfo:
    """Basic audio file information."""
    path: str
    duration_sec: float
    sample_rate: int
    channels: int
    samples: int
    format: str


def load_audio(
    path: Union[str, Path],
    target_sr: Optional[int] = None,
    mono: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Load audio file and optionally resample.
    
    Args:
        path: Path to audio file
        target_sr: Target sample rate (None = keep original)
        mono: Convert to mono if True
        
    Returns:
        Tuple of (audio_array, sample_rate)
        
    Raises:
        FileNotFoundError: If file doesn't exist
        RuntimeError: If file cannot be loaded
    """
    import soundfile as sf
    import librosa
    
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    
    try:
        audio, sr = sf.read(str(path))
    except Exception as e:
        raise RuntimeError(f"Failed to load audio file {path}: {e}")
    
    if len(audio.shape) > 1 and mono:
        audio = np.mean(audio, axis=1)
    
    if target_sr is not None and sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    
    return audio, sr


def get_audio_info(path: Union[str, Path]) -> AudioInfo:
    """
    Get basic information about an audio file without loading it fully.
    
    Args:
        path: Path to audio file
        
    Returns:
        AudioInfo dataclass with file metadata
    """
    import soundfile as sf
    
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    
    info = sf.info(str(path))
    
    return AudioInfo(
        path=str(path),
        duration_sec=info.duration,
        sample_rate=info.samplerate,
        channels=info.channels,
        samples=info.frames,
        format=info.format,
    )


def compute_rms(audio: np.ndarray) -> float:
    """Compute root mean square of audio signal."""
    return float(np.sqrt(np.mean(audio ** 2)))


def compute_peak_amplitude(audio: np.ndarray) -> float:
    """Compute peak amplitude of audio signal."""
    return float(np.max(np.abs(audio)))


def compute_clipping_ratio(
    audio: np.ndarray,
    threshold: float = 0.99,
) -> float:
    """
    Compute ratio of samples that are clipped.
    
    Args:
        audio: Audio signal array (assumed normalized to [-1, 1])
        threshold: Amplitude threshold for clipping detection
        
    Returns:
        Ratio of clipped samples (0.0 to 1.0)
    """
    clipped = np.sum(np.abs(audio) >= threshold)
    return float(clipped / len(audio)) if len(audio) > 0 else 0.0


def compute_dc_offset(audio: np.ndarray) -> float:
    """Compute DC offset (mean value) of audio signal."""
    return float(np.mean(audio))


def detect_silence_boundaries(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = -40.0,
    frame_length: int = 2048,
    hop_length: int = 512,
) -> Tuple[float, float]:
    """
    Detect leading and trailing silence duration.
    
    Args:
        audio: Audio signal array
        sr: Sample rate
        threshold_db: RMS threshold in dB for silence detection
        frame_length: Frame length for RMS computation
        hop_length: Hop length between frames
        
    Returns:
        Tuple of (leading_silence_sec, trailing_silence_sec)
    """
    import librosa
    
    rms = librosa.feature.rms(
        y=audio,
        frame_length=frame_length,
        hop_length=hop_length,
    )[0]
    
    rms_db = librosa.amplitude_to_db(rms, ref=np.max)
    
    is_speech = rms_db > threshold_db
    
    leading_frames = 0
    for val in is_speech:
        if val:
            break
        leading_frames += 1
    
    trailing_frames = 0
    for val in reversed(is_speech):
        if val:
            break
        trailing_frames += 1
    
    frame_duration = hop_length / sr
    leading_silence = leading_frames * frame_duration
    trailing_silence = trailing_frames * frame_duration
    
    return leading_silence, trailing_silence


def compute_speech_ratio_vad(
    audio: np.ndarray,
    sr: int,
    aggressiveness: int = 2,
) -> float:
    """
    Compute speech ratio using WebRTC VAD.
    
    Args:
        audio: Audio signal array
        sr: Sample rate (must be 8000, 16000, 32000, or 48000)
        aggressiveness: VAD aggressiveness (0-3, higher = more aggressive)
        
    Returns:
        Ratio of speech frames (0.0 to 1.0)
    """
    import webrtcvad
    
    valid_rates = [8000, 16000, 32000, 48000]
    if sr not in valid_rates:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        sr = 16000
    
    if audio.dtype != np.int16:
        audio_int16 = (audio * 32767).astype(np.int16)
    else:
        audio_int16 = audio
    
    vad = webrtcvad.Vad(aggressiveness)
    
    frame_duration_ms = 30
    frame_size = int(sr * frame_duration_ms / 1000)
    
    audio_bytes = audio_int16.tobytes()
    
    speech_frames = 0
    total_frames = 0
    
    for i in range(0, len(audio_int16) - frame_size, frame_size):
        frame = audio_bytes[i * 2:(i + frame_size) * 2]
        if len(frame) == frame_size * 2:
            try:
                is_speech = vad.is_speech(frame, sr)
                if is_speech:
                    speech_frames += 1
                total_frames += 1
            except Exception:
                pass
    
    return speech_frames / total_frames if total_frames > 0 else 0.0
