"""Audio preprocessing pipeline.

Handles format conversion, resampling, and quality assessment.
All processing is done in-memory — no audio is written to disk.
"""

from __future__ import annotations

import io
import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import structlog

from app.schemas import AudioQuality

logger = structlog.get_logger()

TARGET_SR = 16000  # 16 kHz mono — standard for speech models
MIN_DURATION_S = 0.5
MAX_DURATION_S = 30.0

# SNR thresholds (dB) for quality classification
SNR_GOOD = 15.0
SNR_DEGRADED = 5.0


def decode_audio(raw_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode arbitrary audio bytes to a numpy array using ffmpeg.

    Handles WAV, MP3, OGG, FLAC, G.711 mu-law/A-law, Opus, and other
    formats that ffmpeg supports. Outputs 16 kHz mono float32 PCM.
    """
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-i", "pipe:0",
        "-ar", str(TARGET_SR),
        "-ac", "1",
        "-f", "wav",
        "-acodec", "pcm_f32le",
        "pipe:1",
    ]
    try:
        result = subprocess.run(
            cmd,
            input=raw_bytes,
            capture_output=True,
            timeout=10,
        )
    except subprocess.TimeoutExpired:
        raise ValueError("Audio decoding timed out — file may be too large or corrupt")

    if result.returncode != 0:
        stderr = result.stderr.decode(errors="replace")
        raise ValueError(f"ffmpeg failed to decode audio: {stderr}")

    wav_bytes = result.stdout
    if len(wav_bytes) < 44:
        raise ValueError("ffmpeg produced no audio output")

    audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    return audio, sr


def validate_duration(audio: np.ndarray, sr: int) -> np.ndarray:
    """Ensure audio is within acceptable duration bounds."""
    duration = len(audio) / sr
    if duration < MIN_DURATION_S:
        raise ValueError(
            f"Audio too short ({duration:.2f}s). Minimum is {MIN_DURATION_S}s."
        )
    if duration > MAX_DURATION_S:
        logger.warning("audio_truncated", original_duration=duration, max_duration=MAX_DURATION_S)
        audio = audio[: int(MAX_DURATION_S * sr)]
    return audio


def estimate_snr(audio: np.ndarray, sr: int) -> float:
    """Estimate signal-to-noise ratio using energy-based VAD.

    Splits the signal into frames, treats high-energy frames as speech
    and low-energy frames as noise, then computes SNR in dB.
    """
    frame_length = int(0.025 * sr)  # 25 ms frames
    hop_length = int(0.010 * sr)    # 10 ms hop

    # Frame energies
    frames = librosa.util.frame(audio, frame_length=frame_length, hop_length=hop_length)
    energies = np.sum(frames ** 2, axis=0)

    if len(energies) == 0:
        return 0.0

    # Simple energy-based split: top 70% = speech, bottom 30% = noise
    threshold = np.percentile(energies, 30)
    speech_energy = energies[energies > threshold]
    noise_energy = energies[energies <= threshold]

    if len(noise_energy) == 0 or np.mean(noise_energy) == 0:
        return 40.0  # Essentially clean signal

    snr = 10 * np.log10(np.mean(speech_energy) / np.mean(noise_energy))
    return float(snr)


def assess_quality(audio: np.ndarray, sr: int) -> AudioQuality:
    """Classify audio quality based on SNR and signal properties."""
    rms = np.sqrt(np.mean(audio ** 2))

    # Near-silent audio
    if rms < 0.001:
        return AudioQuality.INSUFFICIENT

    snr = estimate_snr(audio, sr)
    logger.debug("audio_quality_metrics", snr_db=round(snr, 2), rms=round(float(rms), 5))

    if snr >= SNR_GOOD:
        return AudioQuality.GOOD
    elif snr >= SNR_DEGRADED:
        return AudioQuality.DEGRADED
    else:
        return AudioQuality.INSUFFICIENT


def preprocess(raw_bytes: bytes) -> tuple[np.ndarray, int, AudioQuality]:
    """Full preprocessing pipeline: decode → validate → assess quality.

    Returns (audio_array, sample_rate, quality).
    Audio is never persisted to disk.
    """
    audio, sr = decode_audio(raw_bytes)
    audio = validate_duration(audio, sr)
    quality = assess_quality(audio, sr)
    return audio, sr, quality
