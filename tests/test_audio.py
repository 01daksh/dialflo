"""Tests for the audio preprocessing pipeline."""

import io

import numpy as np
import pytest
import soundfile as sf

from app.audio import assess_quality, decode_audio, estimate_snr, validate_duration
from app.schemas import AudioQuality


def _to_wav_bytes(audio: np.ndarray, sr: int) -> bytes:
    """Helper: convert numpy array to WAV bytes."""
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="FLOAT")
    return buf.getvalue()


class TestDecodeAudio:
    def test_decodes_wav(self, sample_sine_wave):
        audio, sr = sample_sine_wave
        wav_bytes = _to_wav_bytes(audio, sr)

        decoded, decoded_sr = decode_audio(wav_bytes)
        assert decoded_sr == 16000
        assert len(decoded) > 0
        assert decoded.dtype == np.float32

    def test_rejects_empty_bytes(self):
        with pytest.raises(ValueError):
            decode_audio(b"")

    def test_rejects_garbage(self):
        with pytest.raises(ValueError):
            decode_audio(b"this is not audio data at all")


class TestValidateDuration:
    def test_rejects_too_short(self):
        sr = 16000
        audio = np.zeros(int(0.1 * sr), dtype=np.float32)  # 0.1s
        with pytest.raises(ValueError, match="too short"):
            validate_duration(audio, sr)

    def test_truncates_long_audio(self):
        sr = 16000
        audio = np.zeros(int(60 * sr), dtype=np.float32)  # 60s
        result = validate_duration(audio, sr)
        assert len(result) == int(30 * sr)

    def test_passes_normal_audio(self, sample_sine_wave):
        audio, sr = sample_sine_wave
        result = validate_duration(audio, sr)
        assert len(result) == len(audio)


class TestEstimateSNR:
    def test_clean_signal_high_snr(self, sample_sine_wave):
        audio, sr = sample_sine_wave
        snr = estimate_snr(audio, sr)
        assert snr > 10.0

    def test_silent_audio_low_snr(self, silent_audio):
        audio, sr = silent_audio
        snr = estimate_snr(audio, sr)
        assert snr <= 10.0


class TestAssessQuality:
    def test_clean_audio_is_good(self, sample_sine_wave):
        audio, sr = sample_sine_wave
        assert assess_quality(audio, sr) == AudioQuality.GOOD

    def test_silent_audio_is_insufficient(self, silent_audio):
        audio, sr = silent_audio
        assert assess_quality(audio, sr) == AudioQuality.INSUFFICIENT

    def test_noisy_audio_is_degraded_or_insufficient(self, noisy_audio):
        audio, sr = noisy_audio
        quality = assess_quality(audio, sr)
        assert quality in (AudioQuality.DEGRADED, AudioQuality.INSUFFICIENT)
