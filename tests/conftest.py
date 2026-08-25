import numpy as np
import pytest


@pytest.fixture
def sample_sine_wave():
    """Generate a simple sine wave at 150 Hz (male-range F0), 16 kHz, 3 seconds."""
    sr = 16000
    duration = 3.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # 150 Hz fundamental with harmonics to simulate speech-like signal
    audio = (
        0.5 * np.sin(2 * np.pi * 150 * t)
        + 0.3 * np.sin(2 * np.pi * 300 * t)
        + 0.1 * np.sin(2 * np.pi * 450 * t)
    ).astype(np.float32)
    return audio, sr


@pytest.fixture
def sample_high_pitch_wave():
    """Generate a sine wave at 220 Hz (female-range F0), 16 kHz, 3 seconds."""
    sr = 16000
    duration = 3.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    audio = (
        0.5 * np.sin(2 * np.pi * 220 * t)
        + 0.3 * np.sin(2 * np.pi * 440 * t)
        + 0.1 * np.sin(2 * np.pi * 660 * t)
    ).astype(np.float32)
    return audio, sr


@pytest.fixture
def silent_audio():
    """Near-silent audio."""
    sr = 16000
    audio = np.zeros(sr * 2, dtype=np.float32)
    return audio, sr


@pytest.fixture
def noisy_audio(sample_sine_wave):
    """Signal buried in noise."""
    audio, sr = sample_sine_wave
    noise = np.random.randn(len(audio)).astype(np.float32) * 0.5
    return (audio * 0.1 + noise).astype(np.float32), sr
