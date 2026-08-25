#!/usr/bin/env python3
"""Generate a sample WAV file for smoke testing.

Creates a synthetic speech-like signal with harmonics at a given
fundamental frequency. Not real speech, but enough to exercise the
full pipeline.

Usage:
    python scripts/generate_sample.py              # default 150 Hz, 5s
    python scripts/generate_sample.py --f0 220     # female-range
    python scripts/generate_sample.py --f0 120 --duration 10
"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def generate(f0: float, duration: float, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Fundamental + 4 harmonics with decreasing amplitude
    audio = np.zeros_like(t)
    for i, amp in enumerate([0.5, 0.3, 0.15, 0.08, 0.04], start=1):
        audio += amp * np.sin(2 * np.pi * f0 * i * t)

    # Add slight amplitude modulation to simulate syllabic rhythm
    mod = 0.7 + 0.3 * np.sin(2 * np.pi * 4 * t)
    audio *= mod

    # Normalize
    audio = audio / np.max(np.abs(audio)) * 0.9
    return audio.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Generate sample audio for testing")
    parser.add_argument("--f0", type=float, default=150.0, help="Fundamental frequency in Hz")
    parser.add_argument("--duration", type=float, default=5.0, help="Duration in seconds")
    parser.add_argument("--output", type=str, default="samples/sample.wav", help="Output path")
    args = parser.parse_args()

    audio = generate(args.f0, args.duration)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), audio, 16000)
    print(f"Written {args.duration}s sample at {args.f0} Hz → {out_path}")


if __name__ == "__main__":
    main()
