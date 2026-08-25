#!/usr/bin/env python3
"""Evaluation harness against Mozilla Common Voice dataset.

Downloads a subset of Common Voice clips and evaluates the model's
gender and age predictions against the metadata labels.

Prerequisites:
    - The service must be running at http://localhost:8000
    - Install: pip install datasets pandas

Usage:
    python eval/run_eval.py                        # default 100 samples
    python eval/run_eval.py --samples 500          # more samples
    python eval/run_eval.py --language en           # specific language
"""

import argparse
import io
import json
import sys
import time
from collections import defaultdict

import requests
import soundfile as sf

try:
    from datasets import load_dataset
except ImportError:
    print("Install the datasets library: pip install datasets")
    sys.exit(1)


API_URL = "http://localhost:8000/analyze"

# Map Common Voice age labels to our brackets
CV_AGE_MAP = {
    "teens": "18-30",
    "twenties": "18-30",
    "thirties": "31-45",
    "fourties": "31-45",
    "fifties": "46-60",
    "sixties": "60+",
    "seventies": "60+",
    "eighties": "60+",
    "nineties": "60+",
}

CV_GENDER_MAP = {
    "male": "male",
    "female": "female",
    "other": "unknown",
}


def evaluate(samples: int, language: str):
    print(f"Loading Common Voice dataset (lang={language}, n={samples})...")
    ds = load_dataset(
        "mozilla-foundation/common_voice_17_0",
        language,
        split=f"test[:{samples}]",
        trust_remote_code=True,
    )

    results = {
        "gender": {"correct": 0, "total": 0, "confidences": []},
        "age": {"correct": 0, "total": 0, "confidences": []},
    }
    errors = 0
    latencies = []

    for i, row in enumerate(ds):
        audio_array = row["audio"]["array"]
        sr = row["audio"]["sampling_rate"]
        true_gender = CV_GENDER_MAP.get(row.get("gender", ""), None)
        true_age = CV_AGE_MAP.get(row.get("age", ""), None)

        # Convert to WAV bytes
        buf = io.BytesIO()
        sf.write(buf, audio_array, sr, format="WAV")
        wav_bytes = buf.getvalue()

        try:
            start = time.time()
            resp = requests.post(
                API_URL,
                files={"file": ("clip.wav", wav_bytes, "audio/wav")},
                timeout=10,
            )
            latency = (time.time() - start) * 1000
            latencies.append(latency)

            if resp.status_code != 200:
                errors += 1
                continue

            data = resp.json()

            if true_gender and true_gender != "unknown":
                results["gender"]["total"] += 1
                results["gender"]["confidences"].append(data["gender"]["confidence"])
                if data["gender"]["prediction"] == true_gender:
                    results["gender"]["correct"] += 1

            if true_age:
                results["age"]["total"] += 1
                results["age"]["confidences"].append(data["age_bracket"]["confidence"])
                if data["age_bracket"]["prediction"] == true_age:
                    results["age"]["correct"] += 1

        except Exception as e:
            errors += 1
            print(f"  Error on sample {i}: {e}")

        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{samples}...")

    # Print results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    for attr in ("gender", "age"):
        r = results[attr]
        if r["total"] > 0:
            accuracy = r["correct"] / r["total"] * 100
            avg_conf = sum(r["confidences"]) / len(r["confidences"])
            print(f"\n{attr.upper()}:")
            print(f"  Accuracy:           {accuracy:.1f}% ({r['correct']}/{r['total']})")
            print(f"  Avg confidence:     {avg_conf:.3f}")
            print(f"  Confidence spread:  {min(r['confidences']):.3f} - {max(r['confidences']):.3f}")
        else:
            print(f"\n{attr.upper()}: No labeled samples")

    if latencies:
        print(f"\nLATENCY:")
        print(f"  Mean:    {sum(latencies)/len(latencies):.0f} ms")
        print(f"  P50:     {sorted(latencies)[len(latencies)//2]:.0f} ms")
        print(f"  P95:     {sorted(latencies)[int(len(latencies)*0.95)]:.0f} ms")
        print(f"  Max:     {max(latencies):.0f} ms")

    print(f"\nErrors: {errors}/{samples}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Evaluate against Common Voice")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--language", type=str, default="en")
    args = parser.parse_args()
    evaluate(args.samples, args.language)


if __name__ == "__main__":
    main()
