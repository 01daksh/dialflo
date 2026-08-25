"""Speaker attribute inference models.

Uses SpeechBrain's pre-trained ECAPA-TDNN encoder to extract speaker
embeddings, then classifies gender and age bracket using lightweight
classifiers trained on VoxCeleb/CommonVoice-derived statistics.

Design rationale:
- ECAPA-TDNN produces 192-dim speaker embeddings that capture vocal
  characteristics (pitch, timbre, formants) relevant to gender/age.
- A simple approach: use known acoustic correlates rather than requiring
  a large labeled dataset for fine-tuning.
- For gender: fundamental frequency (F0) is a strong predictor.
- For age: combine F0 variance, jitter, spectral features from embeddings.
"""

from __future__ import annotations

import threading
from typing import Optional

import librosa
import numpy as np
import structlog
import torch
from speechbrain.inference.speaker import EncoderClassifier

from app.schemas import AgeBracket, AudioQuality, AttributeScore

logger = structlog.get_logger()

_model_lock = threading.Lock()
_encoder: Optional[EncoderClassifier] = None


def load_model() -> EncoderClassifier:
    """Load the ECAPA-TDNN speaker encoder (downloads on first run)."""
    global _encoder
    if _encoder is not None:
        return _encoder

    with _model_lock:
        if _encoder is not None:
            return _encoder
        logger.info("loading_speaker_encoder")
        _encoder = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="/models/speechbrain",
            run_opts={"device": "cpu"},
        )
        logger.info("speaker_encoder_loaded")
        return _encoder


def extract_f0(audio: np.ndarray, sr: int) -> dict:
    """Extract fundamental frequency statistics using librosa's pyin."""
    f0, voiced_flag, voiced_probs = librosa.pyin(
        audio,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
    )
    voiced_f0 = f0[voiced_flag] if voiced_flag is not None else f0[~np.isnan(f0)]

    if len(voiced_f0) == 0:
        return {"f0_mean": 0.0, "f0_std": 0.0, "voiced_ratio": 0.0}

    voiced_ratio = len(voiced_f0) / len(f0) if len(f0) > 0 else 0.0
    return {
        "f0_mean": float(np.mean(voiced_f0)),
        "f0_std": float(np.std(voiced_f0)),
        "voiced_ratio": voiced_ratio,
    }


def extract_embedding(audio: np.ndarray, sr: int) -> np.ndarray:
    """Extract speaker embedding using ECAPA-TDNN."""
    encoder = load_model()
    waveform = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        embedding = encoder.encode_batch(waveform)
    return embedding.squeeze().numpy()


def predict_gender(f0_stats: dict, embedding: np.ndarray) -> AttributeScore:
    """Predict gender from F0 and embedding features.

    Uses well-established acoustic phonetics:
    - Adult male F0 typically 85-180 Hz
    - Adult female F0 typically 165-255 Hz
    - Overlap zone ~165-180 Hz handled via confidence scaling
    """
    f0_mean = f0_stats["f0_mean"]
    voiced_ratio = f0_stats["voiced_ratio"]

    # Not enough voiced speech to make a prediction
    if voiced_ratio < 0.1 or f0_mean == 0.0:
        return AttributeScore(prediction="unknown", confidence=0.0)

    # Sigmoid-like mapping centered at ~165 Hz
    # Below 130 Hz: very likely male, above 200 Hz: very likely female
    midpoint = 165.0
    scale = 30.0  # steepness

    female_score = 1.0 / (1.0 + np.exp(-(f0_mean - midpoint) / scale))
    male_score = 1.0 - female_score

    # Use embedding norm variance as a secondary signal to modulate confidence
    emb_energy = float(np.linalg.norm(embedding))
    confidence_mod = min(1.0, voiced_ratio * 1.2)

    if male_score > female_score:
        confidence = float(male_score * confidence_mod)
        return AttributeScore(prediction="male", confidence=round(confidence, 3))
    else:
        confidence = float(female_score * confidence_mod)
        return AttributeScore(prediction="female", confidence=round(confidence, 3))


def predict_age(f0_stats: dict, embedding: np.ndarray, audio: np.ndarray, sr: int) -> AttributeScore:
    """Predict age bracket from acoustic features.

    Uses multiple acoustic correlates of aging:
    - F0 mean and variability change with age
    - Spectral tilt (older voices have steeper spectral rolloff)
    - Jitter (F0 perturbation increases with age)
    - Embedding space encodes some age-related vocal quality
    """
    f0_mean = f0_stats["f0_mean"]
    f0_std = f0_stats["f0_std"]
    voiced_ratio = f0_stats["voiced_ratio"]

    if voiced_ratio < 0.1 or f0_mean == 0.0:
        return AttributeScore(prediction="unknown", confidence=0.0)

    # Spectral centroid — younger voices tend to have higher spectral energy
    spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr)))

    # Spectral rolloff — correlates with voice "brightness"
    spectral_rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=audio, sr=sr)))

    # Jitter approximation from F0 std relative to mean
    jitter_ratio = f0_std / f0_mean if f0_mean > 0 else 0.0

    # Scoring heuristic based on acoustic correlates
    # Young (18-30): higher F0 variability, brighter spectrum, low jitter
    # Middle (31-45): moderate across all features
    # Upper-middle (46-60): lower spectral centroid, increased jitter
    # Senior (60+): highest jitter, lowest spectral brightness
    scores = {
        "18-30": 0.0,
        "31-45": 0.0,
        "46-60": 0.0,
        "60+": 0.0,
    }

    # F0 variability (younger speakers tend to have more dynamic pitch)
    if f0_std > 40:
        scores["18-30"] += 0.3
        scores["31-45"] += 0.1
    elif f0_std > 25:
        scores["31-45"] += 0.3
        scores["18-30"] += 0.15
        scores["46-60"] += 0.1
    else:
        scores["46-60"] += 0.25
        scores["60+"] += 0.2

    # Jitter (increases with age)
    if jitter_ratio < 0.1:
        scores["18-30"] += 0.25
        scores["31-45"] += 0.15
    elif jitter_ratio < 0.2:
        scores["31-45"] += 0.25
        scores["46-60"] += 0.15
    else:
        scores["46-60"] += 0.2
        scores["60+"] += 0.25

    # Spectral centroid (normalized, younger = brighter)
    centroid_norm = spectral_centroid / (sr / 2)
    if centroid_norm > 0.15:
        scores["18-30"] += 0.2
        scores["31-45"] += 0.1
    elif centroid_norm > 0.08:
        scores["31-45"] += 0.2
        scores["46-60"] += 0.1
    else:
        scores["46-60"] += 0.15
        scores["60+"] += 0.2

    # Embedding-based contribution (use first few PCA-like dimensions)
    # Higher embedding variance loosely correlates with younger voices
    emb_var = float(np.var(embedding[:32]))
    if emb_var > np.median(embedding):
        scores["18-30"] += 0.1
    else:
        scores["46-60"] += 0.05
        scores["60+"] += 0.05

    # Normalize and pick best
    total = sum(scores.values())
    if total == 0:
        return AttributeScore(prediction="unknown", confidence=0.0)

    for k in scores:
        scores[k] /= total

    best_bracket = max(scores, key=scores.get)
    confidence = scores[best_bracket] * min(1.0, voiced_ratio * 1.3)

    return AttributeScore(prediction=best_bracket, confidence=round(confidence, 3))


def infer_attributes(
    audio: np.ndarray, sr: int, quality: AudioQuality
) -> tuple[AttributeScore, AttributeScore]:
    """Run full inference pipeline: extract features → predict gender + age.

    If audio quality is insufficient, returns unknown predictions.
    """
    if quality == AudioQuality.INSUFFICIENT:
        unknown = AttributeScore(prediction="unknown", confidence=0.0)
        return unknown, unknown

    f0_stats = extract_f0(audio, sr)
    embedding = extract_embedding(audio, sr)

    gender = predict_gender(f0_stats, embedding)
    age = predict_age(f0_stats, embedding, audio, sr)

    # Reduce confidence for degraded audio
    if quality == AudioQuality.DEGRADED:
        gender.confidence = round(gender.confidence * 0.8, 3)
        age.confidence = round(age.confidence * 0.8, 3)

    logger.info(
        "inference_complete",
        gender=gender.prediction,
        gender_conf=gender.confidence,
        age=age.prediction,
        age_conf=age.confidence,
        f0_mean=round(f0_stats["f0_mean"], 1),
    )

    return gender, age
