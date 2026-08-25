from __future__ import annotations

import uuid
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class GenderPrediction(str, Enum):
    MALE = "male"
    FEMALE = "female"
    UNKNOWN = "unknown"


class AgeBracket(str, Enum):
    AGE_18_30 = "18-30"
    AGE_31_45 = "31-45"
    AGE_46_60 = "46-60"
    AGE_60_PLUS = "60+"
    UNKNOWN = "unknown"


class AudioQuality(str, Enum):
    GOOD = "good"
    DEGRADED = "degraded"
    INSUFFICIENT = "insufficient"


class AttributeScore(BaseModel):
    prediction: str
    confidence: float = Field(ge=0.0, le=1.0)


class AnalyzeResponse(BaseModel):
    contact_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    gender: AttributeScore
    age_bracket: AttributeScore
    processing_ms: int
    audio_quality: AudioQuality


class StreamChunk(BaseModel):
    """Progressive prediction sent over WebSocket."""
    chunk_index: int
    gender: AttributeScore
    age_bracket: AttributeScore
    audio_quality: AudioQuality
    is_final: bool = False


class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool
