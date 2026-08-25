"""Integration tests for the API endpoints."""

import io

import numpy as np
import pytest
import soundfile as sf
from httpx import ASGITransport, AsyncClient

from app.main import app


def _make_wav_bytes(freq: float = 150.0, duration: float = 3.0, sr: int = 16000) -> bytes:
    """Generate a WAV file in memory."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    audio = (
        0.5 * np.sin(2 * np.pi * freq * t)
        + 0.3 * np.sin(2 * np.pi * freq * 2 * t)
        + 0.1 * np.sin(2 * np.pi * freq * 3 * t)
    ).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="FLOAT")
    return buf.getvalue()


@pytest.mark.asyncio
async def test_health_endpoint():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"


@pytest.mark.asyncio
async def test_analyze_returns_valid_response():
    wav_bytes = _make_wav_bytes(freq=150.0, duration=3.0)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/analyze",
            files={"file": ("test.wav", wav_bytes, "audio/wav")},
        )
        assert resp.status_code == 200
        data = resp.json()

        # Verify response schema
        assert "contact_id" in data
        assert "gender" in data
        assert "age_bracket" in data
        assert "processing_ms" in data
        assert "audio_quality" in data

        assert data["gender"]["prediction"] in ("male", "female", "unknown")
        assert 0.0 <= data["gender"]["confidence"] <= 1.0
        assert data["age_bracket"]["prediction"] in (
            "18-30", "31-45", "46-60", "60+", "unknown"
        )
        assert data["audio_quality"] in ("good", "degraded", "insufficient")


@pytest.mark.asyncio
async def test_analyze_rejects_empty_file():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/analyze",
            files={"file": ("empty.wav", b"", "audio/wav")},
        )
        assert resp.status_code == 400


@pytest.mark.asyncio
async def test_analyze_rejects_invalid_audio():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/analyze",
            files={"file": ("garbage.wav", b"not audio data", "audio/wav")},
        )
        assert resp.status_code == 422
