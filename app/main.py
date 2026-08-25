"""DialFlo — Voice attribute inference service.

Accepts audio via HTTP POST or WebSocket and returns estimated
gender, age bracket, and audio quality with confidence scores.

Privacy: No audio is persisted. All processing happens in-memory.
Audio bytes are discarded after the response is sent.
"""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

import numpy as np
import structlog
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from app.audio import preprocess
from app.models import infer_attributes, load_model
from app.schemas import (
    AnalyzeResponse,
    AttributeScore,
    AudioQuality,
    HealthResponse,
    StreamChunk,
)

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ],
)
logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load models at startup so the first request isn't slow."""
    logger.info("startup", msg="Loading models...")
    load_model()
    logger.info("startup", msg="Models ready.")
    yield
    logger.info("shutdown", msg="Service stopping.")


app = FastAPI(
    title="DialFlo",
    description="Voice attribute inference for logistics call agents",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health():
    from app.models import _encoder

    return HealthResponse(status="ok", model_loaded=_encoder is not None)


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(file: UploadFile = File(...)):
    """Analyze an audio file and return speaker attribute predictions.

    Accepts any audio format supported by ffmpeg (WAV, MP3, OGG, FLAC,
    G.711 mu-law/A-law, Opus, etc.).
    """
    request_id = str(uuid.uuid4())
    start = time.perf_counter()

    logger.info("analyze_start", request_id=request_id, filename=file.filename)

    try:
        raw_bytes = await file.read()
        if not raw_bytes:
            return JSONResponse(
                status_code=400,
                content={"error": "Empty audio file"},
            )

        audio, sr, quality = preprocess(raw_bytes)
        gender, age = infer_attributes(audio, sr, quality)

        elapsed_ms = int((time.perf_counter() - start) * 1000)

        response = AnalyzeResponse(
            contact_id=request_id,
            gender=gender,
            age_bracket=age,
            processing_ms=elapsed_ms,
            audio_quality=quality,
        )

        logger.info(
            "analyze_complete",
            request_id=request_id,
            processing_ms=elapsed_ms,
            quality=quality.value,
        )

        # Explicitly delete audio bytes — treat as PII
        del raw_bytes, audio

        return response

    except ValueError as e:
        logger.warning("analyze_error", request_id=request_id, error=str(e))
        return JSONResponse(status_code=422, content={"error": str(e)})
    except Exception as e:
        logger.error("analyze_unexpected_error", request_id=request_id, error=str(e))
        return JSONResponse(status_code=500, content={"error": "Internal server error"})


@app.websocket("/stream")
async def stream(ws: WebSocket):
    """WebSocket endpoint for real-time streaming analysis.

    Protocol:
    1. Client connects and sends binary audio chunks.
    2. After each chunk, the server sends back a StreamChunk JSON
       with progressive predictions.
    3. Client sends a text message "END" to signal the final chunk.
    4. Server sends a final StreamChunk with is_final=True and closes.
    """
    await ws.accept()
    session_id = str(uuid.uuid4())
    logger.info("stream_start", session_id=session_id)

    accumulated_audio: list[np.ndarray] = []
    chunk_index = 0

    try:
        while True:
            message = await ws.receive()

            # Check for text control messages
            if "text" in message:
                if message["text"].strip().upper() == "END":
                    break
                continue

            if "bytes" not in message:
                continue

            raw_bytes = message["bytes"]
            try:
                audio, sr, quality = preprocess(raw_bytes)
                accumulated_audio.append(audio)

                # Run inference on accumulated audio for progressive refinement
                full_audio = np.concatenate(accumulated_audio)
                gender, age = infer_attributes(full_audio, sr, quality)

                chunk = StreamChunk(
                    chunk_index=chunk_index,
                    gender=gender,
                    age_bracket=age,
                    audio_quality=quality,
                    is_final=False,
                )
                await ws.send_json(chunk.model_dump())
                chunk_index += 1

            except ValueError as e:
                await ws.send_json({"error": str(e), "chunk_index": chunk_index})
                chunk_index += 1

        # Send final prediction on all accumulated audio
        if accumulated_audio:
            full_audio = np.concatenate(accumulated_audio)
            quality = AudioQuality.GOOD  # Re-assess on full signal
            from app.audio import assess_quality

            quality = assess_quality(full_audio, sr)
            gender, age = infer_attributes(full_audio, sr, quality)

            final = StreamChunk(
                chunk_index=chunk_index,
                gender=gender,
                age_bracket=age,
                audio_quality=quality,
                is_final=True,
            )
            await ws.send_json(final.model_dump())

        logger.info("stream_complete", session_id=session_id, total_chunks=chunk_index)

    except WebSocketDisconnect:
        logger.info("stream_disconnected", session_id=session_id)
    except Exception as e:
        logger.error("stream_error", session_id=session_id, error=str(e))
        try:
            await ws.close(code=1011, reason="Internal error")
        except Exception:
            pass
    finally:
        # PII cleanup
        del accumulated_audio
