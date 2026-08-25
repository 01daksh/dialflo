# DialFlo — Voice Attribute Inference Service

A backend microservice that accepts audio and returns estimated **gender**, **age bracket**, and **audio quality** for the caller — designed for logistics voice AI agents that need to personalize interactions without prior contact data.

## Quick Start

```bash
docker compose up --build
```

The service will be available at `http://localhost:8000`.

### Test it

```bash
# Generate a sample audio file
pip install numpy soundfile
python scripts/generate_sample.py

# Hit the endpoint
curl -X POST http://localhost:8000/analyze \
  -F "file=@samples/sample.wav"
```

### Run tests (locally)

```bash
pip install -r requirements.txt
pytest tests/ -v
```

## API

### `POST /analyze`

Upload an audio file (any format ffmpeg supports) and receive attribute predictions.

**Request:** multipart form upload with a `file` field.

**Response:**
```json
{
  "contact_id": "uuid",
  "gender": {"prediction": "male", "confidence": 0.87},
  "age_bracket": {"prediction": "31-45", "confidence": 0.63},
  "processing_ms": 142,
  "audio_quality": "good"
}
```

### `WebSocket /stream`

Real-time streaming analysis. Send binary audio chunks, receive progressive JSON predictions after each chunk. Send a text message `"END"` to finalize.

### `GET /health`

Returns `{"status": "ok", "model_loaded": true}`.

## Design Decisions

### Model Choice: SpeechBrain ECAPA-TDNN + Acoustic Features

**Why ECAPA-TDNN?** It's the current standard for speaker embedding extraction — pre-trained on VoxCeleb, produces compact 192-dimensional embeddings that encode speaker characteristics including vocal quality, pitch patterns, and spectral traits relevant to gender and age.

**Why not a dedicated age/gender classifier?** Pre-trained classifiers for age/gender on telephony-quality audio are scarce and often overfit to clean studio recordings. Instead, we use a hybrid approach:

- **Gender**: Primarily F0-based (fundamental frequency). Male voices typically 85–180 Hz, female 165–255 Hz. This is robust even on noisy telephony audio because F0 estimation handles noise better than spectral classifiers.
- **Age**: Multi-feature approach combining F0 variability, jitter (pitch perturbation), spectral centroid, spectral rolloff, and embedding features. These are well-documented acoustic correlates of vocal aging.

**Trade-off**: This heuristic approach is less accurate than a fine-tuned neural classifier trained on labeled age data, but it works without requiring a large labeled telephony dataset and is transparent/debuggable.

### Audio Pipeline

- **ffmpeg** for universal format decoding (handles G.711 mu-law/A-law, Opus, and other telephony codecs)
- **SNR estimation** via energy-based VAD to classify audio quality before inference runs
- Graceful degradation: insufficient-quality audio returns `"unknown"` rather than garbage predictions

### Privacy

- Audio bytes are never written to disk — all processing is in-memory
- Docker container uses `tmpfs` for `/tmp`
- Audio arrays are explicitly deleted after response is sent
- No logging of audio content — only metadata (durations, quality scores, predictions)

## Scaling to 1,000 Concurrent Calls

1. **Stateless service** — horizontal scaling via Kubernetes HPA behind a load balancer
2. **GPU batching** — move ECAPA-TDNN to GPU, batch multiple embedding extractions (the model supports batch inference)
3. **Model optimization** — export to ONNX Runtime or TorchScript for 2–3x inference speedup
4. **Separate compute pools** — audio decoding (CPU-bound, ffmpeg) on one pool, model inference (GPU-bound) on another
5. **Async pipeline** — use a message queue (Redis Streams) to decouple ingestion from inference if latency SLA allows
6. **Model serving** — NVIDIA Triton Inference Server for production-grade batching, model versioning, and GPU utilization

## Known Limitations

- **Age prediction accuracy**: The acoustic-feature heuristic approach has limited accuracy compared to supervised models trained on large labeled datasets. With more time, fine-tuning wav2vec2 or HuBERT on CommonVoice age labels would improve this.
- **Synthetic test audio**: The sample generator produces harmonic sine waves, not real speech. For proper testing, use real speech samples from Mozilla Common Voice.
- **Single worker**: The Dockerfile runs one uvicorn worker. For production, increase workers or use Gunicorn with uvicorn workers.
- **CPU-only inference**: Current setup uses CPU. GPU support would significantly reduce latency for the ECAPA-TDNN forward pass.

## Evaluation

Run the eval harness against Mozilla Common Voice:

```bash
pip install datasets pandas
python eval/run_eval.py --samples 100 --language en
```

This requires the service to be running and will print accuracy, confidence calibration, and latency metrics.

## Project Structure

```
dialflo/
├── app/
│   ├── main.py          # FastAPI app, /analyze and /stream endpoints
│   ├── audio.py          # ffmpeg preprocessing, SNR, quality assessment
│   ├── models.py         # ECAPA-TDNN embeddings, gender/age inference
│   └── schemas.py        # Pydantic models for request/response
├── tests/
│   ├── test_audio.py     # Unit tests for audio pipeline
│   └── test_api.py       # Integration tests for API endpoints
├── eval/
│   └── run_eval.py       # Evaluation harness (Common Voice)
├── scripts/
│   └── generate_sample.py # Generate synthetic test audio
├── Dockerfile
├── docker-compose.yml
└── README.md
```
