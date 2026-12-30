"""
FastAPI Serving Application for Cross-Environment Music Genre Recognition.
Provides high-performance, low-latency ONNX Runtime inference endpoints,
real-time cross-environment acoustic simulation, and a modular offline-capable Web UI.
"""

import base64
import ctypes
import json
import logging
import os
import time
from pathlib import Path
from typing import Optional

import psutil
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

if os.getenv("RENDER"):
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"

from app.acoustic_sim import (
    SUPPORTED_PROFILES,
    encode_wav_pcm16,
    simulate_domain_shift,
)
from app.service import AudioWindows, DEFAULT_CLASSES, MusicGenrePredictor

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

ALLOWED_AUDIO_EXTS = (
    ".wav", ".mp3", ".ogg", ".flac", ".m4a", ".webm", ".aac", ".opus", ".wma",
)
VALID_GENRES = set(DEFAULT_CLASSES)
MAX_SIM_FILE_BYTES = 15 * 1024 * 1024  # 15 MB guard for simulation endpoint

app = FastAPI(
    title="Cross-Environment Music Genre Recognition API (CoTMix)",
    description="Online low-latency ONNX inference engine optimized for Render free/starter instances.",
    version="2.3.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR), check_dir=False), name="static")

predictor = None
_STARTED_AT = time.time()
_PREDICTION_COUNT = 0


def serving_model_path():
    """Migrate the old Render dashboard default without overriding custom models."""
    path = os.getenv("MODEL_PATH", "")
    if (os.getenv("RENDER") == "true"
            and path == "models/checkpoints/music_cotmix_prod.onnx"
            and os.getenv("DEMO_WINDOWS") != "1"):
        return "models/checkpoints/efficientat.onnx"
    return path or None


def get_predictor() -> MusicGenrePredictor:
    global predictor
    if predictor is None:
        backbone = os.getenv("BACKBONE", "cnn").lower()
        env_conf = os.getenv("CONFIDENCE_THRESHOLD")
        env_unc = os.getenv("UNCERTAIN_THRESHOLD")
        path = serving_model_path()
        # Existing Render services may still have the old dashboard defaults.
        if (os.getenv("RENDER") == "true" and path in (None, "models/checkpoints/efficientat.onnx")
                and (env_conf, env_unc) in {("0.80", None), ("0.80", "0.60"), ("0.65", "0.45")}):
            env_conf = env_unc = None
        conf_thresh = float(env_conf) if env_conf else None
        unc_thresh = float(env_unc) if env_unc else None
        predictor = MusicGenrePredictor(
            checkpoint_path=path,
            backbone=backbone,
            confidence_threshold=conf_thresh,
            uncertain_threshold=unc_thresh,
        )
        if predictor.ort_session is None:
            predictor = None
            raise RuntimeError("No usable ONNX model. Check MODEL_PATH before serving predictions.")
        print(
            f"[API Startup] Loaded {predictor.model_version} with backbone "
            f"'{predictor.backbone_name}' on {predictor.device}."
        )
    return predictor


@app.on_event("startup")
def startup_event():
    get_predictor()


def _resolve_sample_path(genre: str):
    """Use the same packaged samples locally and in the deployed app."""
    g = (genre or "").lower().strip()
    if g not in VALID_GENRES:
        raise HTTPException(status_code=404, detail="Thể loại mẫu không tồn tại")

    demo_dir = os.path.join("data", "demo_samples")
    demo_name = f"{g}_demo.wav"
    if os.path.isdir(demo_dir) and demo_name in os.listdir(demo_dir):
        return os.path.join(demo_dir, demo_name), demo_name

    genre_dir = os.path.join("data", "audio", g)
    if os.path.isdir(genre_dir):
        files = sorted(f for f in os.listdir(genre_dir) if f.endswith(".wav"))
        if not files:
            raise HTTPException(status_code=404, detail="Không tìm thấy file mẫu")
        return os.path.join(genre_dir, files[0]), files[0]

    raise HTTPException(status_code=404, detail="Thể loại mẫu không tồn tại")


def _validate_upload_ext(filename: Optional[str]) -> str:
    clean_name = (filename or "audio.wav").strip()
    if not any(clean_name.lower().endswith(ext) for ext in ALLOWED_AUDIO_EXTS):
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng file không hỗ trợ. Vui lòng tải lên một trong: {ALLOWED_AUDIO_EXTS}",
        )
    return clean_name


@app.get("/health", tags=["Monitoring"])
def health_check():
    """Returns system operational metrics, RAM usage, and active backbone."""
    p = get_predictor()
    mem = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    return {
        "status": "ok",
        "model_version": p.model_version,
        "backbone": p.backbone_name,
        "device": str(p.device),
        "ram_usage_mb": round(mem, 1),
        "render_optimized": p.backbone_name != "pannscnn14",
        "classes": p.class_names,
    }


@app.get("/api/system-info", tags=["Monitoring"])
def system_info():
    """Returns detailed ONNX metadata, parity checks, thresholds, and live process telemetry."""
    p = get_predictor()
    mem = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    meta = p.model_meta or {}
    return {
        "status": "ok",
        "model_version": p.model_version,
        "backbone": p.backbone_name,
        "device": str(p.device),
        "ram_usage_mb": round(mem, 1),
        "ram_budget_mb": None if p.backbone_name == "pannscnn14" else 512.0,
        "onnx_size_mb": meta.get("onnx_size_mb"),
        "input_shape": meta.get("input_shape", [1, 1, p.n_mels, p.target_frames]),
        "frontend": meta.get(
            "frontend",
            {
                "sample_rate": p.target_sr,
                "n_fft": p.n_fft,
                "hop_length": p.hop_length,
                "n_mels": p.n_mels,
                "target_frames": p.target_frames,
                "norm_mode": p.norm_mode,
            },
        ),
        "parity": meta.get("parity"),
        "confidence_threshold": p.confidence_threshold,
        "max_windows": p.max_windows,
        "temperature": p.temperature,
        "aggregation": p.aggregation,
        "uncertain_threshold": p.uncertain_threshold,
        "classes": p.class_names,
        "profiles": list(SUPPORTED_PROFILES),
        "uptime_s": round(time.time() - _STARTED_AT, 1),
        "total_predictions": _PREDICTION_COUNT,
    }


# Return freed native FFT and ONNX buffers to the OS on Linux/glibc.
_trim = getattr(ctypes.CDLL(None), "malloc_trim", None) if os.name == "posix" else None


async def _prediction(source, metadata, include_spectrogram, stream_xai):
    global _PREDICTION_COUNT
    predictor = get_predictor()
    if not stream_xai:
        try:
            result = await run_in_threadpool(predictor.predict, source, None, include_spectrogram)
        finally:
            if _trim:
                await run_in_threadpool(_trim, 0)
        _PREDICTION_COUNT += 1
        return JSONResponse({**result, **metadata})

    stages = predictor.predict_stages(source)
    first = await run_in_threadpool(next, stages)
    _PREDICTION_COUNT += 1

    async def events():
        try:
            yield json.dumps(dict(stage="prediction", **first, **metadata)) + "\n"
            if "error" in first:
                return
            try:
                full = await run_in_threadpool(next, stages, None)
                payload = dict(stage="xai", explainability=full["explainability"],
                               spectrogram_preview=full["spectrogram_preview"],
                               total_ms=full["latency_ms"])
                line = json.dumps(payload, allow_nan=False)
            except Exception:
                logging.exception("XAI failed after prediction")
                line = json.dumps(dict(stage="xai_error"))
            yield line + "\n"
        finally:
            stages.close()
            if _trim:
                await run_in_threadpool(_trim, 0)

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"})


@app.post("/predict", tags=["Inference"])
async def predict_genre(
    file: UploadFile = File(...),
    include_spectrogram: bool = Query(False),
    stream_xai: bool = Query(False),
):
    """Return one JSON result or stream prediction then XAI as NDJSON."""
    clean_name = _validate_upload_ext(file.filename)
    try:
        if file.size is not None and file.size < 100:
            raise ValueError("Tệp âm thanh quá ngắn hoặc không có dữ liệu.")
        return await _prediction(file.file, {"filename": clean_name or "uploaded_audio.wav"},
                                 include_spectrogram, stream_xai)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi suy luận: {str(e)}")


@app.get("/samples/{genre}", tags=["Presets"])
def get_sample_audio(genre: str):
    """Streams a bundled audio sample for the requested genre."""
    sample_path, _ = _resolve_sample_path(genre)
    return FileResponse(sample_path, media_type="audio/wav", filename=f"{genre}_sample.wav")


@app.post("/sample-predict/{genre}", tags=["Presets"])
async def predict_sample_audio(
    genre: str,
    include_spectrogram: bool = Query(False),
    stream_xai: bool = Query(False),
):
    sample_path, fname = _resolve_sample_path(genre)
    metadata = dict(sample_genre=genre, filename=fname, audio_url=f"/samples/{genre.lower()}")
    return await _prediction(sample_path, metadata, include_spectrogram, stream_xai)


def _run_domain_simulation(
    p: MusicGenrePredictor,
    audio_source,
    source_name: str,
    profile: str,
    snr_db: Optional[float],
    seed: int,
) -> dict:
    """Decodes audio, runs acoustic simulation, predicts Clean vs Noisy, and returns A/B payload."""
    clean = p.windows(audio_source)
    simulations = [
        simulate_domain_shift(segment, sr=p.target_sr, profile=profile, snr_db=snr_db, seed=seed)
        for segment in clean.segments
    ]
    noisy = AudioWindows([segment for segment, _ in simulations], clean.starts, clean.duration)
    sim_meta = simulations[0][1]
    clean_res = p.predict(clean, include_spectrogram=True)
    noisy_res = p.predict(noisy, include_spectrogram=True)

    # Playback and spectral preview refer to the same window in both conditions.
    preview = len(clean.segments) // 2
    clean_wav = encode_wav_pcm16(clean.segments[preview], sr=p.target_sr)
    noisy_wav = encode_wav_pcm16(noisy.segments[preview], sr=p.target_sr)

    clean_genre = clean_res.get("predicted_genre")
    noisy_genre = noisy_res.get("predicted_genre")
    clean_conf = float(clean_res.get("confidence", 0.0))
    noisy_conf = float(noisy_res.get("confidence", 0.0))

    return {
        "source_name": source_name,
        "clean": clean_res,
        "noisy": noisy_res,
        "comparison": {
            "genre_preserved": bool(clean_genre and clean_genre == noisy_genre),
            "clean_genre": clean_genre,
            "noisy_genre": noisy_genre,
            "confidence_delta": round(noisy_conf - clean_conf, 4),
            "clean_status": clean_res.get("status"),
            "noisy_status": noisy_res.get("status"),
            **sim_meta,
        },
        "clean_audio_b64": base64.b64encode(clean_wav).decode("ascii"),
        "noisy_audio_b64": base64.b64encode(noisy_wav).decode("ascii"),
    }


@app.post("/api/simulate-domain", tags=["Cross-Environment Lab"])
async def simulate_domain_endpoint(
    profile: str = Form("cafe"),
    snr_db: Optional[float] = Form(None),
    seed: int = Form(42),
    genre: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    """Applies real environmental noise/reverb/mic shift and compares Clean vs Noisy predictions."""
    global _PREDICTION_COUNT
    p = get_predictor()

    clean_profile = (profile or "cafe").lower().strip()
    if clean_profile not in SUPPORTED_PROFILES:
        raise HTTPException(
            status_code=400,
            detail=f"Profile không hợp lệ. Chọn một trong: {SUPPORTED_PROFILES}",
        )

    audio_source = None
    source_name = ""

    if file is not None and file.filename:
        source_name = _validate_upload_ext(file.filename)
        audio_bytes = await file.read()
        if len(audio_bytes) < 100:
            raise HTTPException(status_code=400, detail="Tệp âm thanh quá ngắn hoặc không có dữ liệu.")
        if len(audio_bytes) > MAX_SIM_FILE_BYTES:
            raise HTTPException(status_code=413, detail="Tệp mô phỏng vượt quá giới hạn 15 MB.")
        audio_source = audio_bytes
    elif genre:
        sample_path, fname = _resolve_sample_path(genre)
        audio_source = sample_path
        source_name = fname
    else:
        raise HTTPException(
            status_code=400,
            detail="Vui lòng chọn một thể loại mẫu hoặc tải lên tệp âm thanh để mô phỏng.",
        )

    try:
        payload = await run_in_threadpool(
            _run_domain_simulation, p, audio_source, source_name, clean_profile, snr_db, seed
        )
        _PREDICTION_COUNT += 2
        return JSONResponse(content=payload)
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi mô phỏng xuyên môi trường: {str(e)}")


@app.get("/", response_class=HTMLResponse, tags=["Web UI"])
def serve_ui():
    """Serves the modular, offline-capable interactive music classification dashboard."""
    index_path = TEMPLATES_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=500, detail="Web UI template not found.")
    html = index_path.read_text(encoding="utf-8")
    for name in ("styles.css", "studio.css", "i18n.js", "app.js"):
        url = f"/static/{name}"
        revision = (STATIC_DIR / name).stat().st_mtime_ns
        html = html.replace(f'"{url}"', f'"{url}?v={revision}"')
    return HTMLResponse(content=html, headers={"Cache-Control": "no-store"})
