"""Run from the repository root: python -m scripts.evaluate_demo --out <new directory>."""
import argparse
import csv
import hashlib
import json
import multiprocessing
import os
import platform
import socket
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import psutil
import requests

MANIFEST = Path("data/MusicGenre/manifest.csv")
REAL = Path("data/real_test")
RENDER = "https://music-cotmix-ai.onrender.com"
SIM = {name: {"profile": name, "snr_db": 8, "seed": 42} for name in ("cafe", "street")}


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def serve(pipe, stop):
    import uvicorn
    from app.main import app, get_predictor

    model = get_predictor()
    if model.ort_session is None:
        raise RuntimeError("Refusing to benchmark the random fallback")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        pipe.send((sock.getsockname()[1], model.checkpoint_path, model.clip_len))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        import threading

        def shutdown():
            stop.wait()
            server.should_exit = True

        threading.Thread(target=shutdown, daemon=True).start()
        server.run(sockets=[sock])


@contextmanager
def local_server(meta):
    reader, writer = multiprocessing.Pipe(duplex=False)
    stop = multiprocessing.Event()
    process = multiprocessing.Process(target=serve, args=(writer, stop))
    process.start()
    writer.close()
    try:
        if not reader.poll(120):
            raise TimeoutError("Local server did not start")
        port, checkpoint, meta["clip_samples"] = reader.recv()
        paths = [Path(checkpoint), Path(checkpoint).with_suffix(".meta.json"), MANIFEST,
                 Path("app/main.py"), Path("app/service.py"), Path("app/acoustic_sim.py"),
                 Path("scripts/evaluate_demo.py"), Path("render.yaml")]
        meta["sha256"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        meta["threads"] = int(os.getenv("ORT_THREADS", "2"))
        yield f"http://127.0.0.1:{port}", psutil.Process(process.pid)
    finally:
        reader.close()
        stop.set()
        process.join(10)
        if process.is_alive():
            process.terminate()
            process.join()


def jobs(classes, mode, issues):
    from app.main import ALLOWED_AUDIO_EXTS, _resolve_sample_path

    with MANIFEST.open(encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    split = {r["md5"]: r["split"] for r in records if r["split"] != "duplicate"}
    seen = set()
    if mode == "val":
        for r in records:
            if r["split"] != "val":
                continue
            path = Path("data/audio") / r["rel_path"]
            if r["genre"] not in classes or classes[int(r["label"])] != r["genre"]:
                raise ValueError(f"Incorrect class order for {path}")
            if not path.is_file():
                issues.append(f"Missing: {path}")
                continue
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            if digest != r["md5"] or digest in seen or split[digest] != "val":
                raise ValueError(f"Unexpected contents or duplicate: {path}")
            seen.add(digest)
            yield "val", r["genre"], r["track_id"], path, "val"
            for profile in SIM:
                yield profile, r["genre"], r["track_id"], path, "val"
        for genre in classes:
            for group, path in [("preset", Path(_resolve_sample_path(genre)[0])),
                                ("packaged", Path("data/demo_samples") / f"{genre}_demo.wav")]:
                digest = hashlib.md5(path.read_bytes()).hexdigest()
                yield group, genre, path.stem, path, split.get(digest, "unknown")
    for group in ("files", "mic"):
        root = REAL / group
        count = 0
        for path in sorted(root.glob("**/*")):
            if not path.is_file():
                continue
            genre = path.parent.name
            if path.parent.parent != root or genre not in classes or path.suffix.lower() not in ALLOWED_AUDIO_EXTS:
                issues.append(f"Invalid genre, path or format: {path}")
                continue
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            if digest in split or digest in seen:
                issues.append(f"Duplicate: {path}")
                continue
            seen.add(digest)
            count += 1
            yield group, genre, path.stem, path, "external"
        if not count:
            issues.append(f"No eligible inputs: {root}")


def collect(session, url, job, classes):
    group, genre, track, path, split = job
    row = dict(group=group, genre=genre, track=track, split=split)
    params = {}
    if group in ("preset", "render_preset"):
        endpoint = f"/sample-predict/{genre}?include_spectrogram=true"
    else:
        endpoint = "/predict?include_spectrogram=true"
        if group in SIM:
            endpoint = "/api/simulate-domain"
            params["data"] = SIM[group]
    if path:
        data = path.read_bytes()
        row["sha256"] = hashlib.sha256(data).hexdigest()
        if group != "preset":
            params["files"] = {"file": (path.name, data)}
    start = time.perf_counter()
    try:
        res = session.post(url + endpoint, timeout=100, allow_redirects=False, **params)
        row["ms"] = round((time.perf_counter() - start) * 1000, 2)
        if res.status_code >= 400:
            raise ValueError(f"HTTP {res.status_code}: {res.text[:300]}")
        payload = res.json()
        if group in SIM:
            row["lab_clean"] = payload["clean"]["predicted_genre"].lower()
            payload = payload["noisy"]
        if payload.get("error"):
            raise ValueError(payload["error"])
        pred = payload["predicted_genre"].lower()
        if pred not in classes:
            raise ValueError("Unexpected prediction")
        row.update(pred=pred, confidence=payload["confidence"], status=payload["status"],
                   model=payload["model_version"], top3=payload["top_predictions"],
                   filename=payload.get("filename"))
    except (requests.RequestException, ValueError, KeyError) as exc:
        row["error"] = str(exc)
    return row


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(mode=args.mode, utc=datetime.now(timezone.utc).isoformat(), sim=SIM,
                git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                python=sys.version, platform=platform.platform(), cpu=platform.processor(),
                packages={pkg: version(pkg) for pkg in
                          ("numpy", "scipy", "librosa", "onnxruntime", "fastapi", "uvicorn", "soundfile")},
                issues=[])
    remote = args.mode == "render-presets"
    target = nullcontext((RENDER, None)) if remote else local_server(meta)
    start = time.perf_counter()
    with target as (url, proc), requests.Session() as session:
        if not remote:
            session.trust_env = False
        health = session.get(url + "/health", timeout=120)
        health.raise_for_status()
        meta["ready_ms"] = round((time.perf_counter() - start) * 1000, 2)
        meta["health"] = health.json()
        info = session.get(url + "/api/system-info", timeout=60)
        info.raise_for_status()
        meta["system"] = info.json()
        classes = meta["health"]["classes"]
        if remote:
            tasks = (("render_preset", g, g, None, "unverified") for g in classes)
        else:
            tasks = jobs(classes, args.mode, meta["issues"])
            # Warm up lazy DSP imports separately, with a synthetic tone (no dataset labels).
            import numpy as np
            from app.acoustic_sim import encode_wav_pcm16
            tone = encode_wav_pcm16(0.1 * np.sin(np.arange(131072) * 0.17), 16000)
            warm = session.post(url + "/predict?include_spectrogram=true",
                                files={"file": ("warm.wav", tone)}, timeout=120)
            warm.raise_for_status()
            if "predicted_genre" not in warm.json():
                raise RuntimeError("Model warmup failed")
            meta["warmup_ms"] = warm.elapsed.total_seconds() * 1000
        save(out / "run.json", meta)
        with (out / "predictions.jsonl").open("w", encoding="utf-8") as f:
            for i, job in enumerate(tasks, 1):
                row = collect(session, url, job, classes)
                if proc:
                    mem = proc.memory_info()
                    row["rss_mb"] = round(mem.rss / 2**20, 2)
                    meta["peak_mb"] = max(meta.get("peak_mb", 0),
                                          round(getattr(mem, "peak_wset", mem.rss) / 2**20, 2))
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                if i % 50 == 0 or "error" in row or remote:
                    print(i, row.get("pred", "error (see predictions.jsonl)"), flush=True)
        meta["completed"] = True
        save(out / "run.json", meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["val", "real", "render-presets"], default="val")
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
