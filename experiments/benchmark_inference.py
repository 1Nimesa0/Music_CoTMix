"""
Isolated Subprocess Inference Benchmark (E9):
Measures true CPU latency (p50, p95, p99), peak RSS RAM (MB), parameter count,
and checkpoint size for all 6 audio backbones + DinoV3, plus ONNX Runtime if exported.
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import psutil

ALL_BACKBONES = [
    "AudioCNN",
    "CRNN",
    "ShortChunkResNet",
    "EfficientAT",
    "PANNsCNN14",
    "ASTBackbone",
    "DinoV3",
]


def bench_single_pytorch(backbone_name: str, n_warmup: int = 5, n_runs: int = 25):
    import torch
    from configs.data_model_configs import MusicGenre
    from models.models import classifier, get_backbone_class

    torch.set_num_threads(4)
    cfg = MusicGenre()
    cfg.pretrained = False
    fe = get_backbone_class(backbone_name)(cfg).eval()
    cls = classifier(cfg, feature_dim=fe.feature_dim).eval()
    n_params = sum(p.numel() for p in fe.parameters()) + sum(p.numel() for p in cls.parameters())

    dummy_wav = torch.randn(1, 131072, dtype=torch.float32)
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = cls(fe(dummy_wav))

        latencies_ms = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = cls(fe(dummy_wav))
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    ram_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    arr = np.array(latencies_ms)
    res = {
        "backbone": backbone_name,
        "runtime": "pytorch_cpu",
        "num_params": n_params,
        "est_fp32_mb": round(n_params * 4 / (1024 * 1024), 2),
        "cpu_p50_ms": round(float(np.percentile(arr, 50)), 2),
        "cpu_p95_ms": round(float(np.percentile(arr, 95)), 2),
        "cpu_p99_ms": round(float(np.percentile(arr, 99)), 2),
        "cpu_mean_ms": round(float(np.mean(arr)), 2),
        "cpu_ram_mb": round(float(ram_mb), 1),
    }
    print("BENCH_RESULT:" + json.dumps(res))


def bench_onnx(onnx_path: str, meta_path: str, n_warmup: int = 5, n_runs: int = 50):
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = [1 if (isinstance(d, str) or d is None) else int(d) for d in inp.shape]
    dummy = np.random.randn(*shape).astype(np.float32)

    for _ in range(n_warmup):
        _ = sess.run(None, {inp.name: dummy})

    latencies_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = sess.run(None, {inp.name: dummy})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    ram_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    arr = np.array(latencies_ms)
    res = {
        "backbone": os.path.basename(onnx_path),
        "runtime": "onnxruntime_cpu",
        "onnx_size_mb": round(os.path.getsize(onnx_path) / (1024 * 1024), 2),
        "cpu_p50_ms": round(float(np.percentile(arr, 50)), 2),
        "cpu_p95_ms": round(float(np.percentile(arr, 95)), 2),
        "cpu_p99_ms": round(float(np.percentile(arr, 99)), 2),
        "cpu_mean_ms": round(float(np.mean(arr)), 2),
        "cpu_ram_mb": round(float(ram_mb), 1),
    }
    print("BENCH_RESULT:" + json.dumps(res))


def run_all(out_path: str = "docs/report/evidence/E9/inference_benchmark.json", onnx_path: str = None):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    results = {}
    for b in ALL_BACKBONES:
        proc = subprocess.run(
            [sys.executable, __file__, "--single", b],
            capture_output=True, text=True,
        )
        for line in proc.stdout.splitlines():
            if line.startswith("BENCH_RESULT:"):
                d = json.loads(line.split("BENCH_RESULT:", 1)[1])
                results[b] = d
                print(f"  [{b:16s}] params={d['num_params']:>10,} | p50={d['cpu_p50_ms']:>7.1f} ms | p95={d['cpu_p95_ms']:>7.1f} ms | RAM={d['cpu_ram_mb']:>6.1f} MB")

    if onnx_path and os.path.exists(onnx_path):
        proc = subprocess.run(
            [sys.executable, __file__, "--single-onnx", onnx_path],
            capture_output=True, text=True,
        )
        for line in proc.stdout.splitlines():
            if line.startswith("BENCH_RESULT:"):
                d = json.loads(line.split("BENCH_RESULT:", 1)[1])
                results["ONNX_Production"] = d
                print(f"  [ONNX Production ] size={d['onnx_size_mb']:>6.2f} MB | p50={d['cpu_p50_ms']:>7.1f} ms | p95={d['cpu_p95_ms']:>7.1f} ms | RAM={d['cpu_ram_mb']:>6.1f} MB")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[E9] Saved inference benchmark to '{out_path}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--single", default=None, type=str)
    parser.add_argument("--single-onnx", default=None, type=str)
    parser.add_argument("--onnx", default=None, type=str)
    parser.add_argument("--out", default="docs/report/evidence/E9/inference_benchmark.json", type=str)
    args = parser.parse_args()

    if args.single:
        bench_single_pytorch(args.single)
    elif args.single_onnx:
        bench_onnx(args.single_onnx, "")
    else:
        run_all(out_path=args.out, onnx_path=args.onnx)
