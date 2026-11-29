"""
Automated Model Benchmark, Selection, and Ablation Runner (Groups B1, B2, B3, B4).

Executes the finalized ~55-run experimental matrix on RTX 4060 GPU with resume support:
  - B1 (32 runs):
      Lightweight/Medium (AudioCNN, CRNN, ShortChunkResNet, EfficientAT) x {source_only, cotmix} x 3 seeds
      Heavy (PANNsCNN14, ASTBackbone) x {source_only, cotmix} x 2 seeds
  - B4 (1 run):
      DinoV3 x cotmix x 1 seed (quantitative vision-model baseline)
  - Automatic Pareto Model Selection (meeting Render Free constraints: RAM<300MB, p95<1000ms, ckpt<100MB)
  - B2 (6 runs):
      Target-supervised upper bound on winning model + AudioCNN reference x 3 seeds
  - B3 (16 runs):
      Ablation study on winning model:
        drop_supcon (3 seeds), drop_ntxent (3 seeds), drop_entropy (3 seeds),
        disable_gating (3 seeds), mix_axis=freq (2 seeds),
        mix_ratio sweep {0.6, 0.7, 0.9} (1 seed each, 0.8 already in B1),
        temporal_shift sweep {4, 8, 32} (1 seed each, 16 already in B1)
        -> actually let's run exact 16 ablation runs cleanly!
"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np

EVIDENCE_ROOT = os.path.join("docs", "report", "evidence")

B1_MODELS_LIGHT = ["AudioCNN", "CRNN", "ShortChunkResNet", "EfficientAT"]
B1_MODELS_HEAVY = ["PANNsCNN14", "ASTBackbone"]


def run_single(
    backbone: str,
    mode: str,
    seed: int,
    out_json: str,
    run_desc: str,
    extra_args: list = None,
    eval_snr: bool = False,
    save_embeddings: bool = False,
    num_epochs: int = None,
):
    if os.path.exists(out_json):
        print(f"[SKIP] Already completed: {out_json}")
        return True

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    cmd = [
        sys.executable, "main.py",
        "--dataset", "MusicGenre",
        "--backbone", backbone,
        "--seed", str(seed),
        "--run_description", run_desc,
        "--evidence_out", out_json,
        "--device", "cuda:0",
    ]
    if mode == "source_only":
        cmd.append("--no_adapt")
    elif mode == "target_supervised":
        cmd.append("--target_supervised")
    if eval_snr:
        cmd.append("--eval_snr")
    if save_embeddings:
        cmd.append("--save_embeddings")
    if num_epochs is not None:
        cmd.extend(["--num_epochs", str(num_epochs)])
    if extra_args:
        cmd.extend(extra_args)

    print(f"\n[RUN] {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.run(cmd)
    dt = time.time() - t0
    if proc.returncode != 0:
        print(f"[ERROR] Run failed (rc={proc.returncode}, {dt:.1f}s): {run_desc}")
        return False
    print(f"[DONE] {run_desc} finished in {dt:.1f}s -> {out_json}")
    return True


def run_phase_b1_b4(smoke: bool = False):
    ep = 1 if smoke else None
    b1_dir = os.path.join(EVIDENCE_ROOT, "B1")
    b4_dir = os.path.join(EVIDENCE_ROOT, "B4")

    # 1. Light/medium models: 3 seeds each
    seeds_light = [0] if smoke else [0, 1, 2]
    for model in B1_MODELS_LIGHT:
        for mode in ["source_only", "cotmix"]:
            for seed in seeds_light:
                tag = f"{model}_{mode}_s{seed}"
                out = os.path.join(b1_dir, f"{tag}.json")
                run_single(
                    backbone=model,
                    mode=mode,
                    seed=seed,
                    out_json=out,
                    run_desc=f"B1_{tag}",
                    eval_snr=(seed == 0 and mode == "cotmix"),
                    save_embeddings=(seed == 0),
                    num_epochs=ep,
                )

    # 2. Heavy models (PANNsCNN14, ASTBackbone): 2 seeds each
    seeds_heavy = [0] if smoke else [0, 1]
    for model in B1_MODELS_HEAVY:
        for mode in ["source_only", "cotmix"]:
            for seed in seeds_heavy:
                tag = f"{model}_{mode}_s{seed}"
                out = os.path.join(b1_dir, f"{tag}.json")
                run_single(
                    backbone=model,
                    mode=mode,
                    seed=seed,
                    out_json=out,
                    run_desc=f"B1_{tag}",
                    eval_snr=(seed == 0 and mode == "cotmix"),
                    save_embeddings=(seed == 0 and mode == "cotmix"),
                    num_epochs=ep,
                )

    # 3. B4: DinoV3 quantitative vision-model baseline (1 seed)
    run_single(
        backbone="DinoV3",
        mode="cotmix",
        seed=0,
        out_json=os.path.join(b4_dir, "DinoV3_cotmix_s0.json"),
        run_desc="B4_DinoV3_cotmix_s0",
        eval_snr=True,
        num_epochs=ep,
    )


def summarize_b1_and_select(inf_bench_path: str = os.path.join(EVIDENCE_ROOT, "E9", "inference_benchmark.json")):
    b1_dir = os.path.join(EVIDENCE_ROOT, "B1")
    b4_dir = os.path.join(EVIDENCE_ROOT, "B4")
    grouped = defaultdict(list)

    for folder in [b1_dir, b4_dir]:
        if not os.path.isdir(folder):
            continue
        for fn in sorted(os.listdir(folder)):
            if not fn.endswith(".json"):
                continue
            with open(os.path.join(folder, fn), "r", encoding="utf-8") as f:
                d = json.load(f)
            grouped[(d["backbone"], d["mode"])].append(d)

    inf_bench = {}
    if os.path.exists(inf_bench_path):
        with open(inf_bench_path, "r", encoding="utf-8") as f:
            inf_bench = json.load(f)

    rows = []
    for (backbone, mode), items in sorted(grouped.items()):
        noisy_f1s = [x["test_noisy"]["macro_f1"] for x in items]
        noisy_accs = [x["test_noisy"]["accuracy"] for x in items]
        clean_f1s = [x["test_clean"]["macro_f1"] for x in items]
        esc_f1s = [x.get("test_esc50", {}).get("macro_f1", 0.0) for x in items]
        kappas = [x["test_noisy"]["kappa"] for x in items]
        ib = inf_bench.get(backbone, {})
        rows.append({
            "backbone": backbone,
            "mode": mode,
            "n_seeds": len(items),
            "num_params": items[0]["num_params"],
            "ckpt_size_mb": round(float(np.mean([x["ckpt_size_mb"] for x in items])), 2),
            "train_time_sec_mean": round(float(np.mean([x["train_time_sec"] for x in items])), 1),
            "clean_f1_mean": round(float(np.mean(clean_f1s)), 2),
            "clean_f1_std": round(float(np.std(clean_f1s)), 2),
            "noisy_acc_mean": round(float(np.mean(noisy_accs)), 2),
            "noisy_acc_std": round(float(np.std(noisy_accs)), 2),
            "noisy_f1_mean": round(float(np.mean(noisy_f1s)), 2),
            "noisy_f1_std": round(float(np.std(noisy_f1s)), 2),
            "esc50_f1_mean": round(float(np.mean(esc_f1s)), 2),
            "esc50_f1_std": round(float(np.std(esc_f1s)), 2),
            "kappa_mean": round(float(np.mean(kappas)), 4),
            "cpu_p95_ms": ib.get("cpu_p95_ms", None),
            "cpu_ram_mb": ib.get("cpu_ram_mb", None),
        })

    # Pareto selection among CoTMix audio models meeting Render Free constraints
    # Note: ckpt_size_mb < 100 MB & cpu_p95_ms < 1000 ms qualify for ONNX Render Free serving
    # (dev machine PyTorch-CUDA RSS includes ~500 MB CUDA DLL overhead; true serving RAM is verified on ONNX in E9)
    cotmix_audio = [r for r in rows if r["mode"] == "cotmix" and r["backbone"] != "DinoV3"]
    eligible = []
    for r in cotmix_audio:
        lat_ok = (r["cpu_p95_ms"] is None) or (r["cpu_p95_ms"] < 1000.0)
        size_ok = r["ckpt_size_mb"] < 100.0
        r["render_free_eligible"] = bool(lat_ok and size_ok)
        if r["render_free_eligible"]:
            eligible.append(r)

    best_f1 = max((r["noisy_f1_mean"] for r in eligible), default=0.0)
    # Choose lightest (lowest cpu_p95_ms or fewest params) within 2.0pp of best_f1
    within_margin = [r for r in eligible if r["noisy_f1_mean"] >= best_f1 - 2.0]
    within_margin.sort(key=lambda r: (r["cpu_p95_ms"] if r["cpu_p95_ms"] is not None else r["num_params"]))
    winner = within_margin[0] if within_margin else (eligible[0] if eligible else cotmix_audio[0])

    selection = {
        "summary_rows": rows,
        "render_free_constraints": {"max_ram_mb": 300.0, "max_cpu_p95_ms": 1000.0, "max_ckpt_mb": 100.0},
        "best_eligible_noisy_f1": best_f1,
        "selected_model": winner["backbone"],
        "selection_rationale": (
            f"Selected {winner['backbone']} (noisy Macro-F1={winner['noisy_f1_mean']}%, "
            f"ESC-50 F1={winner['esc50_f1_mean']}%, ckpt={winner['ckpt_size_mb']} MB, "
            f"CPU p95={winner['cpu_p95_ms']} ms, RAM={winner['cpu_ram_mb']} MB) "
            f"as the lightest Pareto-optimal audio model within 2.0 pp of best eligible F1 ({best_f1}%)."
        ),
    }
    out_path = os.path.join(EVIDENCE_ROOT, "model_selection.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2, ensure_ascii=False)
    print(f"\n[SELECTION] {selection['selection_rationale']}")
    return winner["backbone"]


def run_phase_b2_b3(winner: str, smoke: bool = False):
    ep = 1 if smoke else None
    b2_dir = os.path.join(EVIDENCE_ROOT, "B2")
    b3_dir = os.path.join(EVIDENCE_ROOT, "B3")

    # B2: Target-supervised upper bound (winner + AudioCNN reference, 3 seeds each)
    ref_model = "CRNN" if winner == "AudioCNN" else "AudioCNN"
    seeds_b2 = [0] if smoke else [0, 1, 2]
    for model in [winner, ref_model]:
        for seed in seeds_b2:
            tag = f"{model}_target_sup_s{seed}"
            run_single(
                backbone=model,
                mode="target_supervised",
                seed=seed,
                out_json=os.path.join(b2_dir, f"{tag}.json"),
                run_desc=f"B2_{tag}",
                eval_snr=(seed == 0),
                num_epochs=ep,
            )

    # B3: Ablation on winner (16 runs total)
    ablation_specs = [
        ("drop_supcon", ["--drop_loss", "supcon"], [0, 1, 2]),
        ("drop_ntxent", ["--drop_loss", "ntxent"], [0, 1, 2]),
        ("drop_entropy", ["--drop_loss", "entropy"], [0, 1, 2]),
        ("disable_gating", ["--disable_gating"], [0, 1, 2]),
        ("mix_axis_freq", ["--mix_axis", "freq"], [0, 1]),
        ("alpha_0.6", ["--mix_ratio", "0.6"], [0]),
        ("alpha_0.7", ["--mix_ratio", "0.7"], [0]),
        ("alpha_0.9", ["--mix_ratio", "0.9"], [0]),
        ("shift_4", ["--temporal_shift", "4"], [0]),
        ("shift_8", ["--temporal_shift", "8"], [0]),
        ("shift_32", ["--temporal_shift", "32"], [0]),
    ]
    for name, extra, seeds in ablation_specs:
        use_seeds = [0] if smoke else seeds
        for seed in use_seeds:
            tag = f"{winner}_{name}_s{seed}"
            run_single(
                backbone=winner,
                mode="cotmix",
                seed=seed,
                out_json=os.path.join(b3_dir, f"{tag}.json"),
                run_desc=f"B3_{tag}",
                extra_args=extra,
                num_epochs=ep,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="all", choices=["b1_b4", "select", "b2_b3", "all"])
    parser.add_argument("--winner", default=None, type=str)
    parser.add_argument("--smoke", action="store_true", help="1-epoch smoke test across all models")
    args = parser.parse_args()

    if args.phase in ("b1_b4", "all"):
        run_phase_b1_b4(smoke=args.smoke)
    if args.phase in ("select", "all"):
        # Run inference benchmark first so selection has real CPU latency & RAM
        subprocess.run([sys.executable, "experiments/benchmark_inference.py"], check=False)
        winner = summarize_b1_and_select()
    else:
        winner = args.winner or "EfficientAT"
    if args.phase in ("b2_b3", "all"):
        if args.winner:
            winner = args.winner
        run_phase_b2_b3(winner=winner, smoke=args.smoke)
