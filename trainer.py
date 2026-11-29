import collections
import copy
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
import sklearn.exceptions
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

from algorithms import get_algorithm_class
from configs.data_model_configs import get_dataset_class
from configs.hparams import get_backbone_hparams, get_hparams_class
from dataloader import data_generator, load_pt_loader
from models.models import get_backbone_class
from utils import (
    AverageMeter,
    _calc_metrics,
    copy_Files,
    fix_randomness,
    save_checkpoint,
    starting_logs,
)

warnings.filterwarnings("ignore", category=sklearn.exceptions.UndefinedMetricWarning)

SNR_LEVELS = [-5, 0, 5, 10, 15, 20]


class ConfigWrapper(dict):
    """Dictionary wrapper supporting attribute-style access."""

    def __getattr__(self, name):
        return self.get(name, None)


class cross_domain_trainer(object):
    """Main training, validation, and evaluation engine for CoTMix audio backbones."""

    def __init__(self, args):
        self.args = args
        self.da_method = args.da_method
        self.dataset = args.dataset
        self.backbone = args.backbone
        self.device = torch.device(args.device if torch.cuda.is_available() or "cpu" in args.device else "cpu")
        self.num_sweeps = args.num_sweeps
        self.run_description = args.run_description
        self.experiment_description = args.experiment_description
        self.is_sweep = args.is_sweep
        self.sweep_project = args.sweep_project
        self.home_path = os.getcwd()
        self.save_dir = args.save_dir
        self.data_path = os.path.join(args.data_path, self.dataset)
        self.create_save_dir()
        self.num_runs = args.num_runs

        self.dataset_configs, self.hparams_class = self.get_configs()
        if getattr(args, "no_pretrained", False):
            self.dataset_configs.pretrained = False
        else:
            self.dataset_configs.pretrained = True

        self.default_hparams = {
            **self.hparams_class.alg_hparams[self.da_method],
            **self.hparams_class.train_params,
            **get_backbone_hparams(self.backbone),
        }

        # CLI overrides & ablation switches
        for arg_name in [
            "num_epochs", "batch_size", "learning_rate",
            "mix_ratio", "temporal_shift", "entropy_threshold",
        ]:
            val = getattr(args, arg_name, None)
            if val is not None:
                self.default_hparams[arg_name] = val

        self.default_hparams["no_adapt"] = bool(getattr(args, "no_adapt", False))
        self.default_hparams["target_supervised"] = bool(getattr(args, "target_supervised", False))
        self.default_hparams["disable_gating"] = bool(getattr(args, "disable_gating", False))
        self.default_hparams["drop_loss"] = str(getattr(args, "drop_loss", "none"))
        self.default_hparams["mix_axis"] = str(getattr(args, "mix_axis", "time"))
        self.default_hparams["use_amp"] = not bool(getattr(args, "no_amp", False))

    def _eval_loader(self, algorithm, loader, return_embeddings: bool = False):
        fe = algorithm.feature_extractor
        cls = algorithm.classifier
        fe.eval()
        cls.eval()

        preds, trues, probs_max = [], [], []
        feats_list = []
        losses = []
        use_amp = getattr(algorithm, "use_amp", False)

        with torch.no_grad():
            for x, y in loader:
                x = x.float().to(self.device, non_blocking=True)
                y = y.view(-1).long().to(self.device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    feat = fe(x)
                    logits = cls(feat)
                    loss = F.cross_entropy(logits, y)
                losses.append(float(loss.item()))
                probs = F.softmax(logits.float(), dim=1)
                mp, pred = probs.max(dim=1)
                preds.append(pred.cpu().numpy())
                trues.append(y.cpu().numpy())
                probs_max.append(mp.cpu().numpy())
                if return_embeddings:
                    feats_list.append(feat.float().cpu().numpy())

        y_pred = np.concatenate(preds)
        y_true = np.concatenate(trues)
        conf = np.concatenate(probs_max)
        acc = float(accuracy_score(y_true, y_pred) * 100.0)
        f1_macro = float(f1_score(y_true, y_pred, average="macro") * 100.0)
        f1_weighted = float(f1_score(y_true, y_pred, average="weighted") * 100.0)
        kappa = float(cohen_kappa_score(y_true, y_pred))
        cm = confusion_matrix(y_true, y_pred, labels=list(range(self.dataset_configs.num_classes))).tolist()
        cls_rep = classification_report(
            y_true, y_pred, target_names=self.dataset_configs.class_names,
            output_dict=True, zero_division=0,
        )
        res = {
            "loss": float(np.mean(losses)) if losses else 0.0,
            "accuracy": round(acc, 4),
            "macro_f1": round(f1_macro, 4),
            "weighted_f1": round(f1_weighted, 4),
            "kappa": round(kappa, 4),
            "mean_confidence": round(float(np.mean(conf)), 4),
            "confusion_matrix": cm,
            "per_class": {
                g: {
                    "precision": round(cls_rep[g]["precision"] * 100.0, 2),
                    "recall": round(cls_rep[g]["recall"] * 100.0, 2),
                    "f1": round(cls_rep[g]["f1-score"] * 100.0, 2),
                    "support": int(cls_rep[g]["support"]),
                }
                for g in self.dataset_configs.class_names
                if g in cls_rep
            },
        }
        if return_embeddings:
            res["embeddings"] = np.concatenate(feats_list, axis=0)
            res["labels"] = y_true
            res["preds"] = y_pred
        return res

    def train(self):
        os.environ["WANDB_SILENT"] = "true"
        os.environ["WANDB_MODE"] = "offline"
        self.hparams = ConfigWrapper(self.default_hparams)

        run_name = f"sweep_{self.run_description}" if self.is_sweep else f"{self.run_description}"
        self.exp_log_dir = os.path.join(self.save_dir, self.experiment_description, run_name)
        os.makedirs(self.exp_log_dir, exist_ok=True)
        copy_Files(self.exp_log_dir)

        scenarios = self.dataset_configs.scenarios
        self.metrics = {"accuracy": [], "f1_score": []}
        base_seed = getattr(self.args, "seed", None)
        seeds = [base_seed] if base_seed is not None else list(range(self.num_runs))

        all_run_results = []
        for src_id, trg_id in scenarios:
            for seed in seeds:
                t0 = time.time()
                fix_randomness(seed)
                if torch.cuda.is_available() and "cuda" in str(self.device):
                    torch.cuda.init()
                    torch.cuda.reset_peak_memory_stats(0)

                self.logger, self.scenario_log_dir = starting_logs(
                    self.dataset, self.da_method, self.exp_log_dir, src_id, trg_id, seed
                )
                self.load_data(src_id, trg_id)

                algorithm_class = get_algorithm_class(self.da_method)
                backbone_fe = get_backbone_class(self.backbone)
                algorithm = algorithm_class(backbone_fe, self.dataset_configs, self.hparams, self.device)
                algorithm.to(self.device)

                n_params = sum(p.numel() for p in algorithm.network.parameters())
                n_trainable = sum(p.numel() for p in algorithm.network.parameters() if p.requires_grad)
                self.logger.debug(
                    f"[Model] Backbone={self.backbone} | Params={n_params:,} (trainable={n_trainable:,}) | "
                    f"no_adapt={self.hparams['no_adapt']} | target_sup={self.hparams['target_supervised']}"
                )

                num_epochs = int(self.hparams["num_epochs"])
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(algorithm.optimizer, T_max=max(1, num_epochs))

                best_val_f1 = -1.0
                best_epoch = 0
                best_state = None
                history = []

                for epoch in range(1, num_epochs + 1):
                    loss_avg_meters = collections.defaultdict(lambda: AverageMeter())
                    algorithm.train()
                    for (src_x, src_y), (trg_x, trg_y) in zip(self.src_train_dl, self.trg_train_dl):
                        src_x = src_x.float().to(self.device, non_blocking=True)
                        src_y = src_y.long().to(self.device, non_blocking=True)
                        trg_x = trg_x.float().to(self.device, non_blocking=True)
                        trg_y = trg_y.long().to(self.device, non_blocking=True)
                        losses = algorithm.update(src_x, src_y, trg_x, trg_y=trg_y)
                        for key, val in losses.items():
                            loss_avg_meters[key].update(val, src_x.size(0))
                    scheduler.step()

                    ep_rec = {"epoch": epoch, **{k: round(v.avg, 5) for k, v in loss_avg_meters.items()}}
                    if self.val_noisy_dl is not None:
                        val_noisy_res = self._eval_loader(algorithm, self.val_noisy_dl)
                        val_clean_res = self._eval_loader(algorithm, self.val_clean_dl) if self.val_clean_dl else None
                        ep_rec["val_noisy_acc"] = val_noisy_res["accuracy"]
                        ep_rec["val_noisy_f1"] = val_noisy_res["macro_f1"]
                        if val_clean_res:
                            ep_rec["val_clean_acc"] = val_clean_res["accuracy"]
                            ep_rec["val_clean_f1"] = val_clean_res["macro_f1"]
                        if val_noisy_res["macro_f1"] > best_val_f1:
                            best_val_f1 = val_noisy_res["macro_f1"]
                            best_epoch = epoch
                            best_state = copy.deepcopy(algorithm.state_dict())
                        self.logger.debug(
                            f"[Epoch {epoch:02d}/{num_epochs}] loss={ep_rec['Total_loss']:.4f} | "
                            f"val_noisy_f1={val_noisy_res['macro_f1']:.2f}% (best={best_val_f1:.2f}% @ep{best_epoch})"
                        )
                    else:
                        self.logger.debug(f"[Epoch {epoch:02d}/{num_epochs}] loss={ep_rec['Total_loss']:.4f}")
                    history.append(ep_rec)

                # Restore best validation checkpoint before touching any test split
                if best_state is not None:
                    algorithm.load_state_dict(best_state)
                self.algorithm = algorithm

                save_checkpoint(
                    self.home_path, self.algorithm, scenarios, self.dataset_configs,
                    self.scenario_log_dir, self.hparams,
                )
                ckpt_file = os.path.join(self.scenario_log_dir, "checkpoint.pt")
                ckpt_size_mb = round(os.path.getsize(ckpt_file) / (1024 * 1024), 2) if os.path.exists(ckpt_file) else 0.0

                # Evaluate on held-out test splits
                save_emb = bool(getattr(self.args, "save_embeddings", False))
                test_noisy_res = self._eval_loader(algorithm, self.trg_test_dl, return_embeddings=save_emb)
                test_clean_res = self._eval_loader(algorithm, self.src_test_dl, return_embeddings=save_emb)

                if save_emb:
                    np.savez_compressed(
                        os.path.join(self.scenario_log_dir, "embeddings.npz"),
                        clean_emb=test_clean_res.pop("embeddings"),
                        clean_labels=test_clean_res.pop("labels"),
                        clean_preds=test_clean_res.pop("preds"),
                        noisy_emb=test_noisy_res.pop("embeddings"),
                        noisy_labels=test_noisy_res.pop("labels"),
                        noisy_preds=test_noisy_res.pop("preds"),
                    )

                eval_extra = {}
                bs = int(self.hparams["batch_size"])
                esc_path = os.path.join(self.data_path, "test_esc50.pt")
                if os.path.exists(esc_path):
                    esc_dl = load_pt_loader(esc_path, batch_size=bs, shuffle=False)
                    eval_extra["test_esc50"] = self._eval_loader(algorithm, esc_dl)

                if bool(getattr(self.args, "eval_snr", False)):
                    eval_extra["snr_curve"] = {}
                    for snr in SNR_LEVELS:
                        p = os.path.join(self.data_path, f"test_snr_{snr}.pt")
                        if os.path.exists(p):
                            snr_dl = load_pt_loader(p, batch_size=bs, shuffle=False)
                            r = self._eval_loader(algorithm, snr_dl)
                            eval_extra["snr_curve"][str(snr)] = {
                                "accuracy": r["accuracy"],
                                "macro_f1": r["macro_f1"],
                                "kappa": r["kappa"],
                            }

                peak_vram_mb = (
                    round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
                    if torch.cuda.is_available() and "cuda" in str(self.device)
                    else 0.0
                )
                wall_sec = round(time.time() - t0, 2)

                run_payload = {
                    "backbone": self.backbone,
                    "da_method": self.da_method,
                    "mode": (
                        "target_supervised" if self.hparams["target_supervised"]
                        else ("source_only" if self.hparams["no_adapt"] else "cotmix")
                    ),
                    "seed": seed,
                    "hparams": dict(self.hparams),
                    "num_params": n_params,
                    "ckpt_size_mb": ckpt_size_mb,
                    "peak_vram_mb": peak_vram_mb,
                    "train_time_sec": wall_sec,
                    "best_epoch": best_epoch,
                    "best_val_noisy_f1": round(best_val_f1, 4),
                    "test_clean": test_clean_res,
                    "test_noisy": test_noisy_res,
                    **eval_extra,
                    "history": history,
                }
                res_json_path = os.path.join(self.scenario_log_dir, "run_result.json")
                with open(res_json_path, "w", encoding="utf-8") as f:
                    json.dump(run_payload, f, indent=2)

                evidence_out = getattr(self.args, "evidence_out", None)
                if evidence_out:
                    os.makedirs(os.path.dirname(evidence_out), exist_ok=True)
                    with open(evidence_out, "w", encoding="utf-8") as f:
                        json.dump(run_payload, f, indent=2)

                self.logger.debug(
                    f"[TEST] clean_f1={test_clean_res['macro_f1']:.2f}% | "
                    f"noisy_f1={test_noisy_res['macro_f1']:.2f}% (acc={test_noisy_res['accuracy']:.2f}%) | "
                    f"esc50_f1={eval_extra.get('test_esc50', {}).get('macro_f1', 0.0):.2f}% | "
                    f"time={wall_sec}s | vram={peak_vram_mb}MB"
                )
                all_run_results.append(run_payload)

                # Free GPU cache between runs
                del algorithm
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return all_run_results

    def get_configs(self):
        return get_dataset_class(self.dataset)(), get_hparams_class(self.dataset)()

    def load_data(self, src_id, trg_id):
        self.src_train_dl, self.src_test_dl = data_generator(
            self.data_path, src_id, self.dataset_configs, self.hparams
        )
        self.trg_train_dl, self.trg_test_dl = data_generator(
            self.data_path, trg_id, self.dataset_configs, self.hparams
        )
        bs = int(self.hparams["batch_size"])
        val_noisy_path = os.path.join(self.data_path, f"val_{trg_id}.pt")
        val_clean_path = os.path.join(self.data_path, f"val_{src_id}.pt")
        self.val_noisy_dl = load_pt_loader(val_noisy_path, batch_size=bs) if os.path.exists(val_noisy_path) else None
        self.val_clean_dl = load_pt_loader(val_clean_path, batch_size=bs) if os.path.exists(val_clean_path) else None

    def create_save_dir(self):
        os.makedirs(self.save_dir, exist_ok=True)
