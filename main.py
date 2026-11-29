import argparse
import warnings
import sklearn.exceptions

from trainer import cross_domain_trainer

warnings.filterwarnings("ignore", category=sklearn.exceptions.UndefinedMetricWarning)


def build_parser():
    parser = argparse.ArgumentParser(description="CoTMix Cross-Environment Music Adaptation Engine")

    # Experiment naming
    parser.add_argument("--save_dir", default="experiments_logs", type=str)
    parser.add_argument("--experiment_description", default="cross_environment_music", type=str)
    parser.add_argument("--run_description", default="MusicGenre_Run", type=str)
    parser.add_argument("--sweep_project", default="cotmix_music_sweep", type=str)
    parser.add_argument("--evidence_out", default=None, type=str, help="Optional path to copy run_result.json")

    # Method, dataset, backbone
    parser.add_argument("--da_method", default="CoTMix", type=str)
    parser.add_argument("--dataset", default="MusicGenre", type=str)
    parser.add_argument(
        "--backbone",
        default="AudioCNN",
        type=str,
        help="AudioCNN, CRNN, ShortChunkResNet, EfficientAT, PANNsCNN14, ASTBackbone, DinoV3",
    )

    # Core training settings
    parser.add_argument("--data_path", default="./data/", type=str)
    parser.add_argument("--num_runs", default=1, type=int)
    parser.add_argument("--seed", default=None, type=int, help="Explicit single seed override")
    parser.add_argument("--device", default="cuda:0", type=str)
    parser.add_argument("--num_epochs", default=None, type=int)
    parser.add_argument("--batch_size", default=None, type=int)
    parser.add_argument("--learning_rate", default=None, type=float)
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--is_sweep", default=False, type=bool)
    parser.add_argument("--num_sweeps", default=100, type=int)

    # Mode & ablation switches (defaults preserve full CoTMix)
    parser.add_argument("--no_adapt", action="store_true", help="Source-only baseline (no target adaptation)")
    parser.add_argument("--target_supervised", action="store_true", help="Upper bound trained on labeled target")
    parser.add_argument("--disable_gating", action="store_true", help="Use vanilla entropy instead of confidence-gated")
    parser.add_argument("--drop_loss", default="none", choices=["none", "supcon", "ntxent", "entropy"])
    parser.add_argument("--mix_axis", default="time", choices=["time", "freq"])
    parser.add_argument("--mix_ratio", default=None, type=float)
    parser.add_argument("--temporal_shift", default=None, type=int)
    parser.add_argument("--entropy_threshold", default=None, type=float)

    # Extra evaluation flags
    parser.add_argument("--eval_snr", action="store_true", help="Evaluate across all test_snr_*.pt splits")
    parser.add_argument("--save_embeddings", action="store_true", help="Save test embeddings for t-SNE")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    trainer = cross_domain_trainer(args)
    trainer.train()
