"""Train GRF-Net (GCFR + CUEF) for missing-modality palmprint-palm-vein recognition."""

from __future__ import annotations

import argparse

from models.grf_net import ABLATION_PRESETS
from utils.grf_net_training import train


def parse_args(argv=None):
    parser = argparse.ArgumentParser("Train GRF-Net (GCFR + CUEF)")
    parser.add_argument("--train_list", default="data_txt/tongji/ssfd_train_full.txt")
    parser.add_argument(
        "--val_gallery_list", default="data_txt/tongji/ssfd_val_gallery_full.txt"
    )
    parser.add_argument(
        "--val_protocol_list", default="data_txt/tongji/ssfd_val_protocol.txt"
    )
    parser.add_argument("--palm_ckpt", default="outputs/encoders/palm_best.pth")
    parser.add_argument("--vein_ckpt", default="outputs/encoders/vein_best.pth")
    parser.add_argument("--warm_start_ckpt", default=None)
    parser.add_argument("--selection_ckpt", default=None)
    parser.add_argument(
        "--save_dir",
        default="outputs/grf_net/ablations/checkpoints/tongji/seed_42/full_validation",
    )
    parser.add_argument("--cache_dir", default="outputs/grf_net/cache/tongji_validation")
    parser.add_argument("--fixed_full_train", action="store_true")
    parser.add_argument("--force_recache", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=42)

    # Architecture parameters (Paper Section 4.1.2)
    parser.add_argument(
        "--ablation",
        choices=tuple(ABLATION_PRESETS.keys()),
        default="full",
    )
    parser.add_argument("--input_size", type=int, default=224)
    parser.add_argument("--embedding_size", type=int, default=256)
    parser.add_argument("--shared_dimensions", type=int, default=192)
    parser.add_argument("--specific_dimensions", type=int, default=128)
    parser.add_argument("--coarse_layers", "--transformer_layers", dest="coarse_layers", type=int, default=2)
    parser.add_argument("--num_heads", "--transformer_heads", dest="num_heads", type=int, default=4)
    parser.add_argument("--role_queries", type=int, default=4)
    parser.add_argument("--topk_candidates", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--retrieval_dropout", type=float, default=0.10)
    parser.add_argument("--candidate_dropout", type=float, default=0.20)
    parser.add_argument("--max_refinement", type=float, default=0.25)
    parser.add_argument("--min_recovery_weight", type=float, default=0.15)
    parser.add_argument("--max_recovery_weight", type=float, default=0.75)
    parser.add_argument("--branch_floor", type=float, default=0.02)

    # Training schedule & optimization
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--shared_stage_epochs", type=int, default=2)
    parser.add_argument("--minimum_recovery_epochs", type=int, default=2)
    parser.add_argument("--eval_every", type=int, default=1)
    parser.add_argument("--batch_identities", type=int, default=32)
    parser.add_argument("--instances_per_identity", type=int, default=2)
    parser.add_argument("--steps_per_epoch", type=int, default=0)
    parser.add_argument("--episodic_gallery_fraction", type=float, default=0.5)
    parser.add_argument("--memory_batch_size", type=int, default=256)
    parser.add_argument("--extract_batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--min_learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--gradient_clip", type=float, default=1.0)
    parser.add_argument("--recovery_warmup_epochs", type=int, default=4)

    # Loss hyperparameters (Paper Section 3.4)
    parser.add_argument("--contrastive_temperature", type=float, default=0.07)
    parser.add_argument("--identity_temperature", type=float, default=0.05)
    parser.add_argument("--proxy_temperature", type=float, default=0.05)
    parser.add_argument("--evidence_target_temperature", type=float, default=0.05)
    parser.add_argument("--hard_margin", type=float, default=0.1)
    parser.add_argument("--pauc_margin", type=float, default=0.05)
    parser.add_argument("--pauc_temperature", type=float, default=0.05)
    parser.add_argument("--cca_dimensions", type=int, default=64)
    parser.add_argument("--cca_ridge", type=float, default=1e-3)
    parser.add_argument("--cca_eigen_floor", type=float, default=1e-6)
    parser.add_argument("--analytic_eigen_floor", type=float, default=1.0)
    parser.add_argument("--nr_interval", type=int, default=10)
    parser.add_argument("--nr_dimensions", type=int, default=16)
    parser.add_argument("--nr_noise_scale", type=float, default=1.0)

    parser.add_argument("--metric_weight", type=float, default=1.0)
    parser.add_argument("--proxy_weight", type=float, default=0.5)
    parser.add_argument("--pair_alignment_weight", type=float, default=0.5)
    parser.add_argument("--specific_metric_weight", type=float, default=0.25)
    parser.add_argument("--dcca_weight", type=float, default=0.2)
    parser.add_argument("--nr_weight", type=float, default=0.01)
    parser.add_argument("--anchor_weight", type=float, default=0.2)
    parser.add_argument("--reconstruction_weight", type=float, default=0.5)
    parser.add_argument("--orthogonal_weight", type=float, default=0.10)
    parser.add_argument("--cycle_weight", type=float, default=0.25)
    parser.add_argument("--identity_weight", type=float, default=0.5)
    parser.add_argument("--rank_weight", type=float, default=1.0)
    parser.add_argument("--evidence_weight", type=float, default=0.2)
    parser.add_argument("--pauc_weight", type=float, default=0.5)

    args = parser.parse_args(argv)
    if args.ablation == "without_sa" or args.warm_start_ckpt:
        args.shared_stage_epochs = 0
    if args.ablation == "without_sa":
        args.proxy_weight = 0.0
        args.pair_alignment_weight = 0.0
        args.dcca_weight = 0.0
        args.nr_weight = 0.0
        args.anchor_weight = 0.0
    if args.epochs <= args.shared_stage_epochs:
        raise ValueError("epochs must exceed shared_stage_epochs")
    if args.epochs - args.shared_stage_epochs < args.minimum_recovery_epochs:
        raise ValueError("recovery epochs must cover minimum_recovery_epochs")
    return args


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
