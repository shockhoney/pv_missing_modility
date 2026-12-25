"""GRF-Net: Gallery-Conditioned Recovery and Fusion Network.

Implements the complete architecture described in:
    "Gallery-Conditioned Recovery and Reliability-Aware Fusion for
    Missing-Modality Palmprint-Palm-Vein Recognition"

GRF-Net combines two core modules on top of frozen modality-specific ResNet-18
encoders:
  - GCFR (Paired-Gallery-Conditioned Feature Recovery): shared identity
    alignment, structure-conditioned coarse recovery, and Top-K candidate
    residual refinement.
  - CUEF (Conflict-Aware Uncertainty-Calibrated Evidential Fusion): score
    calibration, conflict/uncertainty reliability modeling, and adaptive fusion
    for both identity-prior retrieval and final recognition.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from models.cuef import ConflictAwareUncertaintyEvidentialFusion
from models.gcfr import PairedGalleryConditionedRecovery
from utils.analytic_cca import RegularizedSharedIdentityProjector


METHOD_NAME = "GRF-Net"
ARCHITECTURE_VERSION = "grf_net_gcfr_cuef_v1"
MODULE_NAMES = {
    "feature_recovery": "GCFR",
    "evidential_fusion": "CUEF",
}

ABLATION_PRESETS: dict[str, dict[str, bool]] = {
    "full": {
        "use_shared_alignment": True,
        "use_structure_encoding": True,
        "use_residual_refinement": True,
        "use_calibration": True,
        "use_conflict": True,
        "use_uncertainty": True,
    },
    "without_sa": {
        "use_shared_alignment": False,
        "use_structure_encoding": True,
        "use_residual_refinement": True,
        "use_calibration": True,
        "use_conflict": True,
        "use_uncertainty": True,
    },
    "without_se": {
        "use_shared_alignment": True,
        "use_structure_encoding": False,
        "use_residual_refinement": True,
        "use_calibration": True,
        "use_conflict": True,
        "use_uncertainty": True,
    },
    "without_rr": {
        "use_shared_alignment": True,
        "use_structure_encoding": True,
        "use_residual_refinement": False,
        "use_calibration": True,
        "use_conflict": True,
        "use_uncertainty": True,
    },
    "without_se_rr": {
        "use_shared_alignment": True,
        "use_structure_encoding": False,
        "use_residual_refinement": False,
        "use_calibration": True,
        "use_conflict": True,
        "use_uncertainty": True,
    },
    "without_calibration": {
        "use_shared_alignment": True,
        "use_structure_encoding": True,
        "use_residual_refinement": True,
        "use_calibration": False,
        "use_conflict": True,
        "use_uncertainty": True,
    },
    "without_conflict": {
        "use_shared_alignment": True,
        "use_structure_encoding": True,
        "use_residual_refinement": True,
        "use_calibration": True,
        "use_conflict": False,
        "use_uncertainty": True,
    },
    "without_uncertainty": {
        "use_shared_alignment": True,
        "use_structure_encoding": True,
        "use_residual_refinement": True,
        "use_calibration": True,
        "use_conflict": True,
        "use_uncertainty": False,
    },
}


class GRFNet(nn.Module):
    """Gallery-Conditioned Recovery and Fusion Network (GRF-Net).

    Default hyperparameters match Section 4.1.2 of the paper:
    ``input_dim=256``, ``shared_dim=192``, ``specific_dim=128``,
    ``num_heads=4``, ``role_queries=4``, ``topk_candidates=5``,
    ``max_refinement=0.25``, ``[w_min, w_max] = [0.15, 0.75]``,
    ``branch_floor=0.02``, ``posterior_temperature=0.05``.
    """

    BRANCHES = ConflictAwareUncertaintyEvidentialFusion.BRANCHES

    def __init__(
        self,
        input_dim: int = 256,
        shared_dim: int = 192,
        specific_dim: int = 128,
        coarse_layers: int = 2,
        num_heads: int = 4,
        role_queries: int = 4,
        topk_candidates: int = 5,
        dropout: float = 0.1,
        retrieval_dropout: float = 0.10,
        candidate_dropout: float = 0.20,
        max_refinement: float = 0.25,
        min_recovery_weight: float = 0.15,
        max_recovery_weight: float = 0.75,
        branch_floor: float = 0.02,
        cuef_dim: int = 64,
        posterior_temperature: float = 0.05,
        max_proxy_identities: int = 512,
        ablation: str = "full",
    ) -> None:
        super().__init__()
        if ablation not in ABLATION_PRESETS:
            raise ValueError(
                f"Unsupported ablation {ablation!r}; expected one of "
                f"{sorted(ABLATION_PRESETS)}"
            )
        if posterior_temperature <= 0.0:
            raise ValueError("posterior_temperature must be positive")

        self.ablation = ablation
        self.posterior_temperature = float(posterior_temperature)
        flags = ABLATION_PRESETS[ablation]

        self.gcfr = PairedGalleryConditionedRecovery(
            input_dim=input_dim,
            shared_dim=shared_dim,
            specific_dim=specific_dim,
            coarse_layers=coarse_layers,
            num_heads=num_heads,
            role_queries=role_queries,
            topk_candidates=topk_candidates,
            dropout=dropout,
            retrieval_dropout=retrieval_dropout,
            candidate_dropout=candidate_dropout,
            max_refinement=max_refinement,
            max_proxy_identities=max_proxy_identities,
            use_shared_alignment=flags["use_shared_alignment"],
            use_structure_encoding=flags["use_structure_encoding"],
            use_residual_refinement=flags["use_residual_refinement"],
        )
        self.cuef = ConflictAwareUncertaintyEvidentialFusion(
            dropout=dropout,
            min_recovery_weight=min_recovery_weight,
            max_recovery_weight=max_recovery_weight,
            base_branch_floor=branch_floor,
            model_dim=cuef_dim,
            heads=num_heads,
            temperature=posterior_temperature,
            use_calibration=flags["use_calibration"],
            use_conflict=flags["use_conflict"],
            use_uncertainty=flags["use_uncertainty"],
        )

    @property
    def min_recovery_weight(self) -> float:
        return self.cuef.min_recovery_weight

    @property
    def max_recovery_weight(self) -> float:
        return self.cuef.max_recovery_weight

    @torch.no_grad()
    def initialize_from_cca(
        self, projector: RegularizedSharedIdentityProjector
    ) -> None:
        """Initialize GCFR shared alignment from a fitted regularized CCA."""
        self.gcfr.initialize_from_cca(projector)

    @torch.no_grad()
    def initialize_identity_proxies(
        self, palm: torch.Tensor, vein: torch.Tensor, labels: torch.Tensor
    ) -> None:
        """Initialize training-time shared identity prototypes in GCFR."""
        self.gcfr.initialize_identity_proxies(palm, vein, labels)

    def encode(
        self, features: torch.Tensor, spatial: torch.Tensor, modality: str
    ) -> dict[str, torch.Tensor]:
        """Encode observed global and spatial features into GCFR representations."""
        return self.gcfr.encode(features, spatial, modality)

    @torch.no_grad()
    def build_gallery_memory(
        self, gallery: dict[str, torch.Tensor], chunk_size: int = 256
    ) -> dict[str, torch.Tensor]:
        """Build fixed paired-gallery identity memory templates."""
        return self.gcfr.build_gallery_memory(gallery, chunk_size=chunk_size)

    def fuse_score_branches(
        self,
        observed_branch_scores: torch.Tensor,
        recovered_scores: torch.Tensor,
        log_variance: torch.Tensor,
        direction: int,
    ) -> dict[str, torch.Tensor]:
        """Fuse the three observed branches with the recovered branch via CUEF."""
        branches = torch.cat(
            [observed_branch_scores, recovered_scores.unsqueeze(2)], dim=2
        )
        external_uncertainty = branches.new_zeros(branches.size(0), branches.size(2))
        external_uncertainty[:, 3] = log_variance.exp()
        return self.cuef(
            branches, direction, external_uncertainty=external_uncertainty
        )

    def score_from_encoding(
        self,
        available: dict[str, torch.Tensor],
        available_modality: str,
        memory: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor | str]:
        """Run GCFR recovery and CUEF fusion from pre-encoded query features."""
        target_modality, direction = self.gcfr.resolve_direction(available_modality)
        labels = memory["labels"]

        # Stage 1: Identity-prior estimation via 3-branch CUEF retrieval (Eq. 2-3).
        observed_branches = self.gcfr.observed_branch_scores(
            available, available_modality, target_modality, memory
        )
        retrieval_fusion = self.cuef(observed_branches, direction)
        retrieval_scores = retrieval_fusion["fused_scores"]
        posterior = torch.softmax(
            retrieval_scores / self.posterior_temperature, dim=1
        )

        # Stage 2: Structure-conditioned coarse feature recovery (Eq. 11-13).
        coarse = self.gcfr.recover_coarse(
            available, posterior, target_modality, direction, memory
        )

        # Stage 3: Top-K candidate-prior-guided residual refinement (Eq. 14-19).
        refined = self.gcfr.refine_with_candidates(
            available=available,
            coarse_feature=coarse["coarse_feature"],
            coarse_specific=coarse["coarse_specific"],
            coarse_log_variance=coarse["coarse_log_variance"],
            posterior=posterior,
            target_modality=target_modality,
            direction=direction,
            memory=memory,
        )

        # Stage 4: Final 4-branch CUEF decision fusion (Eq. 20-31).
        recovered = refined["recovered_feature"]
        log_variance = refined["log_variance"]
        recovered_scores = recovered @ memory[f"{target_modality}_embedding"].t()
        final_fusion = self.fuse_score_branches(
            observed_branches, recovered_scores, log_variance, direction
        )

        branch_weights = final_fusion["weights"]
        recovery_weight = branch_weights[:, 3]
        observed_weight_total = 1.0 - recovery_weight
        normalized_base_weights = (
            branch_weights[:, :3]
            / observed_weight_total.unsqueeze(1).clamp_min(1e-8)
        )
        posterior_entropy = -(
            posterior * posterior.clamp_min(1e-12).log()
        ).sum(dim=1) / math.log(posterior.size(1))
        top_two = retrieval_scores.topk(k=2, dim=1).values
        margin = top_two[:, 0] - top_two[:, 1]

        output: dict[str, torch.Tensor | str] = {
            "shared": available["shared"],
            "shared_raw": available["shared_raw"],
            "specific": available["specific"],
            "coarse_feature": coarse["coarse_feature"],
            "recovered_feature": recovered,
            "predicted_specific": refined["predicted_specific"],
            "cycle": self.gcfr.cycle_reconstruct(recovered, direction),
            "log_variance": log_variance,
            "uncertainty_variance": refined["uncertainty_variance"],
            "orthogonality": self.gcfr.orthogonality_loss(available),
            "posterior": posterior,
            "posterior_confidence": posterior.max(dim=1).values,
            "posterior_entropy": posterior_entropy,
            "retrieval_margin": margin,
            "retrieval_weights": retrieval_fusion["weights"],
            "retrieval_scores": retrieval_scores,
            "retrieval_drop_mask": coarse["retrieval_drop_mask"],
            "retrieval_dropout_fraction": coarse["retrieval_dropout_fraction"],
            "observed_branch_scores": observed_branches,
            "recovered_scores": recovered_scores,
            "fused_scores": final_fusion["fused_scores"],
            "calibrated_branch_scores": final_fusion["calibrated_scores"],
            "branch_weights": branch_weights,
            "base_weights": normalized_base_weights,
            "recovery_weight": recovery_weight,
            "observed_weight_total": observed_weight_total,
            "fusion_evidence": final_fusion["evidence"],
            "fusion_uncertainty": final_fusion["uncertainty"],
            "fusion_conflict": final_fusion["conflict"],
            "fusion_conflict_scale": final_fusion["conflict_scale"],
            "calibration_scale": final_fusion["calibration_scale"],
            "refinement_scale": refined["refinement_scale"],
            "candidate_keep_fraction": refined["candidate_keep_fraction"],
            "candidate_labels": labels,
            "target_modality": target_modality,
        }
        if "candidate_indices" in refined:
            output["candidate_indices"] = refined["candidate_indices"]
            output["candidate_weights"] = refined["candidate_weights"]
        return output

    def recover_with_gallery(
        self,
        available_features: torch.Tensor,
        available_spatial: torch.Tensor,
        available_modality: str,
        memory: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor | str]:
        """Encode an incomplete query and perform gallery-conditioned recognition."""
        encoded = self.encode(available_features, available_spatial, available_modality)
        return self.score_from_encoding(encoded, available_modality, memory)

    def forward(
        self,
        available_features: torch.Tensor,
        available_spatial: torch.Tensor,
        available_modality: str,
        memory: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor | str]:
        return self.recover_with_gallery(
            available_features, available_spatial, available_modality, memory
        )


def _smoke_test() -> None:
    """Verify GRF-Net shapes and forward pass on synthetic paired gallery data."""
    torch.manual_seed(42)
    num_identities, samples_per_id, probe_batch = 12, 4, 6
    dim = 256

    projector = RegularizedSharedIdentityProjector(dim=dim)
    projector.fit(torch.randn(64, dim), torch.randn(64, dim), eigen_floor=1e-2)

    model = GRFNet(input_dim=dim).eval()
    model.initialize_from_cca(projector)

    labels = torch.arange(num_identities).repeat_interleave(samples_per_id)
    gallery = {
        "palm": torch.randn(labels.numel(), dim),
        "vein": torch.randn(labels.numel(), dim),
        "palm_spatial": torch.randn(labels.numel(), dim, 7, 7),
        "vein_spatial": torch.randn(labels.numel(), dim, 7, 7),
        "labels": labels,
    }
    memory = model.build_gallery_memory(gallery)

    for available_modality in ("vein", "palm"):
        out = model(
            torch.randn(probe_batch, dim),
            torch.randn(probe_batch, dim, 7, 7),
            available_modality,
            memory,
        )
        print(
            f"[{METHOD_NAME}] observed={available_modality} -> "
            f"target={out['target_modality']} | "
            f"fused_scores={tuple(out['fused_scores'].shape)} | "
            f"recovered={tuple(out['recovered_feature'].shape)} | "
            f"w_rec_mean={out['recovery_weight'].mean().item():.4f}"
        )


if __name__ == "__main__":
    _smoke_test()
