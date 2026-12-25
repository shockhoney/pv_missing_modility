"""CUEF: Conflict-Aware Uncertainty-Calibrated Evidential Fusion.

Implements Section 3.3 (Equations 20-31) of GRF-Net. CUEF calibrates score
branches over enrolled gallery identities, models cross-branch conflict via a
one-layer Transformer encoder over fixed-size evidence tokens, incorporates
learned and external uncertainty into reliability logits, and outputs bounded
sample-adaptive fusion weights for both 3-branch identity-prior retrieval and
4-branch final recognition.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConflictAwareUncertaintyEvidentialFusion(nn.Module):
    """Conflict-aware uncertainty-calibrated evidential score fusion (CUEF).

    Args:
        dropout: Dropout rate inside the conflict Transformer encoder.
        min_recovery_weight: Lower bound ``w_min`` for recovery-branch weight (Eq. 28).
        max_recovery_weight: Upper bound ``w_max`` for recovery-branch weight (Eq. 28).
        base_branch_floor: Smoothing floor ``delta`` for observed branches (Eq. 29).
        model_dim: Evidence token dimension.
        heads: Number of attention heads in the conflict Transformer encoder.
        temperature: Softmax temperature for branch consensus distributions (Eq. 22).
        use_calibration: Enable cohort standardization and direction-branch scaling.
        use_conflict: Enable cross-branch conflict features, Transformer, and penalty.
        use_uncertainty: Enable predicted and external uncertainty reliability penalty.
        ablation: Optional ablation preset overriding individual boolean flags.
    """

    BRANCHES = ("available", "shared_same", "shared_cross", "recovered")
    FUSION_ABLATIONS = {
        "without_calibration",
        "without_conflict",
        "without_uncertainty",
        "without_cuef_calibration",
        "without_cuef_conflict",
        "without_cuef_uncertainty",
    }

    def __init__(
        self,
        dropout: float = 0.1,
        min_recovery_weight: float = 0.15,
        max_recovery_weight: float = 0.75,
        base_branch_floor: float = 0.02,
        model_dim: int = 64,
        heads: int = 4,
        temperature: float = 0.05,
        use_calibration: bool = True,
        use_conflict: bool = True,
        use_uncertainty: bool = True,
        ablation: str = "full",
    ) -> None:
        super().__init__()
        if not 0.0 < min_recovery_weight < max_recovery_weight < 1.0:
            raise ValueError("Recovery bounds must satisfy 0 < w_min < w_max < 1")
        if not 0.0 <= base_branch_floor < 1.0 / 3.0:
            raise ValueError("Base branch floor delta must be in [0, 1/3)")
        if model_dim % heads != 0:
            raise ValueError("CUEF model_dim must be divisible by heads")
        if temperature <= 0.0:
            raise ValueError("CUEF temperature must be positive")

        self.min_recovery_weight = float(min_recovery_weight)
        self.max_recovery_weight = float(max_recovery_weight)
        self.base_branch_floor = float(base_branch_floor)
        self.temperature = float(temperature)
        self.ablation = ablation
        self.use_calibration = bool(use_calibration) and ablation not in {
            "without_calibration",
            "without_cuef_calibration",
        }
        self.use_conflict = bool(use_conflict) and ablation not in {
            "without_conflict",
            "without_cuef_conflict",
        }
        self.use_uncertainty = bool(use_uncertainty) and ablation not in {
            "without_uncertainty",
            "without_cuef_uncertainty",
        }

        # Direction-branch log-scale parameter gamma_{d,b} (Eq. 20-21).
        self.calibration_log_scale = nn.Parameter(torch.zeros(2, 4))
        self.branch_embedding = nn.Parameter(torch.empty(4, model_dim))
        self.direction_embedding = nn.Parameter(torch.empty(2, model_dim))
        self.feature_projection = nn.Sequential(
            nn.Linear(9, model_dim),
            nn.LayerNorm(model_dim),
            nn.GELU(),
        )
        block = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.conflict_encoder = nn.TransformerEncoder(
            block,
            num_layers=1,
            norm=nn.LayerNorm(model_dim),
            enable_nested_tensor=False,
        )
        self.evidence_head = nn.Linear(model_dim, 1)
        self.uncertainty_head = nn.Linear(model_dim, 1)
        self.conflict_scale_logit = nn.Parameter(torch.tensor(0.0))

        # Initialize recovery prior near 0.30 within [w_min, w_max].
        initial_recovery_prob = (0.30 - self.min_recovery_weight) / (
            self.max_recovery_weight - self.min_recovery_weight
        )
        initial_recovery_prob = min(max(initial_recovery_prob, 1e-4), 1.0 - 1e-4)
        recovery_prior = math.log(
            initial_recovery_prob / (1.0 - initial_recovery_prob)
        )
        self.branch_prior = nn.Parameter(
            torch.tensor(
                [
                    [-4.0, 4.0, -4.0, recovery_prior],
                    [-4.0, 4.0, -4.0, recovery_prior],
                ]
            )
        )

        nn.init.trunc_normal_(self.branch_embedding, std=0.02)
        nn.init.trunc_normal_(self.direction_embedding, std=0.02)
        nn.init.normal_(self.evidence_head.weight, std=0.02)
        nn.init.zeros_(self.evidence_head.bias)
        nn.init.normal_(self.uncertainty_head.weight, std=0.02)
        nn.init.constant_(self.uncertainty_head.bias, -2.0)

    def _calibrate(
        self, scores: torch.Tensor, direction: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Standardize per-query branch scores over enrolled identities (Eq. 20-21)."""
        count = scores.size(2)
        if self.use_calibration:
            centered = scores - scores.mean(dim=1, keepdim=True)
            spread = scores.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-4)
            scale = self.calibration_log_scale[direction, :count].exp().clamp(0.25, 4.0)
            calibrated = self.temperature * centered / spread * scale.view(1, 1, count)
        else:
            scale = scores.new_ones(count)
            calibrated = scores
        return calibrated, scale

    def _score_statistics(
        self,
        calibrated: torch.Tensor,
        external_uncertainty: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the 9 branch evidence statistics and KL conflict (Eq. 22-24)."""
        batch, identities, branches = calibrated.shape
        if identities < 2:
            raise ValueError("CUEF requires at least two gallery identities")

        top = calibrated.topk(2, dim=1)
        top1 = top.values[:, 0]
        margin = top.values[:, 0] - top.values[:, 1]
        mean = calibrated.mean(dim=1)
        std = calibrated.std(dim=1, unbiased=False).clamp_min(1e-6)

        probabilities = torch.softmax(calibrated / self.temperature, dim=1)
        confidence = probabilities.max(dim=1).values
        entropy = -(
            probabilities * probabilities.clamp_min(1e-8).log()
        ).sum(dim=1) / math.log(identities)

        consensus = probabilities.mean(dim=2, keepdim=True).clamp_min(1e-8)
        conflict = (
            probabilities * (probabilities.clamp_min(1e-8).log() - consensus.log())
        ).sum(dim=1)

        top_indices = top.indices[:, 0]
        agreement = (
            top_indices.unsqueeze(2).eq(top_indices.unsqueeze(1)).float().mean(dim=2)
        )

        features = torch.stack(
            [
                top1,
                margin,
                mean,
                std,
                confidence,
                1.0 - entropy,
                agreement,
                conflict,
                external_uncertainty.clamp_min(0.0).log1p(),
            ],
            dim=2,
        )
        if features.shape != (batch, branches, 9):
            raise RuntimeError("Unexpected CUEF evidence descriptor shape")
        return features, conflict

    def forward(
        self,
        scores: torch.Tensor,
        direction: int,
        external_uncertainty: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Calibrate and fuse matching score branches (Eq. 20-31).

        Args:
            scores: Raw matching scores of shape ``[B, |Y|, |B_stage|]``, where
                ``|B_stage|`` is 3 for identity-prior retrieval or 4 for final
                recognition.
            direction: Missing-modality direction index (0: palm available / vein
                missing, 1: vein available / palm missing).
            external_uncertainty: Optional ``[B, |B_stage|]`` external uncertainty
                (zero for observed branches, predicted variance for recovery).

        Returns:
            Dictionary containing ``fused_scores``, ``calibrated_scores``,
            ``weights``, ``evidence``, ``uncertainty``, ``conflict``,
            ``calibration_scale``, and ``conflict_scale``.
        """
        if scores.ndim != 3 or not 2 <= scores.size(2) <= 4:
            raise ValueError("CUEF scores must have shape [batch, identities, 2..4]")
        batch, _, count = scores.shape
        if external_uncertainty is None:
            external_uncertainty = scores.new_zeros(batch, count)
        if external_uncertainty.shape != (batch, count):
            raise ValueError("CUEF external_uncertainty has incompatible shape")

        calibrated, scale = self._calibrate(scores, direction)
        features, conflict = self._score_statistics(calibrated, external_uncertainty)
        if not self.use_conflict:
            features = features.clone()
            features[:, :, 7] = 0.0
            conflict = conflict.new_zeros(conflict.shape)
        if not self.use_uncertainty:
            features = features.clone()
            features[:, :, 8] = 0.0

        tokens = self.feature_projection(features)
        tokens = tokens + self.branch_embedding[:count].unsqueeze(0)
        tokens = tokens + self.direction_embedding[direction].view(1, 1, -1)
        if self.use_conflict:
            tokens = self.conflict_encoder(tokens)

        # Evidence response, branch uncertainty, and reliability logits (Eq. 25-27).
        evidence = self.evidence_head(tokens).squeeze(2)
        evidence = evidence + self.branch_prior[direction, :count]
        uncertainty = F.softplus(self.uncertainty_head(tokens).squeeze(2))
        if self.use_uncertainty:
            uncertainty = uncertainty + external_uncertainty
        else:
            uncertainty = uncertainty.new_zeros(uncertainty.shape)

        conflict_scale = F.softplus(self.conflict_scale_logit)
        reliability = evidence - uncertainty.log1p()
        if self.use_conflict:
            reliability = reliability - conflict_scale * conflict

        # Bounded recovery weight and smoothed observed-branch weights (Eq. 28-29).
        if count == 4:
            recovery_prob = torch.sigmoid(reliability[:, 3])
            recovery_weight = self.min_recovery_weight + (
                self.max_recovery_weight - self.min_recovery_weight
            ) * recovery_prob
            base_prob = torch.softmax(reliability[:, :3], dim=1)
            floor = self.base_branch_floor
            base_prob = floor + (1.0 - 3.0 * floor) * base_prob
            weights = torch.cat(
                [
                    (1.0 - recovery_weight).unsqueeze(1) * base_prob,
                    recovery_weight.unsqueeze(1),
                ],
                dim=1,
            )
        else:
            weights = torch.softmax(reliability, dim=1)
            if count == 3 and self.base_branch_floor > 0.0:
                floor = self.base_branch_floor
                weights = floor + (1.0 - 3.0 * floor) * weights

        # Weighted fusion and identity-axis restandardization (Eq. 30-31).
        fused = (calibrated * weights.unsqueeze(1)).sum(dim=2)
        if self.use_calibration:
            fused = fused - fused.mean(dim=1, keepdim=True)
            fused = (
                self.temperature
                * fused
                / fused.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-4)
            )

        return {
            "fused_scores": fused,
            "calibrated_scores": calibrated,
            "weights": weights,
            "evidence": evidence,
            "uncertainty": uncertainty,
            "conflict": conflict,
            "calibration_scale": scale,
            "conflict_scale": conflict_scale,
        }


CUEF = ConflictAwareUncertaintyEvidentialFusion
