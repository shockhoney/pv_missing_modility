"""GCFR: Paired-Gallery-Conditioned Feature Recovery.

Implements Section 3.2 (Equations 1-19 and Equation 32) of GRF-Net, unifying:
  1. Shared Identity Alignment & Identity-Prior Estimation (Section 3.2.1),
  2. Structure-Conditioned Coarse Feature Recovery with 4-way selective state
     space scanning and role-attention aggregation (Section 3.2.2), and
  3. Top-K Candidate-Prior-Guided Residual Refinement (Section 3.2.3).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.analytic_cca import RegularizedSharedIdentityProjector


def _zero_linear(layer: nn.Linear) -> None:
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


def compute_identity_templates(
    features: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute L2-normalized per-identity mean templates sorted by label."""
    labels = labels.to(device=features.device, dtype=torch.long)
    identities = labels.unique(sorted=True)
    templates = torch.stack(
        [features[labels == identity].mean(dim=0) for identity in identities]
    )
    return F.normalize(templates, dim=1), identities


class SharedIdentityAlignment(nn.Module):
    """CCA-initialized cross-modal shared identity projection (Section 3.2.1, Eq. 1).

    Maps a global feature ``f_a`` via a regularized CCA base projection ``z_a^0``
    and a zero-initialized learnable nonlinear residual ``R_a(z_a^0)`` into the
    L2-normalized shared identity representation ``s_a``.
    """

    def __init__(self, input_dim: int, shared_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.shared_dim = int(shared_dim)
        self.base = nn.Linear(input_dim, shared_dim)
        self.residual = nn.Sequential(
            nn.Linear(shared_dim, shared_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(shared_dim, shared_dim),
        )
        _zero_linear(self.residual[-1])
        self.register_buffer("initial_weight", torch.zeros(shared_dim, input_dim))
        self.register_buffer("initial_bias", torch.zeros(shared_dim))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def initialize_from_cca(
        self, projector: RegularizedSharedIdentityProjector, modality: str
    ) -> None:
        """Initialize the fixed base projection from a fitted regularized CCA."""
        if not bool(projector.fitted.item()):
            raise RuntimeError("Regularized CCA must be fitted before initialization")
        if modality == "palm":
            mean, projection = projector.palm_mean, projector.palm_projection
        elif modality == "vein":
            mean, projection = projector.vein_mean, projector.vein_projection
        else:
            raise ValueError(f"Unsupported modality: {modality}")

        projection = projection[:, : self.shared_dim]
        weight = projection.transpose(0, 1).to(self.base.weight)
        bias = (-(mean.to(weight) @ projection.to(weight))).squeeze(0)
        self.base.weight.copy_(weight)
        self.base.bias.copy_(bias)
        self.initial_weight.copy_(weight)
        self.initial_bias.copy_(bias)
        self.initialized.fill_(True)

    def forward_raw(self, features: torch.Tensor) -> torch.Tensor:
        """Return unnormalized shared representation ``z_a^0 + R_a(z_a^0)``."""
        base_shared = self.base(features)
        return base_shared + self.residual(base_shared)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized shared representation ``s_a`` (Eq. 1)."""
        return F.normalize(self.forward_raw(features), dim=1)

    def anchor_loss(self) -> torch.Tensor:
        if not bool(self.initialized.item()):
            raise RuntimeError("SharedIdentityAlignment has not been CCA-initialized")
        return F.mse_loss(self.base.weight, self.initial_weight) + F.mse_loss(
            self.base.bias, self.initial_bias
        )


class GatedFeedForward(nn.Module):
    """SiLU-gated feed-forward network (GFFN) used after 4-way SSM scanning."""

    def __init__(self, dim: int, expansion: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        hidden = dim * expansion
        self.norm = nn.LayerNorm(dim)
        self.input = nn.Linear(dim, hidden * 2)
        self.output = nn.Linear(hidden, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        content, gate = self.input(self.norm(values)).chunk(2, dim=-1)
        return values + self.dropout(self.output(content * F.silu(gate)))


class ConditionedSelectiveScan2D(nn.Module):
    """Shared-conditioned four-directional 2D selective state-space mixer (Eq. 7-8).

    Scans a ``7 x 7`` spatial token sequence along forward/backward rows and
    forward/backward columns using condition-modulated decay and output gates,
    then aggregates the four restored streams with softmax weights conditioned
    on ``c_a``.
    """

    def __init__(self, dim: int, condition_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.dim = int(dim)
        self.norm = nn.LayerNorm(dim)
        self.local = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.input_projection = nn.Linear(dim, dim * 3)
        self.condition_projection = nn.Linear(condition_dim, dim * 2)
        self.direction_weights = nn.Linear(condition_dim, 4)
        self.output_projection = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.feed_forward = GatedFeedForward(dim, expansion=2, dropout=dropout)

    def _scan(self, sequence: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        value, decay_in, output_in = self.input_projection(sequence).chunk(3, dim=-1)
        cond_decay, cond_output = self.condition_projection(condition).chunk(2, dim=-1)
        decay = 0.5 + 0.49 * torch.sigmoid(decay_in + cond_decay.unsqueeze(1))
        output_gate = torch.sigmoid(output_in + cond_output.unsqueeze(1))
        value = torch.tanh(value)

        prefix = torch.cumprod(decay, dim=1)
        innovations = (1.0 - decay) * value / prefix.clamp_min(1e-20)
        state = prefix * torch.cumsum(innovations, dim=1)
        return output_gate * state + (1.0 - output_gate) * value

    @staticmethod
    def _ordered_sequences(grid: torch.Tensor) -> list[torch.Tensor]:
        row = grid.flatten(1, 2)
        column = grid.transpose(1, 2).flatten(1, 2)
        return [row, row.flip(1), column, column.flip(1)]

    @staticmethod
    def _restore(
        sequence: torch.Tensor, direction: int, height: int, width: int
    ) -> torch.Tensor:
        if direction == 0:
            return sequence.reshape(sequence.size(0), height, width, -1)
        if direction == 1:
            return sequence.flip(1).reshape(sequence.size(0), height, width, -1)
        if direction == 2:
            return sequence.reshape(sequence.size(0), width, height, -1).transpose(1, 2)
        return (
            sequence.flip(1)
            .reshape(sequence.size(0), width, height, -1)
            .transpose(1, 2)
        )

    def forward(
        self,
        tokens: torch.Tensor,
        condition: torch.Tensor,
        height: int = 7,
        width: int = 7,
    ) -> torch.Tensor:
        if tokens.size(1) != height * width:
            raise ValueError(
                f"Expected {height * width} spatial tokens, got {tokens.size(1)}"
            )
        normalized = self.norm(tokens)
        grid = normalized.reshape(tokens.size(0), height, width, self.dim)
        local = self.local(grid.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        grid = grid + local

        restored = [
            self._restore(self._scan(seq, condition), idx, height, width)
            for idx, seq in enumerate(self._ordered_sequences(grid))
        ]
        weights = torch.softmax(self.direction_weights(condition), dim=1)
        aggregated = sum(
            weights[:, idx, None, None, None] * stream
            for idx, stream in enumerate(restored)
        )
        updated = tokens + self.dropout(self.output_projection(aggregated.flatten(1, 2)))
        return self.feed_forward(updated)


class StructureConditionedEncoder(nn.Module):
    """Spatial structure encoding with shared-component suppression (Section 3.2.2).

    Implements Equations (4)-(10):
      - Multi-scale depthwise stem (1x1 + dilated 3x3 d=1,2) -> ``T_a``,
      - Shared-component suppression via common queries and gating -> ``U_a``,
      - Four-directional conditioned state-space scanning + GFFN -> ``V_a``,
      - Role-attention + Transformer RoleMixer -> structure tokens ``H_a`` and
        L2-normalized modality-specific representation ``q_a``.
    """

    def __init__(
        self,
        input_dim: int = 256,
        shared_dim: int = 192,
        model_dim: int = 128,
        heads: int = 4,
        role_queries: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.role_queries_count = int(role_queries)
        self.spatial_projection = nn.Conv2d(input_dim, model_dim, kernel_size=1)
        self.local_three = nn.Conv2d(
            model_dim, model_dim, kernel_size=3, padding=1, groups=model_dim
        )
        self.local_dilated = nn.Conv2d(
            model_dim,
            model_dim,
            kernel_size=3,
            padding=2,
            dilation=2,
            groups=model_dim,
        )
        self.shared_projection = nn.Linear(shared_dim, model_dim)
        self.modality_embedding = nn.Parameter(torch.empty(2, model_dim))
        self.common_queries = nn.Parameter(torch.empty(1, role_queries, model_dim))
        self.role_queries = nn.Parameter(torch.empty(1, role_queries, model_dim))

        self.shared_to_spatial = nn.MultiheadAttention(
            model_dim, heads, dropout=dropout, batch_first=True
        )
        self.spatial_to_common = nn.MultiheadAttention(
            model_dim, heads, dropout=dropout, batch_first=True
        )
        self.common_gate = nn.Sequential(
            nn.Linear(model_dim * 2, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
            nn.Sigmoid(),
        )
        self.token_norm = nn.LayerNorm(model_dim)
        self.state_space = ConditionedSelectiveScan2D(model_dim, model_dim, dropout)
        self.role_attention = nn.MultiheadAttention(
            model_dim, heads, dropout=dropout, batch_first=True
        )
        role_block = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.role_mixer = nn.TransformerEncoder(
            role_block,
            num_layers=1,
            norm=nn.LayerNorm(model_dim),
            enable_nested_tensor=False,
        )
        self.specific_head = nn.Linear(model_dim, model_dim)

        nn.init.trunc_normal_(self.modality_embedding, std=0.02)
        nn.init.trunc_normal_(self.common_queries, std=0.02)
        nn.init.trunc_normal_(self.role_queries, std=0.02)

    def forward(
        self, spatial: torch.Tensor, shared: torch.Tensor, modality_index: int
    ) -> dict[str, torch.Tensor]:
        height, width = spatial.shape[-2], spatial.shape[-1]
        projected = self.spatial_projection(
            spatial.to(dtype=self.spatial_projection.weight.dtype)
        )
        projected = projected + self.local_three(projected) + self.local_dilated(projected)
        tokens = projected.flatten(2).transpose(1, 2)

        # Shared condition vector c_a = W_s s_a + e_a.
        condition = (
            self.shared_projection(shared)
            + self.modality_embedding[modality_index].unsqueeze(0)
        )

        # Shared-component suppression (Eq. 4-6).
        common_q = self.common_queries.expand(tokens.size(0), -1, -1) + condition.unsqueeze(1)
        common_latents, _ = self.shared_to_spatial(
            common_q, tokens, tokens, need_weights=False
        )
        common_context, _ = self.spatial_to_common(
            tokens, common_latents, common_latents, need_weights=False
        )
        gate = self.common_gate(torch.cat([tokens, common_context], dim=-1))
        suppressed = self.token_norm(tokens - gate * common_context)

        # Four-directional state-space spatial context modeling (Eq. 7-8).
        contextual = self.state_space(suppressed, condition, height=height, width=width)

        # Role-attention aggregation into structure tokens H_a and specific q_a (Eq. 9-10).
        role_q = self.role_queries.expand(tokens.size(0), -1, -1) + condition.unsqueeze(1)
        role_latents, _ = self.role_attention(
            role_q, contextual, contextual, need_weights=False
        )
        structure_tokens = self.role_mixer(role_latents)
        specific = F.normalize(self.specific_head(structure_tokens.mean(dim=1)), dim=1)

        return {
            "structure_tokens": structure_tokens,
            "specific": specific,
            "orthogonal_reference": F.normalize(condition, dim=1),
            "common_latents": common_latents,
            "spatial_context": contextual,
        }


class CoarseRecoveryDecoder(nn.Module):
    """Coarse feature recovery decoder ``D_c`` (Section 3.2.2, Eq. 13).

    Combines query structure tokens ``H_a``, shared representation ``s_a``, and
    full-posterior-weighted target-modality priors ``(f_tilde_t, q_tilde_t)`` to
    predict coarse recovered feature ``f_t^c``, coarse specific feature ``q_t^c``,
    and coarse log-variance ``l_t^c``.
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        shared_dim: int = 192,
        model_dim: int = 128,
        layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        query_tokens: int = 4,
    ) -> None:
        super().__init__()
        self.shared_projection = nn.Linear(shared_dim, model_dim)
        self.target_embedding_projection = nn.Linear(embedding_dim, model_dim)
        self.target_specific_projection = nn.Linear(model_dim, model_dim)
        self.direction_embedding = nn.Parameter(torch.empty(2, 1, model_dim))
        self.missing_token = nn.Parameter(torch.empty(1, 1, model_dim))
        self.queries = nn.Parameter(torch.empty(1, query_tokens, model_dim))

        block = nn.TransformerDecoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            block, num_layers=layers, norm=nn.LayerNorm(model_dim)
        )
        self.coarse_residual = nn.Linear(model_dim, embedding_dim)
        self.specific_head = nn.Linear(model_dim, model_dim)
        self.log_variance_head = nn.Linear(model_dim, 1)
        self.residual_logit = nn.Parameter(torch.tensor(math.log(0.1 / 0.9)))

        nn.init.trunc_normal_(self.direction_embedding, std=0.02)
        nn.init.trunc_normal_(self.missing_token, std=0.02)
        nn.init.trunc_normal_(self.queries, std=0.02)
        _zero_linear(self.coarse_residual)
        nn.init.constant_(self.log_variance_head.bias, -2.0)

    def forward(
        self,
        structure_tokens: torch.Tensor,
        shared: torch.Tensor,
        target_feature_prior: torch.Tensor,
        target_specific_prior: torch.Tensor,
        direction: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = structure_tokens.size(0)
        shared_token = self.shared_projection(shared).unsqueeze(1)
        prior_feature_token = self.target_embedding_projection(
            target_feature_prior
        ).unsqueeze(1)
        prior_specific_token = self.target_specific_projection(
            target_specific_prior
        ).unsqueeze(1)
        memory = torch.cat(
            [structure_tokens, shared_token, prior_feature_token, prior_specific_token],
            dim=1,
        )
        queries = (
            self.queries.expand(batch, -1, -1)
            + self.direction_embedding[direction].unsqueeze(0)
            + self.missing_token
        )
        decoded = self.decoder(queries, memory).mean(dim=1)
        scale = torch.sigmoid(self.residual_logit)
        coarse_feature = F.normalize(
            target_feature_prior + scale * self.coarse_residual(decoded), dim=1
        )
        coarse_specific = F.normalize(self.specific_head(decoded), dim=1)
        coarse_log_var = self.log_variance_head(decoded).squeeze(1).clamp(-6.0, 2.0)
        return coarse_feature, coarse_specific, coarse_log_var


class CandidateResidualRefiner(nn.Module):
    """Top-K candidate-prior-guided residual refinement ``D_ref`` (Section 3.2.3).

    Implements Equations (14)-(16): constructs candidate feature and specific
    tokens enriched with posterior weight, log-weight, rank, and direction
    context, then predicts target-specific representation ``q_hat_t``, feature
    residual ``Delta f_t``, and log-variance correction ``Delta l_t`` via
    two-level cross-attention.
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        shared_dim: int = 192,
        model_dim: int = 128,
        heads: int = 4,
        role_queries: int = 4,
        topk_candidates: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.model_dim = int(model_dim)
        self.role_queries_count = int(role_queries)
        self.topk_candidates = int(topk_candidates)

        self.shared_projection = nn.Linear(shared_dim, model_dim)
        self.available_projection = nn.Linear(embedding_dim, model_dim)
        self.candidate_feature_projection = nn.Linear(embedding_dim, model_dim)
        self.candidate_specific_projection = nn.Linear(model_dim, model_dim)
        self.score_projection = nn.Linear(3, model_dim)

        self.rank_embedding = nn.Parameter(torch.empty(topk_candidates, model_dim))
        self.direction_embedding = nn.Parameter(torch.empty(2, model_dim))
        self.specific_queries = nn.Parameter(torch.empty(1, role_queries, model_dim))
        self.residual_queries = nn.Parameter(torch.empty(1, role_queries, model_dim))

        self.stage_one_attention = nn.MultiheadAttention(
            model_dim, heads, dropout=dropout, batch_first=True
        )
        self.stage_two_attention = nn.MultiheadAttention(
            model_dim, heads, dropout=dropout, batch_first=True
        )
        stage_one_block = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        stage_two_block = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.stage_one_mixer = nn.TransformerEncoder(
            stage_one_block,
            num_layers=1,
            norm=nn.LayerNorm(model_dim),
            enable_nested_tensor=False,
        )
        self.stage_two_mixer = nn.TransformerEncoder(
            stage_two_block,
            num_layers=1,
            norm=nn.LayerNorm(model_dim),
            enable_nested_tensor=False,
        )

        self.specific_head = nn.Linear(model_dim, model_dim)
        self.feature_residual = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, model_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim * 2, embedding_dim),
        )
        self.log_variance_delta = nn.Linear(model_dim, 1)

        _zero_linear(self.feature_residual[-1])
        _zero_linear(self.log_variance_delta)
        for parameter in (
            self.rank_embedding,
            self.direction_embedding,
            self.specific_queries,
            self.residual_queries,
        ):
            nn.init.trunc_normal_(parameter, std=0.02)

    def _candidate_tokens(
        self,
        target_embeddings: torch.Tensor,
        target_specific: torch.Tensor,
        candidate_weights: torch.Tensor,
        direction: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Construct candidate tokens ``u_k^f`` and ``u_k^q`` (Eq. 14-15)."""
        batch, count, _ = target_embeddings.shape
        rank = torch.arange(count, device=target_embeddings.device)
        rank_fraction = rank.to(target_embeddings.dtype) / max(1, count - 1)
        score_features = torch.stack(
            [
                candidate_weights,
                candidate_weights.clamp_min(1e-8).log(),
                rank_fraction.unsqueeze(0).expand(batch, -1),
            ],
            dim=-1,
        )
        context = (
            self.score_projection(score_features)
            + self.rank_embedding[:count].unsqueeze(0)
            + self.direction_embedding[direction].view(1, 1, -1)
        )
        return (
            self.candidate_feature_projection(target_embeddings) + context,
            self.candidate_specific_projection(target_specific) + context,
        )

    def forward(
        self,
        structure_tokens: torch.Tensor,
        shared: torch.Tensor,
        available_embedding: torch.Tensor,
        target_embeddings: torch.Tensor,
        target_specific: torch.Tensor,
        candidate_weights: torch.Tensor,
        candidate_keep: torch.Tensor,
        direction: int,
    ) -> dict[str, torch.Tensor]:
        """Predict candidate-guided refinement ``(Delta f_t, q_hat_t, Delta l_t)``."""
        feature_tokens, specific_tokens = self._candidate_tokens(
            target_embeddings, target_specific, candidate_weights, direction
        )
        shared_token = self.shared_projection(shared).unsqueeze(1)
        direction_token = self.direction_embedding[direction].view(1, 1, -1)
        batch = shared.size(0)
        candidate_padding = ~candidate_keep

        # Level 1 cross-attention: estimate target-modality specific representation.
        stage_one_q = (
            self.specific_queries.expand(batch, -1, -1) + shared_token + direction_token
        )
        stage_one_mem = torch.cat(
            [structure_tokens, shared_token, specific_tokens, feature_tokens], dim=1
        )
        fixed_prefix = structure_tokens.size(1) + 1
        stage_one_pad = torch.cat(
            [
                torch.zeros(batch, fixed_prefix, dtype=torch.bool, device=shared.device),
                candidate_padding,
                candidate_padding,
            ],
            dim=1,
        )
        stage_one, _ = self.stage_one_attention(
            stage_one_q,
            stage_one_mem,
            stage_one_mem,
            key_padding_mask=stage_one_pad,
            need_weights=False,
        )
        stage_one = self.stage_one_mixer(stage_one + stage_one_q)
        predicted_specific = F.normalize(
            self.specific_head(stage_one.mean(dim=1)), dim=1
        )

        # Level 2 cross-attention: predict feature residual and log-variance delta.
        available_token = self.available_projection(available_embedding).unsqueeze(1)
        stage_two_q = (
            self.residual_queries.expand(batch, -1, -1)
            + predicted_specific.unsqueeze(1)
            + direction_token
        )
        stage_two_mem = torch.cat(
            [stage_one, shared_token, available_token, feature_tokens], dim=1
        )
        stage_two_pad = torch.cat(
            [
                torch.zeros(
                    batch, stage_one.size(1) + 2, dtype=torch.bool, device=shared.device
                ),
                candidate_padding,
            ],
            dim=1,
        )
        stage_two, _ = self.stage_two_attention(
            stage_two_q,
            stage_two_mem,
            stage_two_mem,
            key_padding_mask=stage_two_pad,
            need_weights=False,
        )
        stage_two = self.stage_two_mixer(stage_two + stage_two_q)
        pooled = stage_two.mean(dim=1)

        return {
            "feature_delta": self.feature_residual(pooled),
            "predicted_specific": predicted_specific,
            "log_variance_delta": self.log_variance_delta(pooled).squeeze(1),
            "stage_one_tokens": stage_one,
            "stage_two_tokens": stage_two,
        }


class PairedGalleryConditionedRecovery(nn.Module):
    """Unified GCFR module combining SA, SE + coarse recovery, and RR (Section 3.2).

    Args:
        input_dim: Modality encoder global/spatial feature dimension ``D`` (256).
        shared_dim: Shared identity representation dimension (192).
        specific_dim: Modality-specific structure dimension ``d_h`` (128).
        coarse_layers: Number of Transformer decoder layers in ``D_c`` (2).
        num_heads: Attention head count across GCFR submodules (4).
        role_queries: Number of common/role queries (4).
        topk_candidates: Number of top gallery candidates ``K`` for refinement (5).
        dropout: Dropout rate for GCFR submodules (0.1).
        retrieval_dropout: Training-only uniform-posterior replacement rate (0.10).
        candidate_dropout: Training-only Top-K candidate dropout rate (0.20).
        max_refinement: Upper bound ``alpha_max`` on candidate residual scale (0.25).
        max_proxy_identities: Capacity for training-time shared identity proxies.
        use_shared_alignment: Enable Shared Alignment (SA, Section 3.2.1).
        use_structure_encoding: Enable Structure Encoding (SE, Section 3.2.2).
        use_residual_refinement: Enable Residual Refinement (RR, Section 3.2.3).
    """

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
        max_proxy_identities: int = 512,
        use_shared_alignment: bool = True,
        use_structure_encoding: bool = True,
        use_residual_refinement: bool = True,
    ) -> None:
        super().__init__()
        if topk_candidates < 2:
            raise ValueError("topk_candidates must be at least 2")
        if not 0.0 <= retrieval_dropout < 1.0:
            raise ValueError("retrieval_dropout must be in [0, 1)")
        if not 0.0 <= candidate_dropout < 1.0:
            raise ValueError("candidate_dropout must be in [0, 1)")
        if not 0.0 < max_refinement <= 1.0:
            raise ValueError("max_refinement must be in (0, 1]")

        self.input_dim = int(input_dim)
        self.shared_dim = int(shared_dim)
        self.specific_dim = int(specific_dim)
        self.role_queries = int(role_queries)
        self.topk_candidates = int(topk_candidates)
        self.retrieval_dropout = float(retrieval_dropout)
        self.candidate_dropout = float(candidate_dropout)
        self.max_refinement = float(max_refinement)
        self.max_proxy_identities = int(max_proxy_identities)
        self.use_shared_alignment = bool(use_shared_alignment)
        self.use_structure_encoding = bool(use_structure_encoding)
        self.use_residual_refinement = bool(use_residual_refinement)

        # 1. Shared identity alignment (SA).
        self.palm_alignment = SharedIdentityAlignment(input_dim, shared_dim, dropout)
        self.vein_alignment = SharedIdentityAlignment(input_dim, shared_dim, dropout)

        # 2. Structure encoding (SE) and coarse recovery decoder (D_c).
        self.structure_encoder = (
            StructureConditionedEncoder(
                input_dim=input_dim,
                shared_dim=shared_dim,
                model_dim=specific_dim,
                heads=num_heads,
                role_queries=role_queries,
                dropout=dropout,
            )
            if self.use_structure_encoding
            else None
        )
        self.coarse_decoder = CoarseRecoveryDecoder(
            embedding_dim=input_dim,
            shared_dim=shared_dim,
            model_dim=specific_dim,
            layers=coarse_layers,
            heads=num_heads,
            dropout=dropout,
            query_tokens=role_queries,
        )

        # 3. Top-K candidate-prior-guided residual refinement (RR / D_ref).
        if self.use_residual_refinement:
            self.residual_refiner = CandidateResidualRefiner(
                embedding_dim=input_dim,
                shared_dim=shared_dim,
                model_dim=specific_dim,
                heads=num_heads,
                role_queries=role_queries,
                topk_candidates=topk_candidates,
                dropout=dropout,
            )
            self.refinement_logit = nn.Parameter(torch.tensor(math.log(0.1 / 0.9)))
        else:
            self.residual_refiner = None
            self.register_parameter("refinement_logit", None)

        # Training-time shared identity proxies and cycle-consistency heads.
        self.identity_proxies = nn.Parameter(
            torch.empty(self.max_proxy_identities, shared_dim)
        )
        nn.init.normal_(self.identity_proxies, std=0.02)
        self.register_buffer(
            "active_identity_labels",
            torch.full((self.max_proxy_identities,), -1, dtype=torch.long),
        )
        self.register_buffer("active_identity_count", torch.tensor(0, dtype=torch.long))
        hidden = max(specific_dim, input_dim // 2)
        self.cycle_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(input_dim, hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, input_dim),
                )
                for _ in range(2)
            ]
        )

    @staticmethod
    def resolve_direction(available_modality: str) -> tuple[str, int]:
        """Return ``(target_modality, direction_index)`` for an observed modality."""
        if available_modality == "palm":
            return "vein", 0
        if available_modality == "vein":
            return "palm", 1
        raise ValueError(f"Unsupported modality: {available_modality}")

    def alignment(self, modality: str) -> SharedIdentityAlignment:
        if modality == "palm":
            return self.palm_alignment
        if modality == "vein":
            return self.vein_alignment
        raise ValueError(f"Unsupported modality: {modality}")

    @torch.no_grad()
    def initialize_from_cca(
        self, projector: RegularizedSharedIdentityProjector
    ) -> None:
        """Initialize both modalities' shared base projections from fitted CCA."""
        if not self.use_shared_alignment:
            return
        self.palm_alignment.initialize_from_cca(projector, "palm")
        self.vein_alignment.initialize_from_cca(projector, "vein")

    @torch.no_grad()
    def initialize_identity_proxies(
        self, palm: torch.Tensor, vein: torch.Tensor, labels: torch.Tensor
    ) -> None:
        """Initialize training-time shared identity prototypes."""
        identities = labels.long().unique(sorted=True)
        if identities.numel() > self.max_proxy_identities:
            raise ValueError("Training identities exceed max_proxy_identities capacity")
        self.active_identity_labels.fill_(-1)
        self.active_identity_labels[: identities.numel()].copy_(identities)
        self.active_identity_count.fill_(identities.numel())
        if not self.use_shared_alignment:
            self.identity_proxies[: identities.numel()].zero_()
            return
        joint = F.normalize(
            self.palm_alignment(palm) + self.vein_alignment(vein), dim=1
        )
        templates, template_labels = compute_identity_templates(joint, labels)
        if not torch.equal(template_labels, identities):
            raise ValueError("Proxy identity ordering mismatch")
        self.identity_proxies[: identities.numel()].copy_(templates)

    def proxy_logits(
        self, shared: torch.Tensor, labels: torch.Tensor, temperature: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute training-time identity-proxy classification logits."""
        count = int(self.active_identity_count.item())
        if count < 1:
            raise RuntimeError("Identity proxies have not been initialized")
        identity_labels = self.active_identity_labels[:count]
        targets = torch.searchsorted(identity_labels, labels.long())
        if not torch.equal(identity_labels[targets], labels.long()):
            raise ValueError("Batch contains an identity outside the proxy table")
        proxies = F.normalize(self.identity_proxies[:count], dim=1)
        logits = F.normalize(shared, dim=1) @ proxies.t() / float(temperature)
        return logits, targets

    def encode(
        self, features: torch.Tensor, spatial: torch.Tensor, modality: str
    ) -> dict[str, torch.Tensor]:
        """Extract normalized global, shared, and structure/specific features."""
        embedding = F.normalize(features, dim=1)
        if self.use_shared_alignment:
            shared_raw = self.alignment(modality).forward_raw(features)
            shared = F.normalize(shared_raw, dim=1)
        else:
            shared_raw = features.new_zeros(features.size(0), self.shared_dim)
            shared = shared_raw

        if self.structure_encoder is None:
            zeros = features.new_zeros(features.size(0), self.specific_dim)
            return {
                "embedding": embedding,
                "shared_raw": shared_raw,
                "shared": shared,
                "structure_tokens": zeros.unsqueeze(1).expand(-1, self.role_queries, -1),
                "specific": zeros,
                "orthogonal_reference": zeros,
            }

        modality_index = 0 if modality == "palm" else 1
        structured = self.structure_encoder(spatial, shared, modality_index)
        return {
            "embedding": embedding,
            "shared_raw": shared_raw,
            "shared": shared,
            **structured,
        }

    @torch.no_grad()
    def build_gallery_memory(
        self, gallery: dict[str, torch.Tensor], chunk_size: int = 256
    ) -> dict[str, torch.Tensor]:
        """Construct fixed paired-gallery identity templates (Section 3.1)."""
        labels = gallery["labels"].long()
        memory: dict[str, torch.Tensor] = {"labels": labels.unique(sorted=True)}
        for modality in ("palm", "vein"):
            encoded = {"embedding": [], "shared": [], "specific": []}
            for start in range(0, labels.numel(), chunk_size):
                stop = min(start + chunk_size, labels.numel())
                out = self.encode(
                    gallery[modality][start:stop],
                    gallery[f"{modality}_spatial"][start:stop],
                    modality,
                )
                for key in encoded:
                    encoded[key].append(out[key])
            for key, chunks in encoded.items():
                templates, template_labels = compute_identity_templates(
                    torch.cat(chunks), labels
                )
                if not torch.equal(template_labels, memory["labels"]):
                    raise ValueError("Gallery identity order differs across modalities")
                memory[f"{modality}_{key}"] = templates
        return memory

    @staticmethod
    def observed_branch_scores(
        available: dict[str, torch.Tensor],
        available_modality: str,
        target_modality: str,
        memory: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute the three observed-modality matching branches ``r_0(y)`` (Eq. 2)."""
        return torch.stack(
            [
                available["embedding"] @ memory[f"{available_modality}_embedding"].t(),
                available["shared"] @ memory[f"{available_modality}_shared"].t(),
                available["shared"] @ memory[f"{target_modality}_shared"].t(),
            ],
            dim=2,
        )

    def _candidate_keep_mask(
        self, batch: int, count: int, device: torch.device
    ) -> torch.Tensor:
        keep = torch.ones(batch, count, dtype=torch.bool, device=device)
        if self.training and self.candidate_dropout > 0.0:
            keep = torch.rand(batch, count, device=device) >= self.candidate_dropout
            keep[:, 0] = True
        return keep

    def recover_coarse(
        self,
        available: dict[str, torch.Tensor],
        posterior: torch.Tensor,
        target_modality: str,
        direction: int,
        memory: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Full-posterior weighted priors and coarse recovery ``D_c`` (Eq. 11-13)."""
        posterior_used = posterior
        drop_mask = torch.zeros(
            posterior.size(0), dtype=torch.bool, device=posterior.device
        )
        if self.training and self.retrieval_dropout > 0.0:
            drop_mask = (
                torch.rand(posterior.size(0), device=posterior.device)
                < self.retrieval_dropout
            )
            uniform = torch.full_like(posterior, 1.0 / posterior.size(1))
            posterior_used = torch.where(drop_mask.unsqueeze(1), uniform, posterior)

        feature_prior = posterior_used @ memory[f"{target_modality}_embedding"]
        specific_prior = posterior_used @ memory[f"{target_modality}_specific"]
        coarse_feature, coarse_specific, coarse_log_var = self.coarse_decoder(
            available["structure_tokens"],
            available["shared"],
            feature_prior,
            specific_prior,
            direction,
        )
        return {
            "feature_prior": feature_prior,
            "specific_prior": specific_prior,
            "coarse_feature": coarse_feature,
            "coarse_specific": coarse_specific,
            "coarse_log_variance": coarse_log_var,
            "retrieval_drop_mask": drop_mask,
            "retrieval_dropout_fraction": drop_mask.float().mean(),
        }

    def refine_with_candidates(
        self,
        available: dict[str, torch.Tensor],
        coarse_feature: torch.Tensor,
        coarse_specific: torch.Tensor,
        coarse_log_variance: torch.Tensor,
        posterior: torch.Tensor,
        target_modality: str,
        direction: int,
        memory: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Top-K candidate residual refinement ``D_ref`` (Eq. 14-19)."""
        batch = coarse_feature.size(0)
        if self.residual_refiner is None:
            zeros = coarse_feature.new_zeros(batch)
            return {
                "recovered_feature": coarse_feature,
                "predicted_specific": coarse_specific,
                "log_variance": coarse_log_variance,
                "uncertainty_variance": coarse_log_variance.exp(),
                "refinement_scale": zeros,
                "candidate_keep_fraction": zeros.new_zeros(()),
            }

        count = min(self.topk_candidates, posterior.size(1))
        top_values, top_indices = posterior.topk(count, dim=1)
        target_embeddings = memory[f"{target_modality}_embedding"][top_indices]
        target_specific = memory[f"{target_modality}_specific"][top_indices]

        candidate_keep = self._candidate_keep_mask(batch, count, posterior.device)
        candidate_weights = top_values.masked_fill(~candidate_keep, 0.0)
        candidate_weights = candidate_weights / candidate_weights.sum(
            dim=1, keepdim=True
        ).clamp_min(1e-8)

        refinement = self.residual_refiner(
            available["structure_tokens"],
            available["shared"],
            available["embedding"],
            target_embeddings,
            target_specific,
            candidate_weights,
            candidate_keep,
            direction,
        )
        alpha = self.max_refinement * torch.sigmoid(self.refinement_logit)
        recovered = F.normalize(
            coarse_feature + alpha * refinement["feature_delta"], dim=1
        )
        log_variance = (
            coarse_log_variance + 0.1 * refinement["log_variance_delta"]
        ).clamp(-6.0, 2.0)

        return {
            "recovered_feature": recovered,
            "predicted_specific": refinement["predicted_specific"],
            "log_variance": log_variance,
            "uncertainty_variance": log_variance.exp(),
            "refinement_scale": alpha.expand(batch),
            "candidate_indices": top_indices,
            "candidate_weights": candidate_weights,
            "candidate_keep_fraction": candidate_keep.float().mean(),
            "stage_one_tokens": refinement["stage_one_tokens"],
            "stage_two_tokens": refinement["stage_two_tokens"],
        }

    def cycle_reconstruct(
        self, recovered_target: torch.Tensor, direction: int
    ) -> torch.Tensor:
        """Map recovered target feature back toward the observed modality space."""
        return F.normalize(self.cycle_heads[direction](recovered_target), dim=1)

    @staticmethod
    def orthogonality_loss(available: dict[str, torch.Tensor]) -> torch.Tensor:
        """Per-sample squared cosine orthogonality penalty (Eq. 32)."""
        return F.cosine_similarity(
            available["specific"], available["orthogonal_reference"], dim=1
        ).square()

    def anchor_loss(self) -> torch.Tensor:
        if not self.use_shared_alignment:
            return next(self.parameters()).new_zeros(())
        return self.palm_alignment.anchor_loss() + self.vein_alignment.anchor_loss()


GCFR = PairedGalleryConditionedRecovery
