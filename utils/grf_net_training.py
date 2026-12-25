"""Training strategy, losses, and orchestration for GRF-Net (Paper Section 3.4)."""

from __future__ import annotations

import copy
import math
import os
import time

import torch
import torch.nn.functional as F

from models.grf_net import (
    ABLATION_PRESETS,
    ARCHITECTURE_VERSION,
    METHOD_NAME,
    MODULE_NAMES,
    GRFNet,
)
from utils.analytic_cca import RegularizedSharedIdentityProjector
from utils.checkpoint import load_encoder_from_checkpoint
from utils.checkpoint_io import file_sha256, safe_torch_load, save_checkpoint_atomic
from utils.evaluation import score_matrix_metrics
from utils.grf_net_feature_extraction import load_or_extract_paired_spatial_cache
from utils.runtime import resolve_device, set_random_seed
from utils.scenarios import PALMPRINT_MISSING, PALMVEIN_MISSING
from utils.stable_differentiable_cca import deep_cca_loss, nr_dcca_loss


DIRECTIONS = (
    (PALMPRINT_MISSING, "vein", "palm"),
    (PALMVEIN_MISSING, "palm", "vein"),
)


def cpu_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu() for name, value in module.state_dict().items()}


def score_metrics(scores, candidate_labels, probe_labels):
    return score_matrix_metrics(
        scores.detach().float().cpu(),
        candidate_labels.detach().cpu(),
        probe_labels.detach().cpu(),
        topk=(1, 5),
        far_points=(1e-3, 1e-4),
        warn_far_resolution=False,
    )


def distribution_summary(values: torch.Tensor) -> dict[str, float]:
    values = values.detach().float()
    return {
        "mean": float(values.mean().item()),
        "std": float(values.std(unbiased=False).item()),
        "median": float(torch.quantile(values, 0.5).item()),
        "q90": float(torch.quantile(values, 0.9).item()),
        "q99": float(torch.quantile(values, 0.99).item()),
        "max": float(values.max().item()),
    }


def supervised_contrastive_loss(
    features: torch.Tensor, labels: torch.Tensor, temperature: float
) -> torch.Tensor:
    features = F.normalize(features, dim=1)
    logits = features @ features.t() / float(temperature)
    self_mask = torch.eye(features.size(0), dtype=torch.bool, device=features.device)
    positives = labels[:, None].eq(labels[None, :]) & ~self_mask
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    denominator = torch.exp(logits).masked_fill(self_mask, 0.0).sum(dim=1)
    log_probability = logits - denominator.clamp_min(1e-12).log().unsqueeze(1)
    return -(log_probability * positives).sum(dim=1).div(
        positives.sum(dim=1).clamp_min(1)
    ).mean()


def low_far_pauc_loss(
    scores: torch.Tensor,
    targets: torch.Tensor,
    margin: float,
    temperature: float,
    fractions: tuple[float, ...] = (0.01, 0.05),
) -> torch.Tensor:
    """Pair positives against the hardest negative score quantiles."""
    if scores.size(1) < 2:
        raise ValueError("pAUC loss requires at least two candidate identities")
    row = torch.arange(scores.size(0), device=scores.device)
    positives = scores[row, targets].unsqueeze(1)
    mask = F.one_hot(targets, scores.size(1)).bool()
    negatives = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
    losses = []
    available = scores.size(1) - 1
    for fraction in fractions:
        count = max(1, min(available, math.ceil(available * float(fraction))))
        hard_negatives = negatives.topk(count, dim=1).values
        violations = (hard_negatives - positives + float(margin)) / float(temperature)
        losses.append(F.softplus(violations).mean() * float(temperature))
    return torch.stack(losses).mean()


def hard_margin(scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    row = torch.arange(scores.size(0), device=scores.device)
    positive = scores[row, targets]
    negative = scores.masked_fill(
        F.one_hot(targets, scores.size(1)).bool(), torch.finfo(scores.dtype).min
    ).max(dim=1).values
    return positive - negative


def identity_balanced_batches(
    labels: torch.Tensor,
    identities_per_batch: int,
    instances: int,
    steps: int,
    generator: torch.Generator,
):
    labels = labels.cpu()
    identities = labels.unique(sorted=True)
    members = [
        torch.nonzero(labels == identity, as_tuple=False).flatten()
        for identity in identities
    ]
    for _ in range(steps):
        count = min(identities_per_batch, len(members))
        selected = torch.randperm(len(members), generator=generator)[:count]
        batch = []
        for identity_index in selected.tolist():
            values = members[identity_index]
            if values.numel() >= instances:
                choice = values[
                    torch.randperm(values.numel(), generator=generator)[:instances]
                ]
            else:
                choice = values[
                    torch.randint(values.numel(), (instances,), generator=generator)
                ]
            batch.append(choice)
        order = torch.randperm(count * instances, generator=generator)
        yield torch.cat(batch)[order]


def episodic_split(
    labels: torch.Tensor, generator: torch.Generator, gallery_fraction: float
) -> tuple[torch.Tensor, torch.Tensor]:
    gallery, query = [], []
    labels_cpu = labels.cpu()
    for identity in labels_cpu.unique(sorted=True).tolist():
        members = torch.nonzero(labels_cpu == identity, as_tuple=False).flatten()
        members = members[torch.randperm(members.numel(), generator=generator)]
        gallery_count = min(
            members.numel() - 2, max(1, round(members.numel() * gallery_fraction))
        )
        gallery.append(members[:gallery_count])
        query.append(members[gallery_count:])
    return torch.cat(gallery), torch.cat(query)


def select_rows(values: dict[str, torch.Tensor], indices: torch.Tensor, device):
    return {
        key: value[indices].to(device=device, non_blocking=True)
        for key, value in values.items()
    }


def to_device(values: dict[str, torch.Tensor], device):
    return {
        key: value.to(device=device, non_blocking=True)
        for key, value in values.items()
    }


def configure_stage(model: GRFNet, shared_only: bool) -> None:
    """Toggle trainable parameters between Stage 1 (SA) and Stage 2 (GCFR+CUEF)."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if shared_only:
        if model.gcfr.use_shared_alignment:
            for align in (model.gcfr.palm_alignment, model.gcfr.vein_alignment):
                for parameter in align.residual.parameters():
                    parameter.requires_grad_(True)
            model.gcfr.identity_proxies.requires_grad_(True)
        return

    for submodule in (
        model.gcfr.structure_encoder,
        model.gcfr.coarse_decoder,
        model.gcfr.residual_refiner,
        model.gcfr.cycle_heads,
        model.cuef,
    ):
        if submodule is not None:
            for parameter in submodule.parameters():
                parameter.requires_grad_(True)
    if model.gcfr.refinement_logit is not None:
        model.gcfr.refinement_logit.requires_grad_(True)


def directional_losses(
    output: dict[str, torch.Tensor],
    source_embedding: torch.Tensor,
    target_encoding: dict[str, torch.Tensor],
    target_embedding: torch.Tensor,
    target_indices: torch.Tensor,
    args,
) -> dict[str, torch.Tensor]:
    """Compute missing-direction recovery, ranking, and CUEF calibration losses."""
    cosine_error = 1.0 - F.cosine_similarity(
        output["recovered_feature"], target_embedding, dim=1
    )
    specific_error = 1.0 - F.cosine_similarity(
        output["predicted_specific"], target_encoding["specific"], dim=1
    )
    log_variance = output["log_variance"]
    reconstruction = (
        (torch.exp(-log_variance) * cosine_error + 0.5 * log_variance).mean()
        + specific_error.mean()
        + args.orthogonal_weight * output["orthogonality"].mean()
    )
    cycle = (
        1.0 - F.cosine_similarity(output["cycle"], source_embedding, dim=1)
    ).mean()
    identity = 0.5 * (
        F.cross_entropy(
            output["recovered_scores"] / args.identity_temperature,
            target_indices,
        )
        + F.cross_entropy(
            output["fused_scores"] / args.identity_temperature,
            target_indices,
        )
    )

    fused_margin = hard_margin(output["fused_scores"], target_indices)
    rank = F.relu(args.hard_margin - fused_margin).mean()

    # Stop-gradient CUEF targets from per-branch calibrated score margins (Sec. 3.4).
    calibrated = output["calibrated_branch_scores"]
    row = torch.arange(calibrated.size(0), device=calibrated.device)
    positives = calibrated[row, target_indices]
    negative_mask = F.one_hot(target_indices, calibrated.size(1)).bool().unsqueeze(2)
    negatives = calibrated.masked_fill(
        negative_mask, torch.finfo(calibrated.dtype).min
    ).max(dim=1).values
    branch_margins = positives - negatives

    target_weights = torch.softmax(
        branch_margins.detach() / args.evidence_target_temperature, dim=1
    )
    weight_alignment = F.kl_div(
        output["branch_weights"].clamp_min(1e-8).log(),
        target_weights,
        reduction="batchmean",
    )
    target_uncertainty = torch.sigmoid(
        -branch_margins.detach() / args.evidence_target_temperature
    )
    predicted_uncertainty = output["fusion_uncertainty"]
    predicted_uncertainty = predicted_uncertainty / (1.0 + predicted_uncertainty)
    uncertainty_calibration = F.smooth_l1_loss(
        predicted_uncertainty, target_uncertainty
    )
    evidence_calibration = weight_alignment + 0.25 * uncertainty_calibration

    pauc = 0.5 * (
        low_far_pauc_loss(
            output["fused_scores"],
            target_indices,
            args.pauc_margin,
            args.pauc_temperature,
        )
        + low_far_pauc_loss(
            output["recovered_scores"],
            target_indices,
            args.pauc_margin,
            args.pauc_temperature,
        )
    )
    return {
        "reconstruction": reconstruction,
        "cycle": cycle,
        "identity": identity,
        "rank": rank,
        "evidence_calibration": evidence_calibration,
        "pauc": pauc,
    }


def _empty_totals() -> dict[str, float]:
    return {
        name: 0.0
        for name in (
            "metric",
            "proxy",
            "pair_alignment",
            "dcca",
            "nr",
            "reconstruction",
            "cycle",
            "identity",
            "rank",
            "evidence_calibration",
            "pauc",
            "anchor",
            "retrieval_dropout",
            "total",
        )
    }


def _statistics_payload(statistics):
    if statistics is None:
        return None
    return {
        "correlation": float(statistics.correlation.item()),
        "effective_rank_palm": float(statistics.effective_rank_palm.item()),
        "effective_rank_vein": float(statistics.effective_rank_vein.item()),
    }


def train_shared_stage(
    model: GRFNet,
    training_set: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    args,
    generator: torch.Generator,
):
    """Stage 1: Optimize GCFR shared identity alignment (SA) and proxies."""
    configure_stage(model, shared_only=True)
    model.train()
    labels_cpu = training_set["labels"].cpu()
    steps = args.steps_per_epoch or math.ceil(
        labels_cpu.numel() / (args.batch_identities * args.instances_per_identity)
    )
    totals = _empty_totals()
    cca_statistics = None

    for step, indices_cpu in enumerate(
        identity_balanced_batches(
            labels_cpu,
            args.batch_identities,
            args.instances_per_identity,
            steps,
            generator,
        ),
        1,
    ):
        indices = indices_cpu.to(training_set["palm"].device)
        labels = training_set["labels"][indices]
        palm_raw = model.gcfr.palm_alignment.forward_raw(training_set["palm"][indices])
        vein_raw = model.gcfr.vein_alignment.forward_raw(training_set["vein"][indices])
        palm_shared = F.normalize(palm_raw, dim=1)
        vein_shared = F.normalize(vein_raw, dim=1)

        paired_labels = torch.cat([labels, labels])
        metric = supervised_contrastive_loss(
            torch.cat([palm_shared, vein_shared]),
            paired_labels,
            args.contrastive_temperature,
        )
        palm_logits, proxy_targets = model.gcfr.proxy_logits(
            palm_shared, labels, args.proxy_temperature
        )
        vein_logits, _ = model.gcfr.proxy_logits(
            vein_shared, labels, args.proxy_temperature
        )
        proxy = 0.5 * (
            F.cross_entropy(palm_logits, proxy_targets)
            + F.cross_entropy(vein_logits, proxy_targets)
        )
        pair_alignment = (
            1.0 - F.cosine_similarity(palm_shared, vein_shared, dim=1)
        ).mean()
        cca_topk = min(args.cca_dimensions, palm_raw.size(1), labels.numel() - 1)
        dcca, cca_statistics = deep_cca_loss(
            palm_raw,
            vein_raw,
            ridge=args.cca_ridge,
            eigen_floor=args.cca_eigen_floor,
            topk=cca_topk,
        )
        nr = dcca.new_zeros(())
        if args.nr_weight > 0 and step % args.nr_interval == 0:
            nr = 0.5 * (
                nr_dcca_loss(
                    model.gcfr.palm_alignment,
                    training_set["palm"][indices],
                    noise_scale=args.nr_noise_scale,
                    ridge=args.cca_ridge,
                    topk=args.nr_dimensions,
                )
                + nr_dcca_loss(
                    model.gcfr.vein_alignment,
                    training_set["vein"][indices],
                    noise_scale=args.nr_noise_scale,
                    ridge=args.cca_ridge,
                    topk=args.nr_dimensions,
                )
            )
        anchor = model.gcfr.anchor_loss()
        total = (
            args.metric_weight * metric
            + args.proxy_weight * proxy
            + args.pair_alignment_weight * pair_alignment
            + args.dcca_weight * dcca
            + args.nr_weight * nr
            + args.anchor_weight * anchor
        )
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            args.gradient_clip,
        )
        optimizer.step()

        for name, value in (
            ("metric", metric),
            ("proxy", proxy),
            ("pair_alignment", pair_alignment),
            ("dcca", dcca),
            ("nr", nr),
            ("anchor", anchor),
            ("total", total),
        ):
            totals[name] += float(value.detach().item())

    return (
        {name: value / steps for name, value in totals.items()},
        _statistics_payload(cca_statistics),
    )


def train_recovery_stage(
    model: GRFNet,
    training_set: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    epoch: int,
    args,
    generator: torch.Generator,
):
    """Stage 2: Optimize GCFR structure encoding, recovery, refinement, and CUEF."""
    configure_stage(model, shared_only=False)
    recovery_epoch = epoch - args.shared_stage_epochs
    gallery_indices, query_indices = episodic_split(
        training_set["labels"], generator, args.episodic_gallery_fraction
    )
    model.eval()
    gallery = select_rows(training_set, gallery_indices, training_set["palm"].device)
    memory = model.build_gallery_memory(gallery, chunk_size=args.memory_batch_size)
    model.train()

    query_labels = training_set["labels"][query_indices].cpu()
    steps = args.steps_per_epoch or math.ceil(
        query_indices.numel() / (args.batch_identities * args.instances_per_identity)
    )
    totals = _empty_totals()

    for local_indices in identity_balanced_batches(
        query_labels,
        args.batch_identities,
        args.instances_per_identity,
        steps,
        generator,
    ):
        indices = query_indices[local_indices].to(training_set["palm"].device)
        labels = training_set["labels"][indices]
        palm = model.encode(
            training_set["palm"][indices],
            training_set["palm_spatial"][indices],
            "palm",
        )
        vein = model.encode(
            training_set["vein"][indices],
            training_set["vein_spatial"][indices],
            "vein",
        )
        if model.gcfr.use_structure_encoding:
            specific_metric = 0.5 * (
                supervised_contrastive_loss(
                    palm["specific"], labels, args.contrastive_temperature
                )
                + supervised_contrastive_loss(
                    vein["specific"], labels, args.contrastive_temperature
                )
            )
        else:
            specific_metric = palm["embedding"].new_zeros(())

        out_p2v = model.score_from_encoding(palm, "palm", memory)
        out_v2p = model.score_from_encoding(vein, "vein", memory)
        target_indices = torch.searchsorted(memory["labels"], labels)

        p2v = directional_losses(
            out_p2v,
            palm["embedding"],
            vein,
            F.normalize(training_set["vein"][indices], dim=1),
            target_indices,
            args,
        )
        v2p = directional_losses(
            out_v2p,
            vein["embedding"],
            palm,
            F.normalize(training_set["palm"][indices], dim=1),
            target_indices,
            args,
        )
        directional = {name: 0.5 * (p2v[name] + v2p[name]) for name in p2v}
        dropout_fraction = 0.5 * (
            out_p2v["retrieval_dropout_fraction"]
            + out_v2p["retrieval_dropout_fraction"]
        )
        recovery_ramp = min(
            1.0, recovery_epoch / max(1, args.recovery_warmup_epochs)
        )
        total = args.specific_metric_weight * specific_metric + recovery_ramp * (
            args.reconstruction_weight * directional["reconstruction"]
            + args.cycle_weight * directional["cycle"]
            + args.identity_weight * directional["identity"]
            + args.rank_weight * directional["rank"]
            + args.evidence_weight * directional["evidence_calibration"]
            + args.pauc_weight * directional["pauc"]
        )
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            args.gradient_clip,
        )
        optimizer.step()

        for name, value in (
            ("metric", specific_metric),
            *directional.items(),
            ("retrieval_dropout", dropout_fraction),
            ("total", total),
        ):
            totals[name] += float(value.detach().item())

    return {name: value / steps for name, value in totals.items()}, None


def build_model(args, training_set: dict[str, torch.Tensor], device) -> GRFNet:
    model = GRFNet(
        input_dim=args.embedding_size,
        shared_dim=args.shared_dimensions,
        specific_dim=args.specific_dimensions,
        coarse_layers=args.coarse_layers,
        num_heads=args.num_heads,
        role_queries=args.role_queries,
        topk_candidates=args.topk_candidates,
        dropout=args.dropout,
        retrieval_dropout=args.retrieval_dropout,
        candidate_dropout=args.candidate_dropout,
        max_refinement=args.max_refinement,
        min_recovery_weight=args.min_recovery_weight,
        max_recovery_weight=args.max_recovery_weight,
        branch_floor=args.branch_floor,
        ablation=args.ablation,
    ).to(device)

    if getattr(args, "warm_start_ckpt", None):
        checkpoint = safe_torch_load(args.warm_start_ckpt, device)
        if checkpoint.get("architecture_version") != ARCHITECTURE_VERSION:
            raise ValueError(f"warm_start_ckpt must match {ARCHITECTURE_VERSION}")
        model.load_state_dict(checkpoint["model"], strict=False)
    else:
        cca = RegularizedSharedIdentityProjector(
            args.embedding_size, unit_input=False
        ).to(device)
        cca.fit(
            training_set["palm"],
            training_set["vein"],
            args.analytic_eigen_floor,
        )
        model.initialize_from_cca(cca)
        model.initialize_identity_proxies(
            training_set["palm"],
            training_set["vein"],
            training_set["labels"],
        )
    return model


def metrics_for_output(model: GRFNet, output: dict[str, torch.Tensor], probe_labels):
    labels = output["candidate_labels"]
    branch_scores = torch.cat(
        [output["observed_branch_scores"], output["recovered_scores"].unsqueeze(2)],
        dim=2,
    )
    return {
        "branches": {
            name: score_metrics(branch_scores[:, :, index], labels, probe_labels)
            for index, name in enumerate(model.BRANCHES)
        },
        "fused_without_recovery": score_metrics(
            output["retrieval_scores"], labels, probe_labels
        ),
        "fused": score_metrics(output["fused_scores"], labels, probe_labels),
        "posterior_confidence": distribution_summary(output["posterior_confidence"]),
        "posterior_entropy": distribution_summary(output["posterior_entropy"]),
        "predicted_variance": distribution_summary(output["uncertainty_variance"]),
        "observed_weight_total": distribution_summary(output["observed_weight_total"]),
        "recovery_weight": distribution_summary(output["recovery_weight"]),
        "recovery_weight_bounds": [
            model.min_recovery_weight,
            model.max_recovery_weight,
        ],
        "retrieval_dropout_fraction": float(
            output["retrieval_dropout_fraction"].item()
        ),
        "orthogonality": distribution_summary(output["orthogonality"]),
        "refinement_scale": distribution_summary(output["refinement_scale"]),
        "candidate_keep_fraction": float(output["candidate_keep_fraction"].item()),
        "topk_candidates": model.gcfr.topk_candidates,
        "role_queries": model.gcfr.role_queries,
    }


@torch.inference_mode()
def evaluate_model(
    model: GRFNet,
    gallery: dict[str, torch.Tensor],
    probes: dict[str, torch.Tensor],
    recovery_stage_ready: bool = True,
):
    model.eval()
    memory = model.build_gallery_memory(gallery)
    results = {}
    for scenario, available, _ in DIRECTIONS:
        output = model.recover_with_gallery(
            probes[available], probes[f"{available}_spatial"], available, memory
        )
        metrics = metrics_for_output(model, output, probes["labels"])
        metrics["recovery_stage_ready"] = bool(recovery_stage_ready)
        results[scenario] = metrics
    return results


def validation_rank(results: dict) -> tuple[float, float, float, float]:
    if not all(
        results[scenario].get("recovery_stage_ready", False)
        for scenario, _, _ in DIRECTIONS
    ):
        return (float("inf"), float("inf"), 0.0, 0.0)
    fused = [results[scenario]["fused"] for scenario, _, _ in DIRECTIONS]
    return (
        sum(x["eer"] for x in fused) / len(fused),
        max(x["eer"] for x in fused),
        -sum(x["tar_at_far"][1e-4] for x in fused) / len(fused),
        -sum(x["tar_at_far"][1e-3] for x in fused) / len(fused),
    )


def load_sets(args, palm_encoder, vein_encoder, device):
    specs = {
        "train": (
            args.train_list,
            None,
            "train_spatial.pt",
            "Extract training spatial features",
        )
    }
    if not args.fixed_full_train:
        specs.update(
            {
                "val_gallery": (
                    args.val_gallery_list,
                    None,
                    "val_gallery_spatial.pt",
                    "Extract validation gallery spatial features",
                ),
                "val_probe": (
                    args.val_protocol_list,
                    "complete",
                    "val_probe_spatial.pt",
                    "Extract validation probe spatial features",
                ),
            }
        )
    values, metadata = {}, {}
    for name, (source, split, filename, description) in specs.items():
        features, cache_metadata = load_or_extract_paired_spatial_cache(
            os.path.join(args.cache_dir, filename),
            source,
            split,
            palm_encoder,
            vein_encoder,
            args.palm_ckpt,
            args.vein_ckpt,
            device,
            args.input_size,
            args.embedding_size,
            args.extract_batch_size,
            args.num_workers,
            description,
            force=args.force_recache,
        )
        values[name] = to_device(features, device)
        values[name]["labels"] = values[name]["labels"].long()
        metadata[name] = cache_metadata
    return values, metadata


def _make_optimizer(model: GRFNet, args) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("No trainable parameters found for the active stage")
    return torch.optim.AdamW(
        params,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )


def train(args) -> str:
    if args.ablation not in ABLATION_PRESETS:
        raise ValueError(f"Unsupported ablation: {args.ablation}")
    device = resolve_device(args.device, require_available=True, announce=True)
    set_random_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    palm_encoder = load_encoder_from_checkpoint(
        args.palm_ckpt, "palm", args.embedding_size, device
    )
    vein_encoder = load_encoder_from_checkpoint(
        args.vein_ckpt, "vein", args.embedding_size, device
    )
    feature_sets, cache_metadata = load_sets(args, palm_encoder, vein_encoder, device)
    del palm_encoder, vein_encoder

    training_set = feature_sets["train"]
    model = build_model(args, training_set, device)

    epochs = args.epochs
    schedule_epochs = args.epochs
    selection_checkpoint = None
    if args.fixed_full_train:
        if not args.selection_ckpt:
            raise ValueError("fixed_full_train requires --selection_ckpt")
        selection_checkpoint = safe_torch_load(args.selection_ckpt, "cpu")
        if selection_checkpoint.get("architecture_version") != ARCHITECTURE_VERSION:
            raise ValueError(f"selection_ckpt architecture is not {ARCHITECTURE_VERSION}")
        selected_ablation = selection_checkpoint.get("args", {}).get("ablation", "full")
        if selected_ablation != args.ablation:
            raise ValueError(
                f"selection_ckpt ablation {selected_ablation!r} != {args.ablation!r}"
            )
        epochs = int(selection_checkpoint["best_epoch"])
        schedule_epochs = int(selection_checkpoint["args"]["epochs"])
        print(f"[Selection] replaying {epochs} epochs on combined training split")

    generator = torch.Generator().manual_seed(args.seed + 17)
    active_stage: str | None = None
    optimizer: torch.optim.Optimizer | None = None

    history = []
    best_rank = None
    best_state = None
    best_validation = None
    best_epoch = epochs

    for epoch in range(1, epochs + 1):
        started = time.time()
        stage = "shared" if epoch <= args.shared_stage_epochs else "recovery"
        if stage != active_stage:
            configure_stage(model, shared_only=(stage == "shared"))
            optimizer = _make_optimizer(model, args)
            active_stage = stage

        progress = epoch / max(1, schedule_epochs)
        lr = args.min_learning_rate + 0.5 * (
            args.learning_rate - args.min_learning_rate
        ) * (1.0 + math.cos(math.pi * progress))
        assert optimizer is not None
        for group in optimizer.param_groups:
            group["lr"] = lr

        if stage == "shared":
            losses, cca_stats = train_shared_stage(
                model, training_set, optimizer, args, generator
            )
        else:
            losses, cca_stats = train_recovery_stage(
                model, training_set, optimizer, epoch, args, generator
            )

        record = {
            "epoch": epoch,
            "stage": stage,
            "learning_rate": lr,
            "losses": losses,
            "cca": cca_stats,
            "elapsed_seconds": time.time() - started,
        }
        recovery_ready = (
            stage == "recovery"
            and (epoch - args.shared_stage_epochs) >= args.minimum_recovery_epochs
        )
        if not args.fixed_full_train and epoch % args.eval_every == 0:
            validation = evaluate_model(
                model,
                feature_sets["val_gallery"],
                feature_sets["val_probe"],
                recovery_stage_ready=recovery_ready,
            )
            rank = validation_rank(validation)
            record["validation"] = validation
            record["validation_rank"] = rank
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_state = cpu_state_dict(model)
                best_validation = copy.deepcopy(validation)
                best_epoch = epoch

        history.append(record)
        validation_text = ""
        if "validation" in record:
            validation_text = " ".join(
                f"{scenario}:EER={record['validation'][scenario]['fused']['eer']*100:.4f}%/"
                f"base={record['validation'][scenario]['fused_without_recovery']['eer']*100:.4f}%/"
                f"w_rec={record['validation'][scenario]['recovery_weight']['mean']:.3f}"
                for scenario, _, _ in DIRECTIONS
            )
        print(
            f"[Epoch {epoch:03d}/{epochs:03d} | {stage}] lr={lr:.2e} "
            f"total={losses['total']:.4f} dcca={losses['dcca']:.4f} "
            f"rec={losses['reconstruction']:.4f} "
            f"time={record['elapsed_seconds']:.1f}s {validation_text}"
        )

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    fingerprints = {
        "palm_encoder_sha256": file_sha256(args.palm_ckpt),
        "vein_encoder_sha256": file_sha256(args.vein_ckpt),
        "train_list_sha256": file_sha256(args.train_list),
    }
    payload = {
        "architecture_version": ARCHITECTURE_VERSION,
        "method_name": METHOD_NAME,
        "modules": MODULE_NAMES,
        "ablation": args.ablation,
        "training_stage": (
            "fixed_full_train"
            if args.fixed_full_train
            else "identity_validation_selection"
        ),
        "model": cpu_state_dict(model),
        "args": vars(args),
        "configuration": {
            "input_dim": args.embedding_size,
            "shared_dim": args.shared_dimensions,
            "specific_dim": args.specific_dimensions,
            "coarse_layers": args.coarse_layers,
            "num_heads": args.num_heads,
            "role_queries": args.role_queries,
            "topk_candidates": args.topk_candidates,
            "dropout": args.dropout,
            "retrieval_dropout": args.retrieval_dropout,
            "candidate_dropout": args.candidate_dropout,
            "max_refinement": args.max_refinement,
            "min_recovery_weight": args.min_recovery_weight,
            "max_recovery_weight": args.max_recovery_weight,
            "branch_floor": args.branch_floor,
            "branches": list(model.BRANCHES),
            "ablation": args.ablation,
        },
        "epoch": epochs,
        "best_epoch": best_epoch,
        "selection_rule": "identity-disjoint minimum mean EER across PM and VM directions",
        "validation": best_validation,
        "history": history,
        "fingerprints": fingerprints,
        "feature_cache_metadata": cache_metadata,
        "selection_checkpoint_sha256": (
            None
            if selection_checkpoint is None
            else file_sha256(args.selection_ckpt)
        ),
    }
    output = os.path.join(args.save_dir, "best.pth")
    save_checkpoint_atomic(output, payload)
    print(f"[Done] saved={output}")
    return output
