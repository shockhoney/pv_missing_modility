"""GRF-Net model architecture package."""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "ResNet18Encoder": "models.backbones",
    "SEBlock": "models.backbones",
    "build_encoder": "models.backbones",
    "CUEF": "models.cuef",
    "ConflictAwareUncertaintyEvidentialFusion": "models.cuef",
    "GCFR": "models.gcfr",
    "CandidateResidualRefiner": "models.gcfr",
    "CoarseRecoveryDecoder": "models.gcfr",
    "ConditionedSelectiveScan2D": "models.gcfr",
    "GatedFeedForward": "models.gcfr",
    "PairedGalleryConditionedRecovery": "models.gcfr",
    "SharedIdentityAlignment": "models.gcfr",
    "StructureConditionedEncoder": "models.gcfr",
    "compute_identity_templates": "models.gcfr",
    "ABLATION_PRESETS": "models.grf_net",
    "ARCHITECTURE_VERSION": "models.grf_net",
    "METHOD_NAME": "models.grf_net",
    "MODULE_NAMES": "models.grf_net",
    "GRFNet": "models.grf_net",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name in _EXPORTS:
        module = import_module(_EXPORTS[name])
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
