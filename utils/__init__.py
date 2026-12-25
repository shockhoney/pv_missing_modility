"""Preprocessing, dataset protocol, and shared-projection utilities for GRF-Net."""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "RegularizedSharedIdentityProjector": "utils.analytic_cca",
    "DATASET_CONFIGS": "utils.datasets_txt",
    "MissingPairTxtDataset": "utils.datasets_txt",
    "SingleModalityFromPairDataset": "utils.datasets_txt",
    "build_all_protocols": "utils.datasets_txt",
    "build_dataset_protocols": "utils.datasets_txt",
    "build_tongji_session1_protocol": "utils.datasets_txt",
    "infer_num_classes": "utils.datasets_txt",
    "validate_tongji_session1_protocol": "utils.datasets_txt",
    "CLAHE": "utils.preprocess",
    "IMAGENET_MEAN": "utils.preprocess",
    "IMAGENET_STD": "utils.preprocess",
    "PairedRandomAffine": "utils.preprocess",
    "VeinIntensityJitter": "utils.preprocess",
    "build_modality_transform": "utils.preprocess",
    "build_paired_geometry_transform": "utils.preprocess",
    "build_palm_transform": "utils.preprocess",
    "build_vein_transform": "utils.preprocess",
    "COMPLETE": "utils.scenarios",
    "MODALITY_SCENARIOS": "utils.scenarios",
    "PALMPRINT_MISSING": "utils.scenarios",
    "PALMVEIN_MISSING": "utils.scenarios",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name in _EXPORTS:
        module = import_module(_EXPORTS[name])
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
