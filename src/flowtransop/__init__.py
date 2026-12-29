"""FlowTransOP package helpers."""

from .baselines import FrozenReferenceAlignment, mean_predictor, predict_weighted
from .metrics import evaluate_predictions
from .backends import RuntimeBackends
from .transact import TransactBackend, load_transact_backend

from .download import download_archs4

__all__ = [
    "download_archs4",
    "evaluate_predictions",
    "FrozenReferenceAlignment",
    "mean_predictor",
    "predict_weighted",
    "RuntimeBackends",
    "TransactBackend",
    "load_transact_backend",
    "ARCHS4EnsembleTranslator",
    "FlowTransOPTranslator",
    "finetune_archs4_ensemble_member",
    "load_archs4_ensemble",
    "load_archs4_translator",
    "translate_archs4_ensemble_array",
    "translate_array",
]
__version__ = "0.2.0"


def __getattr__(name):
    if name in {"FlowTransOPTranslator", "load_archs4_translator", "translate_array"}:
        from . import inference

        return getattr(inference, name)
    if name in {
        "ARCHS4EnsembleTranslator",
        "finetune_archs4_ensemble_member",
        "load_archs4_ensemble",
        "translate_archs4_ensemble_array",
    }:
        from . import archs4

        return getattr(archs4, name)
    raise AttributeError(name)
