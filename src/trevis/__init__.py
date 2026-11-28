"""TREVIS: generative learning and optimization of decision trees."""

from importlib import import_module

from .decoded_tree import DecodedDecisionTree
from .ruletree_io import from_ruletree_dict, to_ruletree_dict

__version__ = "0.1.0"
__all__ = [
    "DecodedDecisionTree", "TreeEncoder", "TTVAE", "TTVAETrainer",
    "MLPPredictor", "to_ruletree_dict", "from_ruletree_dict",
]


def __getattr__(name):
    modules = {
        "TreeEncoder": "tree_encoding", "TTVAE": "model",
        "TTVAETrainer": "trainer", "MLPPredictor": "surrogate",
    }
    if name not in modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f".{modules[name]}", __name__), name)
