"""Bridge to RuleTree for methods that produce or consume decision trees.

If the method does not use trees, remove this file and the `ruletree` extra
from pyproject.toml.

The exchange format is the dictionary produced and consumed by
`RuleTreeClassifier.to_dict()` and `.from_dict()`:
https://fismimosa.github.io/RuleTree/guides/saving.html

This module adapts between TREVIS's internal representation and that dictionary.
It does not reimplement RuleTree's serialization.

For axis-aligned splits (feature, threshold; the left branch is taken when
x[feature] <= threshold), the tree can be represented using sklearn-style arrays:

    feature[i], threshold[i]   Split at node i; ignored for leaves
    left[i], right[i]          Child indices; -1 for leaves
    value[i, :]                Class counts or probabilities
    classes                    Class labels in value's column order

Other split types, such as oblique, pivot, and shapelet splits, are unsupported.
The conversion raises NotImplementedError rather than encoding them incorrectly.

These helpers can be replaced when RuleTree provides equivalent `from_arrays`
and `to_arrays` functions.
"""
from __future__ import annotations

import numpy as np

_AXIS_STUMPS = {"DecisionTreeStumpClassifier"}
_STUMP_TYPE = "RuleTree.stumps.classification.DecisionTreeStumpClassifier"
_STUMP_ARGS = {"class_weight": None, "criterion": "gini", "max_features": None,
               "min_impurity_decrease": 0.0, "min_samples_leaf": 1,
               "min_weight_fraction_leaf": 0.0, "random_state": None}


# Bridge for the custom trees produced by the TREVIS decoder.
def to_ruletree_dict(model) -> dict:
    """Convert a TREVIS DecodedDecisionTree to a RuleTree classifier dictionary."""
    from .decoded_tree import DecodedDecisionTree

    if not isinstance(model, DecodedDecisionTree):
        raise TypeError("Expected a TREVIS DecodedDecisionTree.")
    value = np.asarray(model.value, dtype=float).reshape(len(model.value), -1).copy()
    samples = value.sum(axis=1).astype(int)
    # The decoder predicts the first class in a branch with no training examples.
    value[samples == 0, 0] = 1.0
    return arrays_to_ruletree_dict(
        model.feature, model.threshold, model.children_left, model.children_right,
        value, model.classes, samples=samples,
    )


def from_ruletree_dict(d: dict):
    """Convert a numerical axis-aligned RuleTree classifier into a TREVIS tree."""
    from .decoded_tree import DecodedDecisionTree

    if d.get("tree_class") != "RuleTreeClassifier":
        raise NotImplementedError("Only RuleTreeClassifier dictionaries are supported.")
    a = ruletree_dict_to_arrays(d)
    n = len(a["feature"])
    return DecodedDecisionTree({
        "root_id": 0,
        "node_count": n,
        "feature": a["feature"].tolist(),
        "threshold": a["threshold"].tolist(),
        "children_left": a["left"].tolist(),
        "children_right": a["right"].tolist(),
        "value": [v[None, :] * count if count else v[None, :]
                  for v, count in zip(a["value"], a["samples"])],
        "classes": a["classes"].tolist(),
    })


# Generic helpers for axis-aligned trees.
def _log_odds(p):
    with np.errstate(divide="ignore"):
        return [float(np.log(q / (1 - q))) if 0 < q < 1 else (float("inf") if q >= 1 else float("-inf")) for q in p]


def _plain(c):
    return c.item() if hasattr(c, "item") else c


def arrays_to_ruletree_dict(feature, threshold, left, right, value, classes, samples=None) -> dict:
    """Convert sklearn-style tree arrays to a RuleTreeClassifier dictionary."""
    feature, threshold = np.asarray(feature), np.asarray(threshold, dtype=float)
    left, right = np.asarray(left), np.asarray(right)
    value = np.asarray(value, dtype=float)
    classes = [_plain(c) for c in np.asarray(classes)]
    proba = value / value.sum(axis=1, keepdims=True)

    nodes = []
    stack = [(0, "R")]
    while stack:
        i, nid = stack.pop()
        p = proba[i]
        node = {"node_id": nid, "is_leaf": bool(left[i] < 0),
                "prediction": classes[int(np.argmax(p))],
                "prediction_probability": p.tolist(), "log_odds": _log_odds(p),
                "prediction_classes_": classes, "left_node": None, "right_node": None,
                "samples": int(samples[i]) if samples is not None else 0}
        if left[i] >= 0:
            node.update({
                "left_node": nid + "l", "right_node": nid + "r",
                "balance_score": 0.0, "balance_score_global": 0.0,
                "stump_type": _STUMP_TYPE, "stump_class": "DecisionTreeStumpClassifier",
                "data_type": "tabular", "impurity": [0.0, 0.0, 0.0],
                "args": dict(_STUMP_ARGS), "transformer": {},
                "splitter": {"feature_": int(feature[i]), "threshold_": float(threshold[i]),
                             "is_categorical_": False, "gain_": 0.0, "impurity_": [0.0, 0.0, 0.0]},
            })
            stack += [(int(right[i]), nid + "r"), (int(left[i]), nid + "l")]
        nodes.append(node)

    return {"tree_type": "RuleTree.tree.RuleTreeClassifier", "tree_class": "RuleTreeClassifier",
            "args": {"base_stumps": [[1.0, {"stump_type": _STUMP_TYPE,
                                            "stump_class": "DecisionTreeStumpClassifier",
                                            "args": dict(_STUMP_ARGS)}, None]]},
            "nodes": nodes, "classes_": classes, "n_classes_": len(classes)}


def ruletree_dict_to_arrays(d: dict) -> dict:
    """Convert a RuleTree classifier dictionary with axis-aligned splits to sklearn-style arrays."""
    by_id = {n["node_id"]: n for n in d["nodes"]}
    order, index = [], {}
    queue = ["R"]
    while queue:
        nid = queue.pop(0)
        index[nid] = len(order)
        order.append(nid)
        n = by_id[nid]
        if not n["is_leaf"]:
            split = n.get("splitter", {})
            feature, threshold = split.get("feature_"), split.get("threshold_")
            if (n.get("stump_class") not in _AXIS_STUMPS
                    or n.get("stump_type") != _STUMP_TYPE
                    or n.get("data_type") != "tabular"
                    or split.get("is_categorical_")
                    or not isinstance(feature, (int, np.integer))
                    or feature < 0
                    or not isinstance(threshold, (int, float, np.number))
                    or not np.isfinite(threshold)):
                raise NotImplementedError(
                    f"Non-axis-aligned or non-tabular split at node {nid}: "
                    f"{n.get('stump_class')}"
                )
            queue += [n["left_node"], n["right_node"]]

    m = len(order)
    feature, threshold = np.full(m, -2), np.full(m, -2.0)
    left, right = np.full(m, -1), np.full(m, -1)
    value = np.zeros((m, len(d["classes_"])))
    samples = np.zeros(m, dtype=int)
    for nid in order:
        i, n = index[nid], by_id[nid]
        value[i] = n["prediction_probability"]
        samples[i] = n.get("samples", 0)
        if not n["is_leaf"]:
            feature[i] = n["splitter"]["feature_"]
            threshold[i] = n["splitter"]["threshold_"]
            left[i], right[i] = index[n["left_node"]], index[n["right_node"]]
    return {"feature": feature, "threshold": threshold, "left": left, "right": right,
            "value": value, "samples": samples, "classes": np.asarray(d["classes_"])}
