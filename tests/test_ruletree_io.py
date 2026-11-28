import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from trevis import DecodedDecisionTree, TreeEncoder, from_ruletree_dict, to_ruletree_dict

RuleTree = pytest.importorskip("RuleTree")


def test_decoded_tree_to_ruletree_roundtrip():
    X, y = load_iris(as_frame=True, return_X_y=True)
    X = X.round(4)
    tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)
    encoder = TreeEncoder(X, y, precision=4)
    decoded = encoder.decode_tree(encoder.encode_tree(tree)["tgt"].tolist(), prune=False)
    rt = RuleTree.RuleTreeClassifier.from_dict(to_ruletree_dict(decoded))
    np.testing.assert_array_equal(rt.predict(X), decoded.predict(X))
    back = from_ruletree_dict(rt.to_dict())
    assert isinstance(back, DecodedDecisionTree)
    np.testing.assert_array_equal(back.predict(X), decoded.predict(X))
    np.testing.assert_allclose(back.value, decoded.value)


def test_fitted_ruletree_to_custom_tree_roundtrip():
    X, y = load_iris(as_frame=True, return_X_y=True)
    X = X.round(4)
    rt = RuleTree.RuleTreeClassifier(max_depth=2, random_state=0).fit(X, y)
    encoder = TreeEncoder(X, y, precision=4)
    decoded = encoder.decode_tree(encoder.encode_tree(rt)["tgt"].tolist(), prune=False)
    np.testing.assert_array_equal(decoded.predict(X), rt.predict(X))
    back = from_ruletree_dict(rt.to_dict())
    np.testing.assert_array_equal(back.predict(X), rt.predict(X))
    rt2 = RuleTree.RuleTreeClassifier.from_dict(to_ruletree_dict(back))
    np.testing.assert_array_equal(rt2.predict(X), rt.predict(X))


def test_unsupported_split_raises():
    from RuleTree.stumps.classification import ObliqueDecisionTreeStumpClassifier

    X, y = load_iris(return_X_y=True)
    rt = RuleTree.RuleTreeClassifier(
        max_depth=1, random_state=0, base_stumps=[ObliqueDecisionTreeStumpClassifier()],
    ).fit(X, y)
    with pytest.raises(NotImplementedError, match="non assiale"):
        from_ruletree_dict(rt.to_dict())


def test_categorical_split_raises():
    X = pd.DataFrame({"color": ["red", "red", "blue", "blue", "green", "green"]})
    rt = RuleTree.RuleTreeClassifier(max_depth=1, random_state=0).fit(X, [0, 0, 1, 1, 0, 0])
    with pytest.raises(NotImplementedError, match="non assiale"):
        from_ruletree_dict(rt.to_dict())
