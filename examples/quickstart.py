"""Minimal TREVIS encoding and RuleTree round-trip on Iris."""

import numpy as np
from RuleTree import RuleTreeClassifier
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from trevis import TreeEncoder, from_ruletree_dict, to_ruletree_dict

X, y = load_iris(as_frame=True, return_X_y=True)
X = X.round(4)
reference = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)
encoder = TreeEncoder(X, y, precision=4)
tree = encoder.decode_tree(encoder.encode_tree(reference)["tgt"].tolist())
ruletree = RuleTreeClassifier.from_dict(to_ruletree_dict(tree))
restored = from_ruletree_dict(ruletree.to_dict())
np.testing.assert_array_equal(restored.predict(X), tree.predict(X))
print("TREVIS -> RuleTree -> TREVIS: OK")
