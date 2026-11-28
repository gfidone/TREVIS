import numpy as np
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

import trevis


def test_import_and_version():
    assert trevis.__version__ == "0.1.0"


def test_encoder_decoder_smoke():
    X, y = load_iris(as_frame=True, return_X_y=True)
    X = X.round(4)
    tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)
    encoder = trevis.TreeEncoder(X, y, precision=4)
    output = encoder.decode_tree(encoder.encode_tree(tree)["tgt"].tolist(), prune=False)
    assert isinstance(output, trevis.DecodedDecisionTree)
    np.testing.assert_array_equal(output.predict(X), tree.predict(X))
