import copy
import numpy as np
import pandas as pd

class DecodedDecisionTree:

    def __init__(self, state):
        self.state = state
        self.root_id = state['root_id']
        self.feature = state['feature']
        self.threshold = state['threshold']
        self.children_left = state['children_left']
        self.children_right = state['children_right']
        self.value = state['value']
        self.classes = state['classes']

    def prune(self):
        
        new_state = copy.deepcopy(self.state)
        feature = new_state['feature']
        threshold = new_state['threshold']
        children_left = new_state['children_left']
        children_right = new_state['children_right']
        value = new_state['value']
    
        def is_leaf(node_id):
            return children_left[node_id] == -1 and children_right[node_id] == -1
    
        def predicted_class(node_id):
            v = np.asarray(value[node_id])
            if v.ndim == 2 and v.shape[0] == 1:
                v = v[0]
            return int(np.argmax(v))
    
        def visit(node_id):
            if node_id == -1 or is_leaf(node_id):
                return
    
            left = children_left[node_id]
            right = children_right[node_id]
    
            visit(left)
            visit(right)
    
            if is_leaf(left) and is_leaf(right) and predicted_class(left) == predicted_class(right):
                children_left[node_id] = -1
                children_right[node_id] = -1
                feature[node_id] = -2
                threshold[node_id] = -2.0
                value[node_id] = value[left] + value[right]
    
        visit(new_state['root_id'])
    
        return DecodedDecisionTree(new_state)

    def get_n_nodes(self):
        return len(self.feature)

    def get_depth(self):
        def depth(node_id):
            left = self.children_left[node_id]
            right = self.children_right[node_id]
            if left == -1 and right == -1:
                return 0
            return 1 + max(depth(left), depth(right))
        return depth(self.root_id)
    
    def get_n_leaves(self):
        def count_leaves(node_id):
            left = self.children_left[node_id]
            right = self.children_right[node_id]
            if left == -1 and right == -1:
                return 1
            return count_leaves(left) + count_leaves(right)
        return count_leaves(self.root_id)
    
    def _predict_row(self, row):
        node_id = self.root_id
    
        while self.children_left[node_id] != -1 and self.children_right[node_id] != -1:
            feat_id = self.feature[node_id]
            thr = self.threshold[node_id]

            if float(row.iloc[feat_id]) <= thr:
                node_id = self.children_left[node_id]
            else:
                node_id = self.children_right[node_id]

        leaf_counts = self.value[node_id][0]  
        pred_class = self.classes[np.argmax(leaf_counts)]
        
        return pred_class

    def predict(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        y_pred = np.array([self._predict_row(X.loc[idx]) for idx in X.index])
        return y_pred

    def __str__(self):
        def recurse(node_id, depth=0):
            indent = "|   " * depth
    
            left = self.children_left[node_id]
            right = self.children_right[node_id]
    
            if left == -1 and right == -1:
                leaf_counts = self.value[node_id][0]
                pred_class = self.classes[np.argmax(leaf_counts)]
                return f"{indent}|--- class: {pred_class}\n"
    
            feat_id = self.feature[node_id]
            thr = self.threshold[node_id]
            feat_name = f"feature_{feat_id}"
    
            s = f"{indent}|--- {feat_name} <= {thr}\n"
            s += recurse(left, depth + 1)
            s += f"{indent}|--- {feat_name} >  {thr}\n"
            s += recurse(right, depth + 1)
    
            return s
    
        return recurse(self.root_id).rstrip()

    def plot_tree(self, feature_names=None, class_names=None, filename="tree", view=False):
    
        from graphviz import Digraph

        dot = Digraph()
        dot.attr("node", shape="box", style="rounded,filled", fontname="Helvetica")
        dot.attr("edge", fontname="Helvetica")
    
        def recurse(node_id):
            left = self.children_left[node_id]
            right = self.children_right[node_id]
    
            if left == -1 and right == -1:
                counts = self.value[node_id][0]
                pred_idx = np.argmax(counts)
                pred_class = self.classes[pred_idx] if class_names is None else class_names[pred_idx]
                label = f"node {node_id}\nclass = {pred_class}\ncounts = {counts.tolist()}"
                dot.node(str(node_id), label=label)
                return
    
            feat_id = self.feature[node_id]
            thr = self.threshold[node_id]
    
            if feature_names is None:
                feat_name = f"feature_{feat_id}"
            else:
                feat_name = feature_names[feat_id]
    
            label = f"node {node_id}\n{feat_name} <= {thr:.4f}"
            dot.node(str(node_id), label=label)
    
            recurse(left)
            recurse(right)
    
            dot.edge(str(node_id), str(left), label="True")
            dot.edge(str(node_id), str(right), label="False")
    
        recurse(self.root_id)
    
        dot.render(filename, format="png", cleanup=True, view=view)
        return dot

