import numpy as np


class DecisionTreeScratch:

    def __init__(self, max_depth=5):
        self.max_depth = max_depth
        self.tree = None

    def _entropy(self, y):
        if len(y) == 0:
            return 0

        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)

        return -np.sum(p * np.log2(p))

    def _information_gain(self, y, left, right):
        n = len(y)

        return self._entropy(y) - (
            len(left) / n * self._entropy(left)
            + len(right) / n * self._entropy(right)
        )

    def _best_split(self, X, y):
        best_gain = 0
        best_feature = None
        best_threshold = None

        for feature in range(X.shape[1]):
            thresholds = np.unique(X[:, feature])

            for threshold in thresholds:
                mask = X[:, feature] <= threshold

                if not mask.any() or mask.all():
                    continue

                gain = self._information_gain(
                    y, y[mask], y[~mask]
                )

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold

    def _build_tree(self, X, y, depth=0):
        classes, counts = np.unique(y, return_counts=True)
        majority = int(classes[np.argmax(counts)])

        if depth >= self.max_depth or len(classes) == 1:
            return majority

        feature, threshold = self._best_split(X, y)

        if feature is None:
            return majority

        mask = X[:, feature] <= threshold

        return {
            "feature": int(feature),
            "threshold": float(threshold),
            "left": self._build_tree(
                X[mask], y[mask], depth + 1
            ),
            "right": self._build_tree(
                X[~mask], y[~mask], depth + 1
            )
        }

    def fit(self, X, y):
        self.tree = self._build_tree(
            np.asarray(X), np.asarray(y)
        )
        return self

    def _predict_one(self, x, node):
        if not isinstance(node, dict):
            return node

        if x[node["feature"]] <= node["threshold"]:
            return self._predict_one(x, node["left"])

        return self._predict_one(x, node["right"])

    def predict(self, X):
        return np.array([
            self._predict_one(x, self.tree)
            for x in np.asarray(X)
        ]) 