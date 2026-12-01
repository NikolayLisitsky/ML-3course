import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    """Все допустимые пороги и отрицательная взвешенная нечистота Джини.

    При равных значениях критерия выбирается наименьший порог.
    Предполагается бинарная целевая переменная (0/1).
    """
    x = np.asarray(feature_vector, dtype=float)
    y = np.asarray(target_vector)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError('Expected equally sized one-dimensional vectors')
    if len(x) < 2:
        return np.array([]), np.array([]), None, None
    order = np.argsort(x, kind='stable')
    x, y = x[order], (y[order] == 1).astype(np.int64)
    # Разрез возможен только между различными соседними значениями.
    cuts = np.flatnonzero(x[:-1] != x[1:]) + 1
    if not len(cuts):
        return np.array([]), np.array([]), None, None
    thresholds = x[cuts - 1] / 2 + x[cuts] / 2
    n_left = cuts
    n_right = len(x) - cuts
    positive = np.cumsum(y)
    p_left = positive[cuts - 1]
    p_right = positive[-1] - p_left
    # H = 2*p*(1-p). Дроби сокращены до взвешенного критерия.
    ginis = -2 / len(x) * (
        p_left * (n_left - p_left) / n_left
        + p_right * (n_right - p_right) / n_right
    )
    best = np.flatnonzero(np.isclose(ginis, ginis.max(), rtol=0, atol=1e-14))[0]
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    """Бинарное дерево CART-подобного типа с категориальными разбиениями."""

    def __init__(self, feature_types, max_depth=None, min_samples_split=None,
                 min_samples_leaf=None):
        # Для sklearn.clone параметры конструктора сохраняются без изменения.
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        if any(t not in ('real', 'categorical') for t in feature_types):
            raise ValueError('There is unknown feature type')
        self._tree = {}

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        n = len(sub_y)
        # Лист по умолчанию: наиболее частый класс.
        node['type'] = 'terminal'
        node['class'] = Counter(sub_y).most_common(1)[0][0]
        self.depth_ = max(self.depth_, depth)
        if (np.all(sub_y == sub_y[0]) or n < self._min_samples_split
                or n < 2 * self._min_samples_leaf
                or (self.max_depth is not None and depth >= self.max_depth)):
            return

        feature_best, threshold_best, gini_best, split_best = None, None, -np.inf, None
        for feature in range(sub_X.shape[1]):
            feature_type = self.feature_types[feature]
            raw = sub_X[:, feature]
            categories_map = None
            if feature_type == 'real':
                feature_vector = raw.astype(float)
            else:
                counts = Counter(raw)
                positive = Counter(raw[sub_y == 1])
                # Упорядочение категорий по P(y=1|category) в текущем узле.
                categories = sorted(counts, key=lambda c: (positive[c] / counts[c], c))
                categories_map = {c: i for i, c in enumerate(categories)}
                feature_vector = np.fromiter((categories_map[c] for c in raw), float, count=n)
            thresholds, ginis, _, _ = find_best_split(feature_vector, sub_y)
            if not len(thresholds):
                continue
            sizes = np.searchsorted(np.sort(feature_vector), thresholds, side='left')
            valid = (sizes >= self._min_samples_leaf) & (n - sizes >= self._min_samples_leaf)
            if not np.any(valid):
                continue
            scores = np.where(valid, ginis, -np.inf)
            best = np.flatnonzero(valid & np.isclose(scores, scores.max(), rtol=0, atol=1e-14))[0]
            gini, threshold = scores[best], thresholds[best]
            if gini > gini_best + 1e-14:
                feature_best, gini_best = feature, gini
                split_best = feature_vector < threshold
                threshold_best = (threshold if categories_map is None else
                                  [c for c, rank in categories_map.items() if rank < threshold])

        if feature_best is None:
            return
        node['type'] = 'nonterminal'
        node['feature_split'] = feature_best
        if self.feature_types[feature_best] == 'real':
            node['threshold'] = threshold_best
        else:
            node['categories_split'] = threshold_best
        node['left_child'], node['right_child'] = {}, {}
        self._fit_node(sub_X[split_best], sub_y[split_best], node['left_child'], depth + 1)
        self._fit_node(sub_X[~split_best], sub_y[~split_best], node['right_child'], depth + 1)

    def _predict_node(self, x, node):
        while node['type'] != 'terminal':
            f = node['feature_split']
            if self.feature_types[f] == 'real':
                left = float(x[f]) < node['threshold']
            else:
                left = x[f] in node['categories_split']
            node = node['left_child'] if left else node['right_child']
        return node['class']

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or not len(y):
            raise ValueError('Expected nonempty X and y of matching length')
        if X.shape[1] != len(self.feature_types):
            raise ValueError('feature_types length must match X')
        self.classes_, encoded_y = np.unique(y, return_inverse=True)
        if len(self.classes_) > 2:
            raise ValueError('DecisionTree supports binary classification only')
        self.n_features_in_ = X.shape[1]
        self._min_samples_split = 2 if self.min_samples_split is None else self.min_samples_split
        self._min_samples_leaf = 1 if self.min_samples_leaf is None else self.min_samples_leaf
        # sklearn accepts fractions of total training size as well as integers.
        if isinstance(self._min_samples_split, (float, np.floating)):
            if not 0 < self._min_samples_split <= 1:
                raise ValueError('Invalid min_samples_split')
            self._min_samples_split = max(2, int(np.ceil(self._min_samples_split * len(y))))
        if isinstance(self._min_samples_leaf, (float, np.floating)):
            if not 0 < self._min_samples_leaf <= 0.5:
                raise ValueError('Invalid min_samples_leaf')
            self._min_samples_leaf = int(np.ceil(self._min_samples_leaf * len(y)))
        if self._min_samples_split < 2 or self._min_samples_leaf < 1:
            raise ValueError('Invalid minimum sample count')
        if self.max_depth is not None and self.max_depth < 1:
            raise ValueError('max_depth must be positive')
        self._tree = {}
        self.depth_ = 0
        self._fit_node(X, encoded_y, self._tree)
        return self

    def predict(self, X):
        if not hasattr(self, 'classes_'):
            raise ValueError('Fit the tree before prediction')
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError('Invalid X shape')
        encoded = np.array([self._predict_node(x, self._tree) for x in X], dtype=int)
        return self.classes_[encoded]

    def get_depth(self):
        return self.depth_
