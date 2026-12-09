# -*- coding: utf-8 -*-
"""
Core components for the measurement-drift study.

Loads nine public clinical tabular datasets, defines five classifiers whose
scale-invariance differs by construction, the measurement-drift operators, and
the label-free monitors.
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
WS = os.path.dirname(HERE)
PIMA_CSV = os.path.join(DATA, "pima.csv")

# ---------------------------------------------------------------- loaders
# feature_kinds: "c" = continuous measurement, "b" = categorical / coded
SPEC = {
    "pima": dict(sep=",", header=False, target=-1, pos=1,
                 names=["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                        "Insulin", "BMI", "DiabetesPedigree", "Age"],
                 kinds="bccccccc"),
    "wdbc": dict(sep=",", header=False, target=1, label_map={"M": 1, "B": 0},
                 skip_cols=[0], names=None, kinds=None),
    "cleveland": dict(sep=",", header=False, target=13, pos=1,
                      names=["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                             "thalach", "exang", "oldpeak", "slope", "ca", "thal"],
                      kinds="cbbccbbcbcbbb"),
    "statlog": dict(sep=None, header=False, target=13, pos=1,
                    names=["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                           "thalach", "exang", "oldpeak", "slope", "ca", "thal"],
                    kinds="cbbccbbcbcbbb"),
    "hepatitis": dict(sep=",", header=False, target=19, pos=1,
                      names=["age", "sex", "steroid", "antiviral", "fatigue", "malaise",
                             "anorexia", "liver_big", "liver_firm", "spleen_palp",
                             "spiders", "ascites", "varices", "bilirubin", "alkphos",
                             "sgot", "albumin", "protime", "histology"],
                      kinds="c" + "b" * 12 + "c" * 5 + "b"),
    "bupa": dict(sep=",", header=False, target=6, pos=1,
                 names=["mcv", "alkphos", "sgpt", "sgot", "gammagt", "drinks"],
                 kinds="cccccc"),
    "parkinsons": dict(sep=",", header=True, target=17, pos=1, skip_cols=[0],
                       names=None, kinds=None),
    "transfusion": dict(sep=",", header=True, target=4, pos=1,
                        names=["recency", "frequency", "monetary", "time"],
                        kinds="cccc"),
    "haberman": dict(sep=",", header=False, target=3, pos=2,
                     names=["age", "op_year", "nodes"], kinds="ccc"),
}

DESC = {
    "pima": "Pima Indians diabetes",
    "wdbc": "Breast cancer Wisconsin (diagnostic)",
    "cleveland": "Heart disease (Cleveland)",
    "statlog": "Heart disease (Statlog)",
    "hepatitis": "Hepatitis",
    "bupa": "Liver disorders (BUPA)",
    "parkinsons": "Parkinson's disease",
    "transfusion": "Blood transfusion",
    "haberman": "Haberman survival",
}


def _read_raw(name):
    p = os.path.join(DATA, name + ".raw")
    if name == "pima":
        for cand in (os.path.join(DATA, "pima.csv"), PIMA_CSV):
            if os.path.exists(cand):
                return open(cand, encoding="utf-8").read()
        raise FileNotFoundError("pima.csv not found in data/")
    return open(p, encoding="utf-8", errors="replace").read()


def load(name):
    """Return X (float, median-imputed), y (0/1), feature names, kinds."""
    spec = SPEC[name]
    text = _read_raw(name)
    lines = [l for l in text.replace("\r", "").split("\n") if l.strip()]
    if spec["header"]:
        lines = lines[1:]
    rows = []
    for l in lines:
        parts = l.replace('"', "").split(spec["sep"]) if spec["sep"] else l.split()
        rows.append([p.strip() for p in parts if p.strip() != ""])

    if spec.get("label_map"):
        # wdbc: id, diagnosis, 30 numeric
        y = np.array([spec["label_map"][r[1]] for r in rows], int)
        X = np.array([[float(v) for v in r[2:]] for r in rows], float)
        names = [f"f{i}" for i in range(X.shape[1])]
        kinds = "c" * X.shape[1]
        return X, y, names, kinds

    tgt = spec["target"]
    if tgt < 0:
        tgt = len(rows[0]) + tgt
    y_raw = []
    X_rows = []
    for r in rows:
        if name in ("cleveland",):
            y_raw.append(1 if float(r[tgt]) > 0 else 0)
        elif name in ("statlog", "bupa", "haberman", "hepatitis"):
            y_raw.append(1 if int(float(r[tgt])) == spec["pos"] else 0)
        elif name == "transfusion":
            y_raw.append(int(float(r[tgt])))
        elif name == "parkinsons":
            y_raw.append(int(float(r[tgt])))
        elif name == "pima":
            y_raw.append(int(float(r[tgt])))
        else:
            y_raw.append(1 if float(r[tgt]) == spec["pos"] else 0)
        vals = []
        for j, v in enumerate(r):
            if j == tgt:
                continue
            if spec.get("skip_cols") and j in spec["skip_cols"]:
                continue
            vals.append(np.nan if v in ("?", "NA", "") else float(v))
        X_rows.append(vals)

    X = np.array(X_rows, float)
    y = np.array(y_raw, int)
    # median impute (the paper computes medians on training folds only; here the
    # loader only replaces '?' with the column median so that no NaN reaches a model)
    for j in range(X.shape[1]):
        col = X[:, j]
        m = np.isnan(col)
        if m.any():
            col[m] = np.nanmedian(col)
    if spec.get("kinds") is None:
        kinds = "c" * X.shape[1]
    else:
        kinds = spec["kinds"]
        # kinds describes the non-target columns in order
        if len(kinds) != X.shape[1]:
            raise RuntimeError(f"{name}: kinds length {len(kinds)} != {X.shape[1]}")
    names = spec.get("names") or [f"f{i}" for i in range(X.shape[1])]
    if len(names) != X.shape[1]:
        names = [f"f{i}" for i in range(X.shape[1])]
    return X, y, names, kinds


def describe():
    out = []
    for n in SPEC:
        X, y, names, kinds = load(n)
        out.append(dict(name=n, desc=DESC[n], n=len(y), p=int(X.shape[1]),
                        pos=int(y.sum()), rate=float(y.mean()),
                        n_cont=sum(1 for k in kinds if k == "c")))
    return out


# ---------------------------------------------------------------- models
class Standardizer:
    def __init__(self, X):
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-12

    def __call__(self, X):
        return (X - self.mu) / self.sd


class LogReg:
    """L2 logistic regression, standardised with training statistics.
    Scale-dependent by construction: the standardiser fixes the unit."""
    name = "Logistic regression"
    family = "scale-dependent"

    def __init__(self, l2=1e-3, iters=3000, lr=0.5):
        self.l2, self.iters, self.lr = l2, iters, lr

    def fit(self, X, y):
        self.sc = Standardizer(X)
        A = np.hstack([self.sc(X), np.ones((len(X), 1))])
        w = np.zeros(A.shape[1])
        for _ in range(self.iters):
            p = 1.0 / (1.0 + np.exp(-(A @ w)))
            w -= self.lr * (A.T @ (p - y) / len(A) + self.l2 * w)
        self.w = w
        return self

    def predict_proba(self, X):
        A = np.hstack([self.sc(X), np.ones((len(X), 1))])
        z = np.clip(A @ self.w, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z))


class GNB:
    """Gaussian naive Bayes on raw features. Invariant to a per-feature affine
    rescaling because both the fitted mean and the fitted spread scale with it."""
    name = "Gaussian naive Bayes"
    family = "scale-invariant"

    def fit(self, X, y):
        self.cls = np.unique(y)
        self.mu, self.sd, self.prior = [], [], []
        for c in self.cls:
            m = y == c
            self.mu.append(X[m].mean(0))
            self.sd.append(X[m].std(0) + 1e-9)
            self.prior.append(m.mean())
        return self

    def predict_proba(self, X):
        L = []
        for k, c in enumerate(self.cls):
            L.append(np.log(self.prior[k])
                     - 0.5 * np.sum(np.log(2 * np.pi * self.sd[k] ** 2))
                     - 0.5 * np.sum(((X - self.mu[k]) / self.sd[k]) ** 2, 1))
        L = np.vstack(L).T
        L -= L.max(1, keepdims=True)
        P = np.exp(L)
        P /= P.sum(1, keepdims=True)
        return P[:, list(self.cls).index(1)]


class Node:
    __slots__ = ("f", "t", "l", "r", "p")

    def __init__(self):
        self.f, self.t, self.l, self.r, self.p = -1, None, None, None, 0.5


def _split(x, y, min_leaf):
    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order]
    n = len(xs)
    if n < 2 * min_leaf or xs[0] == xs[-1]:
        return 0.0, None
    csum = np.cumsum(ys, dtype=float)
    nl = np.arange(1, n)
    lp, rp = csum[:-1], csum[-1] - csum[:-1]
    nr = n - nl
    ok = (nl >= min_leaf) & (nr >= min_leaf) & (np.diff(xs) > 0)
    if not ok.any():
        return 0.0, None
    gl = 1 - (lp / nl) ** 2 - ((nl - lp) / nl) ** 2
    gr = 1 - (rp / nr) ** 2 - ((nr - rp) / nr) ** 2
    w = np.where(ok, (nl / n) * gl + (nr / n) * gr, np.inf)
    k = int(np.argmin(w))
    pm = ys.mean()
    return float((1 - pm ** 2 - (1 - pm) ** 2) - w[k]), float((xs[k] + xs[k + 1]) / 2)


def _build(X, y, depth, max_depth, min_leaf, rng, n_feat=None):
    nd = Node()
    nd.p = float(y.mean()) if len(y) else 0.5
    if depth >= max_depth or len(y) < 2 * min_leaf or y.min() == y.max():
        return nd
    p = X.shape[1]
    feats = np.arange(p) if (n_feat is None or n_feat >= p) else rng.choice(p, n_feat, replace=False)
    bg, bj, bt = 1e-12, None, None
    for j in feats:
        g, t = _split(X[:, j], y, min_leaf)
        if t is not None and g > bg:
            bg, bj, bt = g, j, t
    if bj is None:
        return nd
    nd.f, nd.t = bj, bt
    m = X[:, bj] <= bt
    if m.sum() < min_leaf or (~m).sum() < min_leaf:
        nd.f = -1
        return nd
    nd.l = _build(X[m], y[m], depth + 1, max_depth, min_leaf, rng, n_feat)
    nd.r = _build(X[~m], y[~m], depth + 1, max_depth, min_leaf, rng, n_feat)
    return nd


def _predict_tree(nd, X):
    out = np.empty(len(X))
    stack = [(nd, np.arange(len(X)))]
    while stack:
        node, idx = stack.pop()
        if idx.size == 0:
            continue
        if node.f < 0:
            out[idx] = node.p
            continue
        m = X[idx, node.f] <= node.t
        stack.append((node.l, idx[m]))
        stack.append((node.r, idx[~m]))
    return out


class DecisionTree:
    name = "Decision tree (CART)"
    family = "scale-invariant"

    def __init__(self, max_depth=10, min_leaf=4):
        self.max_depth, self.min_leaf = max_depth, min_leaf

    def fit(self, X, y):
        self.root = _build(X, y, 0, self.max_depth, self.min_leaf, np.random.default_rng(7))
        return self

    def predict_proba(self, X):
        return _predict_tree(self.root, X)


class RandomForest:
    name = "Random forest"
    family = "scale-invariant"

    def __init__(self, n_trees=100, max_depth=12, min_leaf=2, seed=1):
        self.n_trees, self.max_depth, self.min_leaf, self.seed = n_trees, max_depth, min_leaf, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.trees = []
        k = max(1, int(np.sqrt(X.shape[1])))
        for _ in range(self.n_trees):
            idx = rng.integers(0, len(X), len(X))
            yy = y[idx]
            if yy.min() == yy.max():
                continue
            self.trees.append(_build(X[idx], yy, 0, self.max_depth, self.min_leaf, rng, k))
        return self

    def predict_proba(self, X):
        if not self.trees:
            return np.full(len(X), 0.5)
        acc = np.zeros(len(X))
        for t in self.trees:
            acc += _predict_tree(t, X)
        return acc / len(self.trees)


class KNN:
    """Distance-weighted k-NN with fixed standardisation: scale-dependent."""
    name = "k-nearest neighbours"
    family = "scale-dependent"

    def __init__(self, k=15):
        self.k = k

    def fit(self, X, y):
        self.sc = Standardizer(X)
        self.Xtr = self.sc(X)
        self.ytr = y
        return self

    def predict_proba(self, X):
        Z = self.sc(X)
        k = min(self.k, len(self.Xtr))
        out = np.empty(len(Z))
        for i in range(len(Z)):
            d = np.sqrt(((self.Xtr - Z[i]) ** 2).sum(1))
            idx = np.argpartition(d, k - 1)[:k]
            w = 1.0 / (d[idx] + 1e-6)
            out[i] = float((w * self.ytr[idx]).sum() / w.sum())
        return out


MODELS = [LogReg, GNB, DecisionTree, RandomForest, KNN]
