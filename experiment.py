# -*- coding: utf-8 -*-
"""
Measurement-drift experiment (v2).

Design
------
For every dataset x split x classifier:
  * permutation importance on the held-out batch ranks the features;
  * harmful drift is applied either to the most important continuous feature
    ("targeted"), to a randomly chosen one ("random"), to a pair of important
    features ("swap"), or to every continuous feature at once ("systemic");
  * benign scenarios (shift, noise, case-mix) provide the false-alarm null.
Four label-free monitors are evaluated against a bootstrap null calibrated at
a 5% false-alarm rate.
"""
import os
import csv
import time
import hashlib
import numpy as np

import core

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)

N_SPLIT_SEEDS = 5
N_REPS = 3
N_NULL = 200
ALPHA = 0.05


# ---------------------------------------------------------------- metrics
def auc_score(y, s):
    y = np.asarray(y)
    s = np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    combined = np.concatenate([pos, neg])
    order = np.argsort(combined, kind="mergesort")
    vals = combined[order]
    n = len(vals)
    ranks = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[j + 1] == vals[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    r_pos = ranks[:len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def spearman(a, b):
    if len(a) < 5:
        return np.nan
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else np.nan


def ks_stat(a, b):
    a = np.sort(a)
    b = np.sort(b)
    grid = np.concatenate([a, b])
    ca = np.searchsorted(a, grid, side="right") / len(a)
    cb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(ca - cb)))


def psi(ref, batch, bins=10):
    qs = np.quantile(ref, np.linspace(0, 1, bins + 1))
    qs[0] -= 1e-9
    qs[-1] += 1e-9
    p = np.histogram(ref, qs)[0] / len(ref) + 1e-6
    q = np.histogram(batch, qs)[0] / len(batch) + 1e-6
    return float(np.sum((q - p) * np.log(q / p)))


# ---------------------------------------------------------------- models
class RFFLogReg:
    """RBF kernel logistic regression via random Fourier features."""
    name = "RBF kernel logistic regression"
    family = "scale-dependent"

    def __init__(self, D=300, gamma=None, l2=1e-3, iters=1500, lr=0.5, seed=3):
        self.D, self.gamma, self.l2 = D, gamma, l2
        self.iters, self.lr, self.seed = iters, lr, seed

    def _phi(self, Z):
        return np.sqrt(2.0 / self.D) * np.cos(Z @ self.W + self.b)

    def fit(self, X, y):
        self.sc = core.Standardizer(X)
        Z = self.sc(X)
        g = self.gamma if self.gamma is not None else 1.0 / max(1, X.shape[1])
        rng = np.random.default_rng(self.seed)
        self.W = rng.normal(0, np.sqrt(2 * g), (X.shape[1], self.D))
        self.b = rng.uniform(0, 2 * np.pi, self.D)
        A = np.hstack([self._phi(Z), np.ones((len(Z), 1))])
        w = np.zeros(A.shape[1])
        for _ in range(self.iters):
            p = 1.0 / (1.0 + np.exp(-(A @ w)))
            w -= self.lr * (A.T @ (p - y) / len(A) + self.l2 * w)
        self.w = w
        return self

    def predict_proba(self, X):
        A = np.hstack([self._phi(self.sc(X)), np.ones((len(X), 1))])
        return 1.0 / (1.0 + np.exp(-(A @ self.w)))


class RankLogReg(core.LogReg):
    """Logistic regression on each feature's training-set rank transform."""
    name = "Logistic regression on ranks"
    family = "scale-invariant"

    def fit(self, X, y):
        self.edges = [np.sort(X[:, j]) for j in range(X.shape[1])]
        return super().fit(self._rank(X), y)

    def _rank(self, X):
        R = np.empty(X.shape)
        for j in range(X.shape[1]):
            e = self.edges[j]
            R[:, j] = np.searchsorted(e, X[:, j], side="right") / (len(e) + 1.0)
        return R

    def predict_proba(self, X):
        return super().predict_proba(self._rank(X))


MODEL_FACTORY = {
    "lr": core.LogReg,
    "rff": RFFLogReg,
    "gnb": core.GNB,
    "dt": core.DecisionTree,
    "rf": core.RandomForest,
}


# ---------------------------------------------------------------- drift
def importance(model, X, y, n_perm=3, seed=0):
    base = auc_score(y, model.predict_proba(X))
    rng = np.random.default_rng(seed)
    imp = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        drops = []
        for _ in range(n_perm):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - auc_score(y, model.predict_proba(Xp)))
        imp[j] = float(np.mean(drops))
    return imp, base


def eval_metrics(y, p):
    pred = (p >= 0.5).astype(int)
    return (auc_score(y, p),
            float((pred == y).mean()),
            float(np.mean((p - y) ** 2)))


def apply_op(X, Xtr, op, param, target, kinds, pair=None, rng=None):
    X = X.copy()
    if op == "unit_div":
        X[:, target] = X[:, target] / param
    elif op == "unit_mul":
        X[:, target] = X[:, target] * param
    elif op == "offset_sd":
        X[:, target] = X[:, target] + param * Xtr[:, target].std()
    elif op == "mirror":
        lo, hi = Xtr[:, target].min(), Xtr[:, target].max()
        X[:, target] = (lo + hi) - X[:, target]
    elif op == "saturate":
        hi = np.quantile(Xtr[:, target], 0.90)
        X[:, target] = np.minimum(X[:, target], hi)
    elif op == "recode01":
        vals = np.unique(Xtr[:, target])
        X[:, target] = vals[0] + vals[-1] - X[:, target]
    elif op == "swap":
        X[:, [target, pair]] = X[:, [pair, target]]
    elif op == "noise":
        X[:, target] = X[:, target] + rng.normal(0, param * Xtr[:, target].std(), len(X))
    elif op == "systemic":
        for j, k in enumerate(kinds):
            if k == "c":
                X[:, j] = X[:, j] / param
    else:
        raise ValueError(op)
    return X


# ---------------------------------------------------------------- monitors
def monitor_stats(Xb, Xtr, pred_primary, pred_shadow):
    ks = max(ks_stat(Xtr[:, j], Xb[:, j]) for j in range(Xtr.shape[1]))
    psi_max = max(psi(Xtr[:, j], Xb[:, j]) for j in range(Xtr.shape[1]))
    lo, hi = Xtr.min(0), Xtr.max(0)
    rng_frac = float((((Xb < lo) | (Xb > hi)).any(axis=1)).mean())
    rho = spearman(pred_primary, pred_shadow)
    return dict(ks_in=float(ks), psi_in=float(psi_max), range=rng_frac,
                ra=float(1.0 - rho) if np.isfinite(rho) else np.nan,
                pred_psi=psi(pred_shadow, pred_primary),
                ppos=float((pred_primary >= 0.5).mean()))


# ---------------------------------------------------------------- driver
HARMFUL = [("unit_div", 10.0), ("unit_div", 50.0), ("unit_mul", 10.0),
           ("mirror", None), ("saturate", None), ("swap", None),
           ("recode01", None), ("systemic", 10.0)]
BENIGN = [("offset_sd", 1.0), ("noise", 0.3), ("prevalence", None)]


def split(X, y, seed):
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in (0, 1):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        k = int(round(0.7 * len(idx)))
        tr.append(idx[:k])
        te.append(idx[k:])
    tr = np.concatenate(tr)
    te = np.concatenate(te)
    rng.shuffle(tr)
    rng.shuffle(te)
    return tr, te


def stable_seed(*parts):
    return int.from_bytes(hashlib.md5("|".join(map(str, parts)).encode()).digest()[:4], "big")


def main():
    rows = []
    t0 = time.time()
    for dname in core.SPEC:
        X, y, names, kinds = core.load(dname)
        for sseed in range(N_SPLIT_SEEDS):
            tr, te = split(X, y, 1000 + sseed)
            Xtr, ytr = X[tr], y[tr]
            rng0 = np.random.default_rng(7000 + sseed)
            n_dep = min(250, len(te))
            dep = rng0.choice(len(te), n_dep, replace=False)
            Xdep, ydep = X[dep], y[dep]
            shadow = core.RandomForest(n_trees=80, seed=11).fit(Xtr, ytr)

            for mkey, cls in MODEL_FACTORY.items():
                model = cls().fit(Xtr, ytr)
                imp, base_auc = importance(model, Xdep, ydep, n_perm=3, seed=5)
                order = np.argsort(-imp).tolist()
                C = [j for j, k in enumerate(kinds) if k == "c"]
                B = [j for j, k in enumerate(kinds) if k == "b"]
                C = sorted(C, key=lambda j: -imp[j])
                Bsort = sorted(B, key=lambda j: -imp[j])
                top_c = C[0] if C else None
                second_c = C[1] if len(C) > 1 else None
                top_b = Bsort[0] if Bsort else None
                rand_c = int(np.random.default_rng(stable_seed(dname, sseed, mkey)).choice(C)) if C else None
                rand_b = int(np.random.default_rng(stable_seed(dname, sseed, mkey, "rb")).choice(Bsort)) if Bsort else None

                p_clean = model.predict_proba(Xdep)
                s_clean = shadow.predict_proba(Xdep)
                auc_clean, acc_clean, brier_clean = eval_metrics(ydep, p_clean)

                rngn = np.random.default_rng(300 + sseed)
                null = {k: [] for k in ("ks_in", "psi_in", "range", "ra", "pred_psi", "ppos")}
                for _ in range(N_NULL):
                    bi = rngn.integers(0, len(Xdep), len(Xdep))
                    st = monitor_stats(Xdep[bi], Xtr, p_clean[bi], s_clean[bi])
                    for k in null:
                        null[k].append(st[k])
                thr = {k: float(np.nanquantile(v, 1 - ALPHA)) for k, v in null.items()}

                jobs = []
                for op, param in HARMFUL:
                    if op == "systemic":
                        jobs.append((op, param, "all", None))
                    elif op == "swap":
                        if second_c is not None:
                            jobs.append((op, param, "top_pair", top_c))
                    elif op == "recode01":
                        if top_b is not None:
                            jobs.append((op, param, "top_bin", top_b))
                        if rand_b is not None:
                            jobs.append((op, param, "rand_bin", rand_b))
                    else:
                        if top_c is not None:
                            jobs.append((op, param, "top", top_c))
                        if rand_c is not None:
                            jobs.append((op, param, "random", rand_c))
                for op, param in BENIGN:
                    jobs.append((op, param, "benign", top_c))

                for (op, param, mode, target) in jobs:
                    for rep in range(N_REPS):
                        rng = np.random.default_rng(stable_seed(dname, sseed, mkey, op, param, mode, rep))
                        if op == "prevalence":
                            pos = np.where(ydep == 1)[0]
                            neg = np.where(ydep == 0)[0]
                            k = min(len(pos), len(neg))
                            if k < 5:
                                continue
                            idx = np.concatenate([rng.choice(pos, k, True), rng.choice(neg, k, True)])
                            rng.shuffle(idx)
                            Xb, yb = Xdep[idx], ydep[idx]
                            pb, sb = p_clean[idx], s_clean[idx]
                            pd = model.predict_proba(Xb)
                            px = pb
                            auc_b, acc_b, brier_b = eval_metrics(yb, pb)
                        else:
                            pair = second_c if op == "swap" else None
                            Xb = apply_op(Xdep, Xtr, op, param, target, kinds, pair=pair, rng=rng)
                            yb, pb, sb = ydep, p_clean, s_clean
                            pd = model.predict_proba(Xb)
                            px = pd
                            auc_b, acc_b, brier_b = auc_clean, acc_clean, brier_clean

                        sd = shadow.predict_proba(Xb)
                        st = monitor_stats(Xb, Xtr, px, sd)
                        auc_d, acc_d, brier_d = eval_metrics(yb, pd)
                        rows.append(dict(
                            dataset=dname, model=mkey, model_name=cls.name,
                            family=cls.family, seed=sseed, op=op,
                            param=("" if param is None else param), mode=mode, rep=rep,
                            target=("" if target is None else names[target]),
                            imp_rank=(0 if target is None else int(order.index(target) + 1)),
                            imp_value=(round(float(imp[target]), 4) if target is not None else ""),
                            auc_before=round(auc_b, 4), auc_after=round(auc_d, 4),
                            delta_auc=round(auc_b - auc_d, 4),
                            acc_before=round(acc_b, 4), acc_after=round(acc_d, 4),
                            delta_acc=round(acc_b - acc_d, 4),
                            brier_before=round(brier_b, 4), brier_after=round(brier_d, 4),
                            **{k: round(v, 4) for k, v in st.items()},
                            **{f"thr_{k}": round(v, 4) for k, v in thr.items()}))
                print(f"  {dname:12s} s{sseed} {mkey:8s} auc={auc_clean:.3f} "
                      f"top={names[top_c] if top_c is not None else '-'} "
                      f"imp={(imp[top_c] if top_c is not None else 0):.3f} [{time.time()-t0:.0f}s]",
                      flush=True)

    with open(os.path.join(RES, "drift_runs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("rows:", len(rows))


if __name__ == "__main__":
    main()
