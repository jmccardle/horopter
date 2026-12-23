# SPDX-License-Identifier: MIT
"""Metrics shared by the scorers (e37_score.py, e40_score.py) and training/fit_abstain_head.py. numpy only."""
import numpy as np

N_BOOT = 1000


def ranks(s):
    """1-based ranks, ties averaged."""
    s = np.asarray(s, float)
    _, inv, n = np.unique(s, return_inverse=True, return_counts=True)
    end = np.cumsum(n)
    return (end - (n - 1) / 2.0)[inv]


def auroc(y, s):
    """P(score of a positive > score of a negative), ties counted half; nan with one class only."""
    y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if not n1 or not n0:
        return float("nan")
    return float((ranks(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(p, y, bins=10):
    """Expected calibration error of probabilities p against outcomes y."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((b == i).mean() * abs(p[b == i].mean() - y[b == i].mean()) for i in range(bins) if (b == i).any()))


def aurc(abstain, wrong):
    """Area under the risk-coverage curve (lower is better); items with equal abstain scores share their mean risk."""
    a, w = np.asarray(abstain, float), np.asarray(wrong, float)
    _, inv, n = np.unique(a, return_inverse=True, return_counts=True)
    w = (np.bincount(inv, w) / n)[np.sort(inv)]
    return float((np.cumsum(w) / np.arange(1, len(w) + 1)).mean())


def calibration(P, gold):
    """P: list of option-probability vectors, gold: list of indices -> ece of the top answer, brier (sum over options),
    nll of gold."""
    if not P:
        return {}
    P = [np.clip(np.asarray(p, float), 0, None) for p in P]
    P = [p / p.sum() if p.sum() > 0 else np.full(len(p), 1 / len(p)) for p in P]
    top = [int(p.argmax()) for p in P]
    return {"ece": round(ece([p.max() for p in P], [t == g for t, g in zip(top, gold)]), 4),
            "brier": round(float(np.mean([((p - np.eye(len(p))[g]) ** 2).sum() for p, g in zip(P, gold)])), 4),
            "nll": round(float(np.mean([-np.log(max(p[g], 1e-6)) for p, g in zip(P, gold)])), 4)}


def boot(groups, strata=None, n_boot=N_BOOT, seed=0):
    """Cluster bootstrap -> item weights [n_boot, n_items]: how often each item was drawn. Whole groups are resampled
    (items that share a document, a rule or a pair), inside each stratum if given (e.g. dataset, for a macro average)."""
    groups = [str(g) for g in groups]
    strata = ["_"] * len(groups) if strata is None else [str(s) for s in strata]
    rng = np.random.default_rng(seed)
    _, gi = np.unique([f"{s}\t{g}" for s, g in zip(strata, groups)], return_inverse=True)
    of = {}
    for s, g in zip(strata, gi):
        of.setdefault(s, set()).add(int(g))
    W = np.zeros((n_boot, int(gi.max()) + 1), np.float32)
    for gs in of.values():
        gs = np.asarray(sorted(gs))
        W[:, gs] = rng.multinomial(len(gs), np.full(len(gs), 1 / len(gs)), size=n_boot)
    return W[:, gi]


def wmean(x, W):
    return (W @ np.asarray(x, np.float32)) / W.sum(1)


def wauroc(y, s, W):
    """auroc() of every bootstrap draw."""
    y = np.asarray(y, bool)
    o = np.argsort(np.asarray(s, float), kind="stable")
    v = np.asarray(s, float)[o]
    st = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
    pos = np.add.reduceat((W * y)[:, o].astype(np.float64), st, axis=1)
    neg = np.add.reduceat((W * ~y)[:, o].astype(np.float64), st, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (pos * (np.cumsum(neg, 1) - neg / 2)).sum(1) / (pos.sum(1) * neg.sum(1))


def interval(v, digits=1):
    """95% percentile interval of the bootstrap values -> [low, high]."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [round(float(x), digits) for x in np.percentile(v, [2.5, 97.5])] if len(v) else None


def acc_ci(right, groups, n_boot=N_BOOT):
    return interval(100 * wmean(right, boot(groups, n_boot=n_boot))) if len(right) else None
