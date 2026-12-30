"""Patient-paired summaries for binary endpoints and multilabel probability arrays."""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def freeze(path, data):
    path = Path(path)
    content = json.dumps(data, sort_keys=True, indent=2, allow_nan=False)
    if path.exists() and path.read_text() != content:
        raise ValueError(f"Frozen protocol changed: use a new folder instead of {path}")
    if not path.exists():
        path.write_text(content)


def threshold(y, p):
    # Strictly above the selected negative order statistic, conservative for ties.
    return np.array(
        [
            np.nextafter(
                float(np.sort(v[a == 0])[int(np.ceil(0.9 * (a == 0).sum())) - 1]),
                np.inf,
            )
            for a, v in zip(y.T, p.T, strict=True)
        ]
    )


def metrics(y, p, labels):
    if (
        y.shape != p.shape
        or not np.isin(y, [0, 1]).all()
        or not ((p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("Invalid probabilities or outcomes")
    result = {}
    for label, a, b in zip(labels, y.T, p.T, strict=True):
        bins = np.minimum((10 * b).astype(int), 9)
        counts = [
            [int(m.sum()), float(b[m].mean()), float(a[m].mean())]
            for m in (bins == i for i in range(10))
            if m.any()
        ]
        valid = 0 < a.sum() < len(a)
        result[str(label)] = {
            "n": len(a),
            "positives": int(a.sum()),
            "curve": counts,
            "auc": float(roc_auc_score(a, b)) if valid else None,
            "ap": float(average_precision_score(a, b)) if valid else None,
            "brier": float(np.mean((b.astype(float) - a) ** 2)),
        }
    result["macro"] = {
        k: float(np.mean([v[k] for v in result.values() if v[k] is not None]))
        for k in ("auc", "ap", "brier")
    }
    return result


def interval(
    groups, values, denominator, seed=2026, quantiles=(0.005, 0.025, 0.975, 0.995)
):
    _, ix = np.unique(groups, return_inverse=True)
    a = np.bincount(ix, weights=values)
    b = np.bincount(ix, weights=denominator)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(40):
        sample = rng.integers(len(a), size=(100, len(a)))
        num, den = a[sample].sum(1), b[sample].sum(1)
        estimates.extend(num[den > 0] / den[den > 0])
    if len(estimates) < 3800:
        return None
    return np.quantile(estimates, quantiles).tolist()


def counts(y, pred, keep):
    tp = int((keep & y & pred).sum())
    pos, neg = int((keep & y).sum()), int((keep & ~y).sum())
    fp = int((keep & ~y & pred).sum())
    return {
        "pos": pos,
        "neg": neg,
        "fn": pos - tp,
        "fp": fp,
        "sensitivity": tp / pos if pos else None,
        "specificity": 1 - fp / neg if neg else None,
        "review": int((~keep).sum()),
    }


def compare(
    groups, truth, base, candidate, cutoff, affected, priority, other_cutoff=None
):
    y = truth.astype(bool)
    ref = base >= cutoff
    pred = candidate >= (cutoff if other_cutoff is None else other_cutoff)
    keep = np.ones(len(y), bool)
    bad = y & ref & ~pred
    good = y & ~ref & pred
    delta = bad.astype(int) - good
    result = {
        "reference": counts(y, ref, keep),
        "candidate": counts(y, pred, keep),
        "patients": len(set(groups)),
        "affected": float(affected.mean()),
        "newly_missed": int(bad.sum()),
        "recovered": int(good.sum()),
    }
    for key, m in (("full", keep), ("affected_only", affected), ("outside", ~affected)):
        n = int((m & y).sum())
        if not n:
            continue
        pos = len(set(groups[m & y]))
        neg = len(set(groups[m & ~y]))
        result[key] = {
            "reference": counts(y[m], ref[m], keep[m]),
            "candidate": counts(y[m], pred[m], keep[m]),
            "pos": n,
            "neg": int((m & ~y).sum()),
            "positive_patients": pos,
            "negative_patients": neg,
            "sparse": min(pos, neg) < 20,
            "delta_per100": float(100 * delta[m].sum() / n),
            "ci": interval(groups, 100 * delta * m, m & y),
            "fp_delta": int(((pred.astype(int) - ref) * m * ~y).sum()),
            "fp_per100_ci": interval(
                groups, 100 * (pred.astype(int) - ref) * m * ~y, m & ~y
            ),
            "newly_missed": int(bad[m].sum()),
            "recovered": int(good[m].sum()),
        }
    for key, score in (
        (
            "confidence",
            -abs(candidate - (cutoff if other_cutoff is None else other_cutoff)),
        ),
        ("quality", priority),
    ):
        accept = keep.copy()
        accept[np.argsort(-score.astype(float), kind="stable")[: len(y) // 10]] = False
        result[key] = counts(y, pred, accept)
        result[key]["referred_positive"] = int((y & ~accept).sum())
    return result


def stable_keys(ids):
    import hashlib

    return np.array([hashlib.sha256(str(i).encode()).hexdigest() for i in ids])


def paired_decisions(ids, patient, truth, ref, new, p_ref=None, p_new=None, cuts=None):
    y, ref, new = (np.asarray(a, bool) for a in (truth, ref, new))
    if len(np.unique(ids)) != len(y):
        raise ValueError("Duplicate exam identifiers")
    keep = np.ones(len(y), bool)
    delta = new.astype(int) - ref
    keys = stable_keys(ids)
    order = np.argsort(keys)
    one = order[np.unique(patient[order], return_index=True)[1]]
    result = dict(
        reference=counts(y, ref, keep),
        candidate=counts(y, new, keep),
        recovered=int((y & ~ref & new).sum()),
        newly_missed=int((y & ref & ~new).sum()),
        affected=float(np.mean(ref != new)),
        patients=len(one),
        one_exam=dict(
            reference=counts(y[one], ref[one], keep[one]),
            candidate=counts(y[one], new[one], keep[one]),
        ),
    )
    for label, mask, values in [("fn", y, -delta), ("fp", ~y, delta)]:
        n = len(np.unique(patient[mask]))
        result[label + "_patients"] = n
        result[label + "_per100"] = (
            float(100 * values[mask].mean()) if mask.any() else None
        )
        result[label + "_ci"] = (
            interval(
                patient,
                100 * values * mask,
                mask,
                quantiles=(0.00625, 0.025, 0.975, 0.99375),
            )
            if min(len(np.unique(patient[y])), len(np.unique(patient[~y]))) >= 20
            else None
        )
    if cuts is not None:
        result["review"] = {}
        for key, p, pred, cut in zip(
            ("reference", "candidate"), (p_ref, p_new), (ref, new), cuts
        ):
            accepted = keep.copy()
            accepted[np.lexsort((keys, np.abs(p - cut)))[: len(y) // 10]] = False
            result["review"][key] = counts(y, pred, accepted) | {
                "referred_positive": int((~accepted & y).sum())
            }
    return result
