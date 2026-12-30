"""Fixed-capacity comparisons on the VinDr-CXR test split."""

import hashlib
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def local_test(root):
    files = {
        line.split()[1]: line.split()[0]
        for line in (root / "SHA256SUMS.txt").read_text().splitlines()
        if line.strip()
    }
    test = sorted(
        name for name in files if name.startswith("test/") and name.endswith(".dicom")
    )
    if len(test) != 3000 or any(len(name.split("/")) != 2 for name in test):
        raise ValueError("Expected 3000 test images")

    def read_verified(name):
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != files[name]:
            raise ValueError("Checksum mismatch")
        return data

    return files, test, read_verified


def queue(y, scores, counts):
    order = np.argsort(-scores)
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(y) - 1]
    w = counts[:, order]
    total = np.cumsum(w, axis=1)[:, ends]
    hits = np.cumsum(w * y[order], axis=1)[:, ends]
    result = []
    for q in (5, 10):
        slots = total[:, -1] // q
        boundary = (total >= slots[:, None]).argmax(1)
        pick = lambda a: a[np.arange(len(w)), boundary]
        share = pick(np.diff(hits, axis=1, prepend=0)) / pick(
            np.diff(total, axis=1, prepend=0)
        )
        result.append((pick(hits) - (pick(total) - slots) * share) / hits[:, -1])
    return np.stack(result, axis=1)


def outcomes(rows, labels, boxes):
    ids = [x["id"] for x in rows]
    if (
        len(ids) != 3000
        or len(set(ids)) != 3000
        or set(labels.image_id) != set(ids)
        or labels.image_id.duplicated().any()
    ):
        raise ValueError("Incomplete label join")
    if set(boxes.image_id) != set(ids) or boxes.class_name.isna().any():
        raise ValueError("Incomplete annotations")
    labels = labels.set_index("image_id").loc[ids]
    no = labels["No finding"].to_numpy()
    if not np.isin(no, [0, 1]).all():
        raise ValueError("Missing global labels")
    targets = {"Abnormal": 1 - no}
    for lab in ("Nodule/Mass", "Pneumothorax", "Pleural effusion"):
        targets[lab] = np.isin(
            ids, boxes.loc[boxes.class_name == lab, "image_id"]
        ).astype(int)
        if not targets[lab].sum():
            raise ValueError("Missing class " + lab)
    reject = np.array([x["gate"] in ("REJECT", "DECODE_ERROR") for x in rows])
    if reject.sum() >= 600:
        raise ValueError("No capacity after rejections")
    decoded = np.array(["v4" in x for x in rows])
    for row in rows:
        if row["gate"] not in ("PASS", "WARN", "REJECT", "DECODE_ERROR"):
            raise ValueError("Unexpected gate status")
        if row["gate"] != "DECODE_ERROR" and not all(v in row for v in ("v4", "v5")):
            raise ValueError("Missing model scores")
        for v in ("v4", "v5"):
            if v in row and not all(0 <= score <= 1 for score in row[v].values()):
                raise ValueError("Invalid probability")
    _, ix = np.unique([x["pixels"] for x in rows], return_inverse=True)
    n = ix.max() + 1
    rng = np.random.default_rng(175)
    result = {
        "rejected": int(reject.sum()),
        "decoded": int(decoded.sum()),
        "clusters": int(n),
        "warn": sum(x["gate"] == "WARN" for x in rows),
    }
    for lab, y in targets.items():
        m = {"positives": int(y.sum()), "rejected_positives": int(y[reject].sum())}
        for version in ("v4", "v5"):

            def get(x):
                if version not in x:
                    return 0.0
                p = x[version]
                if lab == "Nodule/Mass":
                    return max(p["Mass"], p["Nodule"])
                return p["Effusion" if lab == "Pleural effusion" else lab]

            score = np.array([get(x) for x in rows])
            m[version] = {
                "auc": roc_auc_score(y[decoded], score[decoded]),
                "ap": average_precision_score(y[decoded], score[decoded]),
                "brier": np.mean((y[decoded] - score[decoded]) ** 2),
                "recall": queue(
                    y, np.where(reject, 2.0, score), np.ones((1, len(y)), int)
                )[0].tolist(),
                "without_gate": queue(
                    y[decoded], score[decoded], np.ones((1, decoded.sum()), int)
                )[0].tolist(),
            }
            if lab == "Nodule/Mass":
                m[version]["scores"] = np.where(reject, 2.0, score)
        result[lab] = m
    m = result["Nodule/Mass"]
    y = targets["Nodule/Mass"]
    a, b = [m[v].pop("scores") for v in ("v4", "v5")]
    control = np.array(
        [2.0 if r else x["v4"]["Abnormal"] for x, r in zip(rows, reject)]
    )
    m["control"] = queue(y, control, np.ones((1, len(y)), int))[0].tolist()
    m["random"] = float(
        (y[reject].sum() + (600 - reject.sum()) * y[~reject].mean()) / y.sum()
    )
    draws = []
    for _ in range(200):
        w = rng.multinomial(n, np.ones(n) / n, size=100)[:, ix]
        draws.append(queue(y, b, w) - queue(y, a, w))
    m["delta_ci"] = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0).tolist()
    r4, r5 = [m[v]["recall"][0] for v in ("v4", "v5")]
    result["advance"] = bool(
        r5 - r4 >= 0.05
        and m["delta_ci"][0][0] > 0
        and r5 > max(m["control"][0], m["random"])
        and m["v5"]["ap"] >= m["v4"]["ap"] - 0.02
        and reject.mean() <= 0.05
    )
    return result
