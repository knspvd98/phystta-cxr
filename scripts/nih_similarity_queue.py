"""Test selective repeat-exam suppression using frozen image similarity."""

import argparse
import json
import time
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from nih_adaptation_gate import arm_inputs, at_budget, repeat_rank
from nih_expert_reference import BUNDLED_SHA, annotations
from nih_local_queue import diverse
from nih_paired import sha
from nih_patient_dependence import outcomes
from nih_pneumothorax_stack import cached, labels, weighted_rank
from paired_metrics import freeze

REFERENCE = "https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf"
PENALTY = 0.08


def cosine(embedding, center, spread):
    z = (embedding - center) / spread
    z /= np.linalg.norm(z, axis=1, keepdims=True).clip(1e-8)
    return z @ z.T


def upper_pairs(similarity, group):
    a, b = np.triu_indices(len(group), 1)
    return similarity[a[group[a] == group[b]], b[group[a] == group[b]]]


def analyze(risk, data, truth, features, threshold, budget):
    patient = data["patient"]
    _, group = np.unique(patient, return_inverse=True)
    n = int(group.max()) + 1
    pairs = []
    for rows in (np.flatnonzero(group == k) for k in range(n)):
        if len(rows) > 1:
            pairs.append(rows)
    d, r = risk[:, 0, 0], risk[:, 0, 1]

    def orders(count, include_diagnostic=False):
        weight = count[group]
        fused = weighted_rank(d, weight) + weighted_rank(r, weight)
        order = np.argsort(-fused, kind="stable")
        relative = fused / (2 * weight.sum())
        similarity = np.full(len(relative), -1.0)
        for rows in pairs:
            if weight[rows[0]] == 0:
                continue
            high = rows[np.argsort(-relative[rows], kind="stable")]
            block = features[np.ix_(high, high)]
            higher = np.tril(np.ones(block.shape, dtype=bool), k=-1)
            similarity[high] = np.where(higher, block, -1.0).max(axis=1)
            similarity[high[0]] = -1.0
        repeat = repeat_rank(order, group)
        scaled = np.clip((similarity - threshold) / (1 - threshold), 0.0, 1.0)
        controlled = np.zeros_like(scaled)
        repeat_rows = order[(repeat[order] > 0) & (weight[order] > 0)]
        if len(repeat_rows):
            # Reverse discounts within rank bands, preserving their values there.
            for chunk in np.array_split(repeat_rows, min(4, len(repeat_rows))):
                controlled[chunk] = scaled[chunk[::-1]]
        result = dict(
            equal_rank=order,
            graded=np.argsort(-(relative - PENALTY * repeat), kind="stable"),
            patient_first=diverse(order, group),
            shuffled=np.argsort(-(relative - PENALTY * controlled), kind="stable"),
            similarity=np.argsort(-(relative - PENALTY * scaled), kind="stable"),
        )
        return (result, similarity) if include_diagnostic else result

    original, sim = orders(np.ones(n, int), include_diagnostic=True)
    initial = {k: at_budget(rank, truth, group, budget) for k, rank in original.items()}
    rng = np.random.default_rng(88)
    controls = list(original)[:-1]
    samples = np.empty((3000, len(controls), 2), int)
    for row in samples:
        count = np.bincount(rng.integers(n, size=n), minlength=n)
        result = outcomes(truth, group, orders(count), budget, count)
        row[:] = [np.subtract(result["similarity"], result[k]) for k in controls]
    q = 0.025 / (2 * len(controls))
    return dict(
        n=len(truth),
        patients=n,
        slots=budget,
        positive_images=int(truth.sum()),
        identified_similar_repeats=int((sim > threshold).sum()),
        results=initial,
        simultaneous95=dict(
            zip(
                controls,
                np.quantile(samples, [q, 1 - q], axis=0).transpose(1, 2, 0).tolist(),
            )
        ),
        effect_order=("positive images", "positive patients"),
    )


def run(args):
    if time.time() >= args.deadline:
        raise TimeoutError("Current usage window ended")
    root = args.work / "nih-expert-expansion"
    prior = json.loads((root / "protocol.json").read_text())
    reader_file = args.work / "reliability-v2/cxr/lock.json"
    if (sha(args.consensus), sha(reader_file)) != (
        prior["consensus"],
        prior["model_lock"],
    ):
        raise ValueError("Changed expert source or frozen heads")
    heads = json.loads(reader_file.read_text())["head"]
    source = root / "heldout.npz"
    dev = cached(source)
    expert, _ = annotations(args.consensus, "all")
    truth = labels(dev, expert)
    if (len(truth), truth.sum(), len(set(dev["patient"]))) != (655, 122, 434):
        raise ValueError("Development population changed")
    x = dev["resnet_H"].astype(float)
    center, spread = x.mean(axis=0), x.std(axis=0).clip(1e-5)
    similarity = cosine(x, center, spread)
    threshold = min(
        0.995, float(np.quantile(upper_pairs(similarity, dev["patient"]), 0.50))
    )
    protocol = args.cache / "protocol.json"
    freeze(
        protocol,
        dict(
            code=sha(Path(__file__)),
            development=sha(source),
            reader=sha(reader_file),
            reference=REFERENCE,
            policy="Suppress the later entry in a rank-sorted batch only when its frozen image embedding is close to a higher-ranked same-patient image.",
            contrast="Same .08 maximum rank deduction. Controls are equal ranks, first exam per patient, fixed repeat discount and matched shuffled discounts.",
            parameters="Median within-patient cosine similarity, estimated without expert outcomes.",
            outcome="Confirmed pneumothorax images and distinct patients at the same review count.",
            gate="Add at least two positive patients vs equal rank with at most one fewer positive image; beat shuffled on distinct patients, stay within one patient of graded repeats.",
            meaning="Ranking order only. No chronological claim. Similarity is not validated equivalence.",
        ),
    )
    fit_path = args.cache / "fit.json"
    if fit_path.exists():
        fit = json.loads(fit_path.read_text())
        if fit["protocol_sha256"] != sha(protocol):
            raise ValueError("Similarity fit provenance changed")
    else:
        assessment = analyze(
            arm_inputs(dev, heads), dev, truth.astype(bool), similarity, threshold, 65
        )
        r = assessment["results"]
        a, b = r["similarity"], r["equal_rank"]
        win = (
            a["positive_patients"] >= b["positive_patients"] + 2
            and a["positive_images"] >= b["positive_images"] - 1
            and a["positive_patients"] > r["shuffled"]["positive_patients"]
            and a["positive_patients"] >= r["graded"]["positive_patients"] - 1
        )
        fit = dict(
            protocol_sha256=sha(protocol),
            development=assessment,
            threshold=threshold,
            center=center.tolist(),
            spread=spread.tolist(),
            advance=win,
        )
        freeze(fit_path, fit)
    panel = None
    if fit["advance"]:
        ref = (
            Path(find_spec("torchxrayvision").origin).parent
            / "data/google2019_nih-chest-xray-labels.csv.gz"
        )
        if sha(ref) != BUNDLED_SHA:
            raise ValueError("Comparison reference changed")
        reader, _ = annotations(ref, "four")
        sections = [
            cached(
                args.work
                / "nih-direct-pneumothorax"
                / Path(name).with_suffix(".npz").name
            )
            for name in sorted(prior["scans"])
        ]
        second = {k: np.concatenate([p[k] for p in sections]) for k in sections[0]}
        order = np.argsort(second["ids"], kind="stable")
        second = {k: value[order] for k, value in second.items()}
        outcome = labels(second, reader)
        if (len(outcome), outcome.sum()) != (609, 43) or set(dev["patient"]) & set(
            second["patient"]
        ):
            raise ValueError("Previously exposed panel differs")
        sim = cosine(
            second["resnet_H"].astype(float),
            np.asarray(fit["center"]),
            np.asarray(fit["spread"]),
        )
        panel = analyze(
            arm_inputs(second, heads),
            second,
            outcome.astype(bool),
            sim,
            fit["threshold"],
            60,
        )
    freeze(
        args.output,
        dict(
            fit_sha256=sha(fit_path),
            development=fit["development"],
            advance=fit["advance"],
            previously_exposed_panel=panel,
        ),
    )
    print(fit["development"]["results"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "consensus", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args())
