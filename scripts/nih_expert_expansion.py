"""Fixed review-queue evaluation on NIH shards outside the original cohort."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from detail_reliability import (
    CHEX_SHA,
    SECOND_SHA,
    encode_split,
    load_readers,
    metadata,
    old_pixels,
    save,
)
from nih_expert_reference import annotations, compare_references
from nih_paired import SHARDS, WEIGHTS, sha
from nih_review_queue import FINDING, reader_panel, reader_queues
from paired_metrics import freeze

REVISION = "c1bf579641b3256b4d49924436984b82bee5834d"
TRAIN = "train-00000-of-00032.parquet"
TEST = "test-00000-of-00010.parquet"
RESERVED = "reliability-v2/inputs/test-00001.parquet"


def lock_inputs(args):
    previous = {TRAIN: SHARDS["train"], TEST: SHARDS["test"], RESERVED: SECOND_SHA}
    manifest = {
        Path(x["path"]).name: x for x in json.loads(args.release_tree.read_text())
    }
    scans = {}
    for number in range(2, 10):
        name = f"test-{number:05d}-of-00010.parquet"
        item = manifest[name]
        scans[name] = dict(bytes=item["size"], sha256=item["lfs"]["oid"])
    if sum(x["bytes"] for x in scans.values()) > 4_000_000_000:
        raise ValueError("Unexpected release size")
    original = args.root / "reliability-v2/cxr"
    lock = original / "lock.json"
    protocol = dict(
        revision=REVISION,
        previous=previous,
        scans=scans,
        model_lock=sha(lock),
        consensus=sha(args.consensus),
        readers=sha(args.readers),
        models={"chex": CHEX_SHA, "resnet": sha(args.root / WEIGHTS["resnet18"])},
        primary="H_plus_signed versus H; both reader-negative queues and both frozen readers",
        quota=0.10,
        bootstrap="paired patient bootstrap; 4000 draws; Bonferroni over four primary contrasts",
        cohort="expert panel; exclude patients from entire first train shard and first two test shards; "
        "exclude exact decoded duplicates within those shards and across eligible images",
        tie_break="image ID ascending",
    )
    args.cache.mkdir(parents=True, exist_ok=True)
    freeze(args.cache / "protocol.json", protocol)
    freeze(
        args.cache / "diagnostic-protocol.json",
        dict(
            analysis="secondary: expert and report labels on the same exams, H vs L and S",
            endpoints=["Atelectasis", "Effusion", "Pneumothorax"],
            model_lock=protocol["model_lock"],
            cohort="same as primary",
            thresholds="existing lock",
        ),
    )
    return protocol, json.loads(lock.read_text())


def collect(args, protocol, expert):
    prior_paths = [args.root / name for name in protocol["previous"]]
    for path, expected in zip(prior_paths, protocol["previous"].values(), strict=True):
        if sha(path) != expected:
            raise ValueError(f"Previous NIH input changed: {path.name}")
    prior = [row for path in prior_paths for row in metadata(path)]
    prior_ids = {row["image_id"] for row in prior}
    prior_patients = {row["patient_id"] for row in prior}
    seen = old_pixels(prior_paths)
    readers = load_readers(args.root, "mps")

    matching = set()
    overlap = set()
    duplicate = 0
    pieces = []
    for name, expected in protocol["scans"].items():
        path = args.shards / name
        if path.stat().st_size != expected["bytes"] or sha(path) != expected["sha256"]:
            raise ValueError(f"Unexpected NIH shard: {name}")
        rows = {
            r["image_id"]: r["patient_id"]
            for r in metadata(path)
            if r["image_id"] in expert.index
        }
        if matching.intersection(rows):
            raise ValueError("Repeated expert IDs across new shards")
        matching.update(rows)
        if any(expert.at[key, "patient"] != patient for key, patient in rows.items()):
            raise ValueError("Source and expert patient IDs disagree")
        excluded = {
            key
            for key, patient in rows.items()
            if key in prior_ids or patient in prior_patients
        }
        overlap.update(excluded)
        eligible = set(rows).difference(excluded)
        if eligible:
            shard_cache = args.cache / Path(name).with_suffix(".npz").name
            before = len(seen)
            values = encode_split(
                path, eligible, readers, shard_cache, args.batch, seen=seen
            )
            duplicate += len(eligible) - len(values["ids"])
            if len(seen) - before != len(values["ids"]):
                raise ValueError("Decoded image accounting mismatch")
            pieces.append(values)

    if matching | (prior_ids & set(expert.index)) != set(expert.index):
        raise ValueError("The test release did not account for the full expert panel")
    data = {key: np.concatenate([part[key] for part in pieces]) for key in pieces[0]}
    order = np.argsort(data["ids"], kind="stable")
    data = {key: values[order] for key, values in data.items()}
    if len(set(data["ids"])) != len(order) or set(data["patient"]) & prior_patients:
        raise ValueError("Held-out cohort overlaps earlier studies")

    path = args.cache / "heldout.npz"
    save(path, **data)
    freeze(
        path.with_suffix(".json"),
        dict(
            sha256=sha(path),
            n=len(order),
            patients=len(set(data["patient"])),
            expert_panel=len(expert),
            in_previous_shards=len(prior_ids & set(expert.index)),
            matched_new_shards=len(matching),
            patient_or_id_exclusions=len(overlap),
            pixel_duplicates=duplicate,
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("shards", type=Path)
    parser.add_argument("release_tree", type=Path)
    parser.add_argument("consensus", type=Path)
    parser.add_argument("readers", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--lock-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    protocol, lock = lock_inputs(args)
    if args.lock_only:
        return
    expert, findings = annotations(args.consensus, "all")
    path = args.cache / "heldout.npz"
    if not args.replay:
        if path.exists():
            raise ValueError("Use --replay for the existing held-out cache")
        collect(args, protocol, expert)
    audit = json.loads(path.with_suffix(".json").read_text())
    if audit["sha256"] != sha(path):
        raise ValueError("Changed prediction cache")
    panel = reader_panel(args.readers, expert)
    with np.load(path, allow_pickle=False) as data:
        reference = expert.reindex(data["ids"])
        np.testing.assert_array_equal(reference["patient"], data["patient"])
        result = reader_queues(
            data,
            lock,
            np.ones(len(reference), dtype=bool),
            dict(panel.loc[data["ids"]].items()),
            reference[FINDING].to_numpy(dtype=int),
            family_size=4,
        )
        diagnostics = compare_references(data, lock, expert, findings)
    freeze(
        args.output,
        dict(
            cohort=audit,
            protocol_sha256=sha(args.cache / "protocol.json"),
            diagnostic_protocol_sha256=sha(args.cache / "diagnostic-protocol.json"),
            expert_atelectasis=int(reference[FINDING].sum()),
            queues=result,
            diagnostic_audit=diagnostics,
        ),
    )


if __name__ == "__main__":
    main()
