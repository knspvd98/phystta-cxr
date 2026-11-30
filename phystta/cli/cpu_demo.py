"""Deterministic acquisition-shift demonstration on synthetic stripe phantoms."""

import numpy as np
import torch


def phantoms(rng, count):
    labels = rng.permutation(np.arange(count) % 2)
    images = rng.normal(0.5, 0.11, (count, 1, 40, 40))
    for image, label in zip(images, labels):
        width = int(rng.integers(2, 5))
        start = int(rng.integers(8, 29))
        contrast = rng.uniform(0.035, 0.3)
        if label:
            image[0, 6:34, start : start + width] += contrast
        else:
            image[0, start : start + width, 6:34] += contrast
    return torch.tensor(images.clip(0, 1), dtype=torch.float32), labels


def features(images):
    arr = images[:, 0].numpy()
    return np.stack([arr.mean(axis=ax).std(axis=1) * 100 for ax in (1, 2)], axis=1)


def main():
    import sys

    from .benchmark import main as run

    run(["--profile", "cpu", *sys.argv[1:]])


if __name__ == "__main__":
    main()
