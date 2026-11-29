"""Run the bounded benchmark on the published PneumoniaMNIST splits."""

import argparse
from pathlib import Path


def image_features(images):
    # Average adjacent pixels to reduce sensitivity to subpixel positioning.
    return images.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4)).reshape(-1, 196)


def main():
    from .benchmark import main as run

    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("archive", type=Path)
    args, rest = parser.parse_known_args()
    run(["--profile", "pneumoniamnist", "--archive", str(args.archive), *rest])


if __name__ == "__main__":
    main()
