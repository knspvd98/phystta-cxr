"""Recalculate VinDr-CXR queue metrics from a frozen local prediction file."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from phystta.metrics.vindr import outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--boxes", type=Path, required=True)
    args = parser.parse_args()
    raw = args.predictions.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != args.sha256:
        raise ValueError("Prediction checksum mismatch")
    rows = json.loads(raw)
    result = outcomes(rows, pd.read_csv(args.labels), pd.read_csv(args.boxes))
    result["prediction_sha256"] = digest
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
