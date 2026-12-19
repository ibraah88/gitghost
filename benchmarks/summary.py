"""Summarize three runs of portrait.py per checkpoint."""

import json
from pathlib import Path

import numpy as np
from portrait import MODELS


def summarize(model: str) -> None:
    runs = [
        [
            json.loads(line)
            for line in Path(f"{model}-{i}.jsonl").read_text().splitlines()
        ]
        for i in range(1, 4)
    ]
    init = [run[0]["init_ms"] for run in runs]
    first = [run[1]["first_ms"] for run in runs]
    peaks = [run[-1]["peak_mib"] for run in runs]
    print(model, "init, first, max RSS", np.median(init), np.median(first), max(peaks))
    samples = np.array([[row["samples"] for row in run[2:-1]] for run in runs])
    if samples.shape != (3, 5, 20, 3):
        raise ValueError(f"Incomplete results for {model}")
    print("pre, run, post (median and p95)")
    print(np.percentile(samples, [50, 95], axis=(0, 1, 2)).round(2))
    print("inference by image (median and p95)")
    print(np.percentile(samples[:, :, :, 1], [50, 95], axis=(0, 2)).round(2))


if __name__ == "__main__":
    for checkpoint in MODELS:
        summarize(checkpoint)
