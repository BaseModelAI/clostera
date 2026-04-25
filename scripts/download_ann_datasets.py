#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from external_bench_utils import ANN_DATASET_URL, download_file


DEFAULT_DATASETS = [
    "glove-100-angular",
    "sift-128-euclidean",
    "gist-960-euclidean",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download official ANN-Benchmarks datasets.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", action="append", dest="datasets", default=[])
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    datasets = args.datasets or DEFAULT_DATASETS
    results: list[dict[str, str]] = []

    for dataset in datasets:
        destination = args.output_dir / f"{dataset}.hdf5"
        if destination.exists() and not args.force:
            print(f"skip existing {destination}", flush=True)
        else:
            url = ANN_DATASET_URL.format(name=dataset)
            print(f"download {url} -> {destination}", flush=True)
            download_file(url, destination)
        results.append({"dataset": dataset, "path": str(destination)})

    print(json.dumps({"datasets": results}, indent=2))


if __name__ == "__main__":
    main()
