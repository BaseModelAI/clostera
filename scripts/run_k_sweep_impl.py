#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one implementation through a K sweep on a synthetic dataset.")
    parser.add_argument("--implementation", choices=["original", "baseline", "enhanced"], required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=32_768)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--num-subquantizers", type=int, default=64)
    parser.add_argument("--codebook-size", type=int, default=64)
    parser.add_argument("--pq-iterations", type=int, default=6)
    parser.add_argument("--cluster-iterations", type=int, default=4)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--k-values", type=str, required=True)
    parser.add_argument("--blas-threads", type=int, default=1)
    parser.add_argument("--omp-threads", type=int, default=1)
    parser.add_argument("--rayon-threads", type=int, default=24)
    parser.add_argument("--rotation-batch-mib", type=int, default=0)
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def parse_k_values(raw: str) -> list[int]:
    values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not values:
        raise ValueError("at least one K value is required")
    return values


def load_metadata(dataset_dir: Path) -> dict[str, Any]:
    return json.loads((dataset_dir / "metadata.json").read_text())


def open_dataset(dataset_dir: Path, max_rows: int) -> tuple[np.memmap, dict[str, Any]]:
    metadata = load_metadata(dataset_dir)
    rows = metadata["rows"] if max_rows <= 0 else min(metadata["rows"], max_rows)
    dim = metadata["dim"]
    vectors = np.memmap(
        dataset_dir / metadata["vectors_path"],
        mode="r",
        dtype=np.float32,
        shape=(metadata["rows"], dim),
    )
    return vectors[:rows], metadata


def evenly_spaced_rows(matrix: np.ndarray, count: int) -> np.ndarray:
    count = min(count, len(matrix))
    if count == len(matrix):
        return np.ascontiguousarray(matrix)
    indices = np.linspace(0, len(matrix) - 1, num=count, dtype=np.int64)
    return np.ascontiguousarray(matrix[indices])


def apply_thread_settings(args: argparse.Namespace) -> dict[str, int | None]:
    if args.blas_threads > 0:
        blas_threads = str(args.blas_threads)
        os.environ["OPENBLAS_NUM_THREADS"] = blas_threads
        os.environ["MKL_NUM_THREADS"] = blas_threads
        os.environ["BLIS_NUM_THREADS"] = blas_threads
    else:
        os.environ.pop("OPENBLAS_NUM_THREADS", None)
        os.environ.pop("MKL_NUM_THREADS", None)
        os.environ.pop("BLIS_NUM_THREADS", None)

    if args.omp_threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(args.omp_threads)
    else:
        os.environ.pop("OMP_NUM_THREADS", None)

    if args.rayon_threads > 0:
        os.environ["RAYON_NUM_THREADS"] = str(args.rayon_threads)
    else:
        os.environ.pop("RAYON_NUM_THREADS", None)

    if args.rotation_batch_mib > 0:
        os.environ["CLOSTERA_ROTATION_BATCH_MIB"] = str(args.rotation_batch_mib)
    else:
        os.environ.pop("CLOSTERA_ROTATION_BATCH_MIB", None)

    return {
        "blas_threads": args.blas_threads if args.blas_threads > 0 else None,
        "omp_threads": args.omp_threads if args.omp_threads > 0 else None,
        "rayon_threads": args.rayon_threads if args.rayon_threads > 0 else None,
        "rotation_batch_mib": args.rotation_batch_mib if args.rotation_batch_mib > 0 else None,
    }


def make_encoder(args: argparse.Namespace):
    if args.implementation == "original":
        import pqkmeans

        return pqkmeans.encoder.PQEncoder(
            iteration=args.pq_iterations,
            num_subdim=args.num_subquantizers,
            Ks=args.codebook_size,
        )

    import clostera

    return clostera.PQEncoder(
        num_subquantizers=args.num_subquantizers,
        codebook_size=args.codebook_size,
        iterations=args.pq_iterations,
        seed=args.seed,
    )


def make_clusterer(args: argparse.Namespace, encoder: Any, k: int):
    if args.implementation == "original":
        import pqkmeans

        return pqkmeans.clustering.PQKMeans(
            encoder=encoder,
            k=k,
            iteration=args.cluster_iterations,
            verbose=False,
        )

    import clostera

    return clostera.PQKMeans(
        encoder=encoder,
        k=k,
        iterations=args.cluster_iterations,
        seed=args.seed,
    )


def main() -> None:
    args = parse_args()
    k_values = parse_k_values(args.k_values)
    thread_settings = apply_thread_settings(args)

    vectors, metadata = open_dataset(args.dataset_dir, args.max_rows)
    train = evenly_spaced_rows(vectors, args.train_rows)

    encoder = make_encoder(args)

    timings: dict[str, float] = {}
    start = time.perf_counter()
    encoder.fit(train)
    timings["pq_fit_seconds"] = time.perf_counter() - start

    start = time.perf_counter()
    codes = encoder.transform(vectors)
    timings["encode_seconds"] = time.perf_counter() - start
    codes = np.ascontiguousarray(codes)

    sweep = []
    for k in k_values:
        clusterer = make_clusterer(args, encoder, k)
        start = time.perf_counter()
        predicted = np.asarray(clusterer.fit_predict(codes))
        cluster_seconds = time.perf_counter() - start
        sweep.append(
            {
                "k": int(k),
                "cluster_seconds": float(cluster_seconds),
                "cluster_vectors_per_second": float(len(codes) / cluster_seconds),
                "num_labels": int(len(np.unique(predicted))),
            }
        )

    results = {
        "implementation": args.implementation,
        "rows": int(len(vectors)),
        "dim": int(metadata["dim"]),
        "num_subquantizers": int(args.num_subquantizers),
        "codebook_size": int(args.codebook_size),
        "pq_iterations": int(args.pq_iterations),
        "cluster_iterations": int(args.cluster_iterations),
        "train_rows": int(min(args.train_rows, len(vectors))),
        "timings": timings,
        "thread_settings": thread_settings,
        "sweep": sweep,
    }

    payload = json.dumps(results, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
