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
    parser = argparse.ArgumentParser(description="Run one implementation through an N sweep on a synthetic dataset.")
    parser.add_argument("--implementation", choices=["original", "baseline", "enhanced"], required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=32_768)
    parser.add_argument("--num-subquantizers", type=int, default=64)
    parser.add_argument("--codebook-size", type=int, default=64)
    parser.add_argument("--pq-iterations", type=int, default=6)
    parser.add_argument("--cluster-k", type=int, default=64)
    parser.add_argument("--cluster-iterations", type=int, default=4)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--n-values", type=str, required=True)
    parser.add_argument("--warmup-rows", type=int, default=16_384)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--blas-threads", type=int, default=1)
    parser.add_argument("--omp-threads", type=int, default=1)
    parser.add_argument("--rayon-threads", type=int, default=24)
    parser.add_argument("--rotation-batch-mib", type=int, default=0)
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def parse_n_values(raw: str) -> list[int]:
    values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not values:
        raise ValueError("at least one N value is required")
    return values


def load_metadata(dataset_dir: Path) -> dict[str, Any]:
    return json.loads((dataset_dir / "metadata.json").read_text())


def open_dataset(dataset_dir: Path) -> tuple[np.memmap, dict[str, Any]]:
    metadata = load_metadata(dataset_dir)
    dim = metadata["dim"]
    vectors = np.memmap(
        dataset_dir / metadata["vectors_path"],
        mode="r",
        dtype=np.float32,
        shape=(metadata["rows"], dim),
    )
    return vectors, metadata


def evenly_spaced_rows(matrix: np.ndarray, count: int) -> np.ndarray:
    count = min(count, len(matrix))
    if count == len(matrix):
        return np.ascontiguousarray(matrix)
    indices = np.linspace(0, len(matrix) - 1, num=count, dtype=np.int64)
    return np.ascontiguousarray(matrix[indices])


def median_timed_run(repeats: int, func):
    timings: list[float] = []
    last_result = None
    for _ in range(repeats):
        start = time.perf_counter()
        last_result = func()
        timings.append(time.perf_counter() - start)
    return float(np.median(np.asarray(timings, dtype=np.float64))), timings, last_result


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


def make_clusterer(args: argparse.Namespace, encoder: Any):
    if args.implementation == "original":
        import pqkmeans

        return pqkmeans.clustering.PQKMeans(
            encoder=encoder,
            k=args.cluster_k,
            iteration=args.cluster_iterations,
            verbose=False,
        )

    import clostera

    return clostera.PQKMeans(
        encoder=encoder,
        k=args.cluster_k,
        iterations=args.cluster_iterations,
        seed=args.seed,
    )


def main() -> None:
    args = parse_args()
    n_values = parse_n_values(args.n_values)
    if args.repeats <= 0:
        raise ValueError("repeats must be positive")
    thread_settings = apply_thread_settings(args)

    vectors, metadata = open_dataset(args.dataset_dir)
    max_n = max(n_values)
    if max_n > metadata["rows"]:
        raise ValueError(f"requested max N={max_n} exceeds dataset rows={metadata['rows']}")

    train = evenly_spaced_rows(vectors[:max_n], args.train_rows)
    encoder = make_encoder(args)

    fit_start = time.perf_counter()
    encoder.fit(train)
    pq_fit_seconds = time.perf_counter() - fit_start

    warmup_vectors = evenly_spaced_rows(vectors[:max_n], args.warmup_rows)
    warmup_codes = np.ascontiguousarray(encoder.transform(warmup_vectors))
    warmup_clusterer = make_clusterer(args, encoder)
    _ = np.asarray(warmup_clusterer.fit_predict(warmup_codes))

    sweep = []
    for n in n_values:
        subset = np.ascontiguousarray(vectors[:n], dtype=np.float32)

        encode_seconds, encode_runs, codes = median_timed_run(
            args.repeats,
            lambda: np.ascontiguousarray(encoder.transform(subset)),
        )

        cluster_seconds, cluster_runs, predicted = median_timed_run(
            args.repeats,
            lambda: np.asarray(make_clusterer(args, encoder).fit_predict(codes)),
        )

        sweep.append(
            {
                "rows": int(n),
                "encode_seconds": float(encode_seconds),
                "encode_vectors_per_second": float(n / encode_seconds),
                "encode_seconds_runs": [float(value) for value in encode_runs],
                "cluster_seconds": float(cluster_seconds),
                "cluster_vectors_per_second": float(n / cluster_seconds),
                "cluster_seconds_runs": [float(value) for value in cluster_runs],
                "num_labels": int(len(np.unique(predicted))),
            }
        )

    results = {
        "implementation": args.implementation,
        "rows": int(metadata["rows"]),
        "dim": int(metadata["dim"]),
        "cluster_k": int(args.cluster_k),
        "num_subquantizers": int(args.num_subquantizers),
        "codebook_size": int(args.codebook_size),
        "pq_iterations": int(args.pq_iterations),
        "cluster_iterations": int(args.cluster_iterations),
        "train_rows": int(min(args.train_rows, max_n)),
        "warmup_rows": int(min(args.warmup_rows, max_n)),
        "repeats": int(args.repeats),
        "timings": {"pq_fit_seconds": float(pq_fit_seconds)},
        "thread_settings": thread_settings,
        "sweep": sweep,
    }

    payload = json.dumps(results, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
