#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    v_measure_score,
)
from sklearn.metrics.cluster import contingency_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one implementation against a synthetic dataset.")
    parser.add_argument("--implementation", choices=["original", "baseline", "enhanced"], required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=65_536)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--metric-sample-rows", type=int, default=131_072)
    parser.add_argument("--num-subquantizers", type=int, default=64)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--pq-iterations", type=int, default=8)
    parser.add_argument("--cluster-k", type=int, default=64)
    parser.add_argument("--cluster-iterations", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--opq-iterations", type=int, default=0)
    parser.add_argument("--blas-threads", type=int, default=1)
    parser.add_argument("--omp-threads", type=int, default=1)
    parser.add_argument("--rayon-threads", type=int, default=0)
    parser.add_argument("--rotation-batch-mib", type=int, default=0)
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def load_metadata(dataset_dir: Path) -> dict[str, Any]:
    return json.loads((dataset_dir / "metadata.json").read_text())


def open_dataset(dataset_dir: Path, max_rows: int) -> tuple[np.memmap, np.memmap, dict[str, Any]]:
    metadata = load_metadata(dataset_dir)
    rows = metadata["rows"] if max_rows <= 0 else min(metadata["rows"], max_rows)
    dim = metadata["dim"]
    vectors = np.memmap(dataset_dir / metadata["vectors_path"], mode="r", dtype=np.float32, shape=(metadata["rows"], dim))
    labels = np.memmap(dataset_dir / metadata["labels_path"], mode="r", dtype=np.int32, shape=(metadata["rows"],))
    return vectors[:rows], labels[:rows], metadata


def evenly_spaced_rows(matrix: np.ndarray, count: int) -> np.ndarray:
    count = min(count, len(matrix))
    if count == len(matrix):
        return np.ascontiguousarray(matrix)
    indices = np.linspace(0, len(matrix) - 1, num=count, dtype=np.int64)
    return np.ascontiguousarray(matrix[indices])


def evenly_spaced_indices(length: int, count: int) -> np.ndarray:
    count = min(count, length)
    return np.linspace(0, length - 1, num=count, dtype=np.int64)


def purity_score(truth: np.ndarray, predicted: np.ndarray) -> float:
    counts = contingency_matrix(truth, predicted, sparse=False)
    return float(counts.max(axis=0).sum() / counts.sum())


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

        encoder = pqkmeans.encoder.PQEncoder(
            iteration=args.pq_iterations,
            num_subdim=args.num_subquantizers,
            Ks=args.codebook_size,
        )
        return encoder

    import clostera

    encoder_kwargs = {
        "num_subquantizers": args.num_subquantizers,
        "codebook_size": args.codebook_size,
        "iterations": args.pq_iterations,
        "seed": args.seed,
    }
    if args.implementation == "enhanced":
        encoder_kwargs["opq_iterations"] = args.opq_iterations
    encoder = clostera.PQEncoder(**encoder_kwargs)
    return encoder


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


def decode_cluster_centers(encoder: Any, centers: np.ndarray) -> np.ndarray:
    return np.asarray(encoder.inverse_transform(np.asarray(centers, dtype=np.uint8)), dtype=np.float32)


def main() -> None:
    args = parse_args()
    thread_settings = apply_thread_settings(args)

    vectors, truth, metadata = open_dataset(args.dataset_dir, args.max_rows)
    train = evenly_spaced_rows(vectors, args.train_rows)
    metric_indices = evenly_spaced_indices(len(vectors), args.metric_sample_rows)
    metric_vectors = np.ascontiguousarray(vectors[metric_indices], dtype=np.float32)
    metric_truth = np.asarray(truth[metric_indices], dtype=np.int32)

    encoder = make_encoder(args)

    timings: dict[str, float] = {}

    start = time.perf_counter()
    encoder.fit(train)
    timings["pq_fit_seconds"] = time.perf_counter() - start

    clusterer = make_clusterer(args, encoder)

    start = time.perf_counter()
    codes = encoder.transform(vectors)
    timings["encode_seconds"] = time.perf_counter() - start

    metric_codes = np.ascontiguousarray(codes[metric_indices], dtype=np.uint8)
    start = time.perf_counter()
    reconstructed = np.asarray(encoder.inverse_transform(metric_codes), dtype=np.float32)
    timings["decode_sample_seconds"] = time.perf_counter() - start
    reconstruction_mse = float(np.mean((metric_vectors - reconstructed) ** 2))

    start = time.perf_counter()
    predicted = np.asarray(clusterer.fit_predict(codes), dtype=np.int32)
    timings["cluster_seconds"] = time.perf_counter() - start

    metric_predicted = predicted[metric_indices]
    cluster_centers = np.asarray(clusterer.cluster_centers_, dtype=np.uint8)
    decoded_centers = decode_cluster_centers(encoder, cluster_centers)
    assigned_centers = decoded_centers[metric_predicted]
    assigned_center_mse = float(np.mean((metric_vectors - assigned_centers) ** 2))

    results = {
        "implementation": args.implementation,
        "rows": int(len(vectors)),
        "dim": int(metadata["dim"]),
        "clusters": int(args.cluster_k),
        "num_subquantizers": int(args.num_subquantizers),
        "codebook_size": int(args.codebook_size),
        "pq_iterations": int(args.pq_iterations),
        "cluster_iterations": int(args.cluster_iterations),
        "opq_iterations": int(args.opq_iterations if args.implementation == "enhanced" else 0),
        "thread_settings": thread_settings,
        "timings": timings,
        "encode_vectors_per_second": float(len(vectors) / timings["encode_seconds"]),
        "cluster_vectors_per_second": float(len(vectors) / timings["cluster_seconds"]),
        "reconstruction_mse_sample": reconstruction_mse,
        "assigned_center_mse_sample": assigned_center_mse,
        "adjusted_rand_index": float(adjusted_rand_score(metric_truth, metric_predicted)),
        "normalized_mutual_info": float(normalized_mutual_info_score(metric_truth, metric_predicted)),
        "v_measure": float(v_measure_score(metric_truth, metric_predicted)),
        "purity": float(purity_score(metric_truth, metric_predicted)),
    }

    payload = json.dumps(results, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
