#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, v_measure_score
from sklearn.metrics.cluster import contingency_matrix

import clostera
from external_bench_utils import evenly_spaced_indices, open_synthetic_vectors, timed_call


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark clostera clustering on very large synthetic datasets.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--variant", choices=["fastest", "quality", "both"], default="both")
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument(
        "--metric",
        choices=["l2", "euclidean", "cosine", "cosine-similarity"],
        required=True,
    )
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--num-subquantizers", type=int, default=16)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--opq-iterations", type=int, default=3)
    parser.add_argument("--max-ram-bytes", type=int, default=32 << 30)
    parser.add_argument("--sample-rows", type=int, default=131_072)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def apply_thread_settings(threads: int) -> None:
    if threads <= 0:
        return
    text = str(threads)
    for key in (
        "OPENBLAS_NUM_THREADS",
        "GOTO_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OMP_THREAD_LIMIT",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[key] = text
    os.environ["OMP_DYNAMIC"] = "FALSE"
    os.environ["MKL_DYNAMIC"] = "FALSE"


def purity_score(truth: np.ndarray, predicted: np.ndarray) -> float:
    counts = contingency_matrix(truth, predicted, sparse=False)
    return float(counts.max(axis=0).sum() / counts.sum())


def run_variant(
    *,
    name: str,
    algorithm: str,
    vectors: np.ndarray,
    truth: np.ndarray | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    clusterer = clostera.Clusterer(
        k=args.k,
        metric=args.metric,
        algorithm=algorithm,
        num_subquantizers=args.num_subquantizers,
        codebook_size=args.codebook_size,
        iterations=args.iterations,
        opq_iterations=args.opq_iterations,
        seed=args.seed,
    )
    labels, fit_seconds, peak_rss = timed_call(
        clusterer.fit_transform,
        vectors,
        max_ram_bytes=args.max_ram_bytes,
    )

    sample_indices = evenly_spaced_indices(len(vectors), args.sample_rows)
    sample_labels = np.asarray(labels[sample_indices], dtype=np.int32)
    result: dict[str, Any] = {
        "variant": name,
        "algorithm": algorithm,
        "rows": int(len(vectors)),
        "dim": int(vectors.shape[1]),
        "metric": args.metric,
        "k": int(clusterer.k_ if hasattr(clusterer, "k_") else args.k),
        "fit_seconds": fit_seconds,
        "peak_rss_bytes": peak_rss,
        "vectors_per_second": float(len(vectors) / fit_seconds),
        "max_ram_bytes": args.max_ram_bytes,
        "sample_rows": int(len(sample_indices)),
    }
    if truth is not None:
        sample_truth = np.asarray(truth[sample_indices], dtype=np.int32)
        result.update(
            {
                "adjusted_rand_index": float(adjusted_rand_score(sample_truth, sample_labels)),
                "normalized_mutual_info": float(normalized_mutual_info_score(sample_truth, sample_labels)),
                "v_measure": float(v_measure_score(sample_truth, sample_labels)),
                "purity": float(purity_score(sample_truth, sample_labels)),
            }
        )
    return result


def main() -> None:
    args = parse_args()
    apply_thread_settings(args.threads)
    scratch_dir = args.output_json.parent / "_scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(scratch_dir)
    os.environ.setdefault("TMPDIR", str(scratch_dir))

    vectors, truth, metadata = open_synthetic_vectors(args.dataset_dir)
    variants: list[tuple[str, str]] = []
    if args.variant in {"fastest", "both"}:
        variants.append(("clostera-fastest", "clostera-fastest"))
    if args.variant in {"quality", "both"}:
        variants.append(("clostera-auto", "auto"))

    results = [
        run_variant(name=name, algorithm=algorithm, vectors=vectors, truth=truth, args=args)
        for name, algorithm in variants
    ]

    payload = {
        "dataset_dir": str(args.dataset_dir),
        "metadata": metadata,
        "threads": args.threads,
        "metric": args.metric,
        "results": results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
