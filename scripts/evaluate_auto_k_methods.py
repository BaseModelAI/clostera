#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

import clostera
from clostera._clostera import _RustPQKMeans

from generate_synthetic_dataset import (
    generate_chunk,
    generate_distribution_state,
    row_cluster_ids,
)


DEFAULT_CANDIDATES = [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128]


@dataclass(frozen=True)
class Scenario:
    name: str
    distribution: str
    dim: int
    noise: float
    num_subquantizers: int
    codebook_size: int
    train_rows: int
    pq_iterations: int
    cluster_iterations: int
    opq_iterations: int
    points_per_cluster: int
    block_size: int | None = None
    active_block_ratio: float | None = None
    anisotropy: float | None = None
    degrees_of_freedom: float | None = None


SCENARIOS = [
    Scenario(
        name="gaussian_mixture",
        distribution="gaussian_mixture",
        dim=256,
        noise=0.16,
        num_subquantizers=16,
        codebook_size=64,
        train_rows=16_384,
        pq_iterations=6,
        cluster_iterations=6,
        opq_iterations=3,
        points_per_cluster=384,
    ),
    Scenario(
        name="anisotropic_gaussian",
        distribution="anisotropic_gaussian",
        dim=256,
        noise=0.14,
        num_subquantizers=16,
        codebook_size=64,
        train_rows=16_384,
        pq_iterations=6,
        cluster_iterations=6,
        opq_iterations=3,
        points_per_cluster=384,
        anisotropy=1.1,
    ),
    Scenario(
        name="student_t",
        distribution="student_t",
        dim=256,
        noise=0.11,
        num_subquantizers=16,
        codebook_size=64,
        train_rows=16_384,
        pq_iterations=6,
        cluster_iterations=6,
        opq_iterations=3,
        points_per_cluster=384,
        degrees_of_freedom=2.5,
    ),
    Scenario(
        name="block_mixed",
        distribution="block_mixed",
        dim=2048,
        noise=0.18,
        num_subquantizers=64,
        codebook_size=64,
        train_rows=16_384,
        pq_iterations=6,
        cluster_iterations=6,
        opq_iterations=3,
        points_per_cluster=256,
        block_size=32,
        active_block_ratio=0.125,
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Rust-side auto-K methods across benchmark families.")
    parser.add_argument("--output-json", type=Path, default=Path("benchmarks/results/auto-k-methods.json"))
    parser.add_argument("--true-ks", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    parser.add_argument("--chunk-rows", type=int, default=2048)
    parser.add_argument("--sample-rows", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def evenly_spaced_rows(matrix: np.ndarray, count: int) -> np.ndarray:
    count = min(count, len(matrix))
    if count == len(matrix):
        return np.ascontiguousarray(matrix, dtype=np.float32)
    indices = np.linspace(0, len(matrix) - 1, num=count, dtype=np.int64)
    return np.ascontiguousarray(matrix[indices], dtype=np.float32)


def build_namespace(
    scenario: Scenario,
    *,
    true_k: int,
    rows: int,
    seed: int,
    chunk_rows: int,
) -> SimpleNamespace:
    payload: dict[str, Any] = {
        "distribution": scenario.distribution,
        "rows": rows,
        "dim": scenario.dim,
        "clusters": true_k,
        "chunk_rows": chunk_rows,
        "seed": seed,
        "noise": scenario.noise,
        "active_block_ratio": scenario.active_block_ratio if scenario.active_block_ratio is not None else 0.125,
        "block_size": scenario.block_size if scenario.block_size is not None else 32,
        "anisotropy": scenario.anisotropy if scenario.anisotropy is not None else 2.5,
        "degrees_of_freedom": scenario.degrees_of_freedom if scenario.degrees_of_freedom is not None else 3.0,
    }
    return SimpleNamespace(**payload)


def generate_dataset(
    scenario: Scenario,
    *,
    true_k: int,
    seed: int,
    chunk_rows: int,
) -> tuple[np.ndarray, np.ndarray]:
    rows = scenario.points_per_cluster * true_k
    args = build_namespace(
        scenario,
        true_k=true_k,
        rows=rows,
        seed=seed,
        chunk_rows=chunk_rows,
    )
    centers, artifacts, _ = generate_distribution_state(args)
    vectors = np.empty((rows, scenario.dim), dtype=np.float32)
    labels = np.empty(rows, dtype=np.int32)

    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        cluster_ids = row_cluster_ids(start, stop, true_k, seed)
        chunk_rng = np.random.default_rng(np.random.SeedSequence([seed, start, stop]))
        chunk = generate_chunk(
            args,
            centers=centers,
            artifacts=artifacts,
            cluster_ids=cluster_ids,
            chunk_rng=chunk_rng,
        )
        vectors[start:stop] = chunk
        labels[start:stop] = cluster_ids

    return np.ascontiguousarray(vectors), labels


def analyze_case(
    scenario: Scenario,
    *,
    true_k: int,
    seed: int,
    chunk_rows: int,
    sample_rows: int,
) -> dict[str, Any]:
    vectors, labels = generate_dataset(
        scenario,
        true_k=true_k,
        seed=seed,
        chunk_rows=chunk_rows,
    )

    encoder = clostera.PQEncoder(
        num_subquantizers=scenario.num_subquantizers,
        codebook_size=scenario.codebook_size,
        iterations=scenario.pq_iterations,
        seed=seed,
        opq_iterations=scenario.opq_iterations,
    )
    encoder.fit(evenly_spaced_rows(vectors, scenario.train_rows))
    codes = encoder.transform(vectors)

    candidates = [value for value in DEFAULT_CANDIDATES if value <= len(vectors)]
    analysis = _RustPQKMeans.analyze_k_candidates(
        np.ascontiguousarray(encoder.codewords, dtype=np.float32),
        np.ascontiguousarray(codes, dtype=np.uint8),
        candidates,
        scenario.cluster_iterations,
        seed,
        False,
        1 << 30,
        min(sample_rows, len(vectors)),
        "centroid_silhouette",
    )
    selected_by_method = {
        str(method): int(value) for method, value in dict(analysis["selected_by_method"]).items()
    }

    return {
        "scenario": scenario.name,
        "distribution": scenario.distribution,
        "true_k": true_k,
        "rows": int(len(vectors)),
        "dim": scenario.dim,
        "seed": seed,
        "candidates": [int(value) for value in np.asarray(analysis["candidate_ks"], dtype=np.int32)],
        "selected_by_method": selected_by_method,
        "sample_size": int(analysis["sample_size"]),
        "scores": {
            "inertia": np.asarray(analysis["inertia"], dtype=np.float64).tolist(),
            "bic": np.asarray(analysis["bic"], dtype=np.float64).tolist(),
            "davies_bouldin": np.asarray(analysis["davies_bouldin"], dtype=np.float64).tolist(),
            "centroid_silhouette": np.asarray(analysis["centroid_silhouette"], dtype=np.float64).tolist(),
            "elbow": np.asarray(analysis["elbow"], dtype=np.float64).tolist(),
        },
    }


def aggregate(cases: list[dict[str, Any]]) -> dict[str, Any]:
    methods = ["bic", "davies_bouldin", "centroid_silhouette", "elbow"]
    summary: dict[str, Any] = {}

    for method in methods:
        abs_errors = [abs(case["selected_by_method"][method] - case["true_k"]) for case in cases]
        rel_errors = [
            abs(case["selected_by_method"][method] - case["true_k"]) / max(case["true_k"], 1)
            for case in cases
        ]
        exact_matches = sum(case["selected_by_method"][method] == case["true_k"] for case in cases)
        summary[method] = {
            "exact_matches": int(exact_matches),
            "exact_match_rate": float(exact_matches / len(cases)),
            "mean_absolute_error": float(np.mean(abs_errors)),
            "max_absolute_error": int(np.max(abs_errors)),
            "mean_relative_error": float(np.mean(rel_errors)),
        }

    ranked = sorted(
        methods,
        key=lambda method: (
            -summary[method]["exact_match_rate"],
            summary[method]["mean_absolute_error"],
            summary[method]["mean_relative_error"],
        ),
    )
    return {
        "by_method": summary,
        "recommended_default_method": ranked[0],
        "ranking": ranked,
    }


def main() -> None:
    args = parse_args()
    if args.output_json.exists() and not args.force:
        raise FileExistsError(f"{args.output_json} already exists; pass --force to overwrite")
    args.output_json.parent.mkdir(parents=True, exist_ok=True)

    cases: list[dict[str, Any]] = []
    for scenario_index, scenario in enumerate(SCENARIOS):
        for true_k in args.true_ks:
            seed = args.seed + scenario_index * 10_000 + true_k
            print(
                f"evaluating scenario={scenario.name} true_k={true_k} rows={scenario.points_per_cluster * true_k:,}",
                flush=True,
            )
            cases.append(
                analyze_case(
                    scenario,
                    true_k=true_k,
                    seed=seed,
                    chunk_rows=args.chunk_rows,
                    sample_rows=args.sample_rows,
                )
            )

    payload = {
        "true_ks": list(args.true_ks),
        "candidate_template": DEFAULT_CANDIDATES,
        "cases": cases,
        "summary": aggregate(cases),
    }
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
