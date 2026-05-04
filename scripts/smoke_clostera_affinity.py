#!/usr/bin/env python3
"""Smoke-test Clostera benchmark worker isolation and CPU affinity."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import clostera
import numpy as np

from benchmark_grand_clustering_sweep_cached import run_with_timeout


def parse_cpu_list(value: str) -> tuple[int, ...]:
    cpus: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return tuple(sorted(cpus))


def affinity_info() -> dict[str, Any]:
    cpus = tuple(sorted(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else ()
    return {"count": len(cpus), "first": list(cpus[:4]), "last": list(cpus[-4:])}


def thread_mask_counts() -> list[tuple[str, int]]:
    counts: Counter[str] = Counter()
    task_dir = Path("/proc/self/task")
    if not task_dir.exists():
        return []
    for task in task_dir.iterdir():
        try:
            status = (task / "status").read_text()
        except OSError:
            continue
        for line in status.splitlines():
            if line.startswith("Cpus_allowed_list:"):
                counts[line.split("\t", 1)[1]] += 1
                break
    return counts.most_common(16)


def clostera_dense_worker(*, n: int, dim: int, k: int, seed: int) -> dict[str, Any]:
    before = affinity_info()
    rng = np.random.default_rng(seed)
    vectors = np.ascontiguousarray(rng.standard_normal((n, dim)).astype(np.float32))
    clusterer = clostera.DenseKMeans(k=k, iterations=3, seed=seed, metric="sqeuclidean")
    labels = clusterer.fit_predict(vectors)
    return {
        "worker": "clostera_dense",
        "affinity_before": before,
        "affinity_after": affinity_info(),
        "thread_masks": thread_mask_counts(),
        "simd_runtime": clostera.simd_runtime(),
        "label_checksum": int(np.asarray(labels, dtype=np.int64).sum()),
    }


def clostera_pq_worker(*, n: int, dim: int, k: int, seed: int) -> dict[str, Any]:
    before = affinity_info()
    rng = np.random.default_rng(seed)
    vectors = np.ascontiguousarray(rng.standard_normal((n, dim)).astype(np.float32))
    encoder = clostera.PQEncoder(num_subquantizers=8, codebook_size=16, iterations=3, seed=seed)
    encoder.fit(vectors[: min(n, 4096)])
    codes = encoder.transform(vectors)
    clusterer = clostera.PQKMeans(encoder=encoder, k=k, iterations=3, seed=seed, quality_mode="compressed")
    labels = clusterer.fit_predict(codes)
    return {
        "worker": "clostera_pq",
        "affinity_before": before,
        "affinity_after": affinity_info(),
        "thread_masks": thread_mask_counts(),
        "simd_runtime": clostera.simd_runtime(),
        "code_checksum": int(np.asarray(codes, dtype=np.uint64).sum()),
        "label_checksum": int(np.asarray(labels, dtype=np.int64).sum()),
    }


def validate(name: str, payload: dict[str, Any], expected_cpus: int) -> None:
    before = int(payload["affinity_before"]["count"])
    after = int(payload["affinity_after"]["count"])
    thread_masks = dict(payload.get("thread_masks") or [])
    if before != expected_cpus or after != expected_cpus:
        raise SystemExit(f"{name}: expected affinity count {expected_cpus}, got before={before} after={after}")
    if int(thread_masks.get("0", 0)) >= max(2, expected_cpus // 2):
        raise SystemExit(f"{name}: too many worker threads pinned to CPU 0: {thread_masks}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-affinity", default=os.environ.get("CLOSTERA_CPU_AFFINITY", "0-63"))
    parser.add_argument("--n", type=int, default=8192)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()

    requested_affinity = parse_cpu_list(args.cpu_affinity)
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {requested_affinity[0]})
    parent_bad_affinity = affinity_info()

    dense = run_with_timeout(
        clostera_dense_worker,
        timeout_seconds=args.timeout_seconds,
        start_method="spawn",
        cpu_affinity=requested_affinity,
        n=args.n,
        dim=args.dim,
        k=args.k,
        seed=args.seed,
    )
    pq = run_with_timeout(
        clostera_pq_worker,
        timeout_seconds=args.timeout_seconds,
        start_method="spawn",
        cpu_affinity=requested_affinity,
        n=args.n,
        dim=args.dim,
        k=args.k,
        seed=args.seed,
    )

    validate("clostera_dense", dense, len(requested_affinity))
    validate("clostera_pq", pq, len(requested_affinity))
    print(
        json.dumps(
            {
                "status": "ok",
                "parent_bad_affinity": parent_bad_affinity,
                "requested_affinity_count": len(requested_affinity),
                "dense_start_method": "spawn",
                "pq_start_method": "spawn",
                "dense": dense,
                "pq": pq,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
