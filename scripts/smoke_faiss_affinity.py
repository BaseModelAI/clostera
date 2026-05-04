#!/usr/bin/env python3
"""Smoke-test FAISS benchmark worker isolation and CPU affinity.

This reproduces the benchmark failure mode where the parent process main thread
is narrowed to CPU 0 after OpenMP/Rayon initialization.  The timeout worker must
use a safe process start method and restore the requested benchmark mask before
importing/running FAISS work.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from benchmark_grand_clustering_sweep import (
    assign_with_centroids,
    faiss_clustering,
    faiss_flat_index,
    faiss_module,
)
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
    task_dir = Path("/proc/self/task")
    if not task_dir.exists():
        return []
    counts: Counter[str] = Counter()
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


def faiss_omp_threads(faiss: Any) -> int | None:
    getter = getattr(faiss, "omp_get_max_threads", None)
    if getter is None:
        return None
    return int(getter())


def faiss_dense_worker(*, n: int, dim: int, k: int, threads: int, seed: int) -> dict[str, Any]:
    before = affinity_info()
    rng = np.random.default_rng(seed)
    vectors = np.ascontiguousarray(rng.standard_normal((n, dim)).astype(np.float32))
    faiss = faiss_module(threads)
    clustering = faiss_clustering(faiss, dim, k, metric="sqeuclidean", iterations=3, seed=seed)
    index = faiss_flat_index(faiss, dim, "sqeuclidean")
    clustering.train(vectors, index)
    centroids = np.ascontiguousarray(faiss.vector_to_array(clustering.centroids).reshape(k, dim), dtype=np.float32)
    labels = assign_with_centroids(
        faiss=faiss,
        vectors=vectors,
        centroids=centroids,
        metric="sqeuclidean",
        batch_rows=4096,
    )
    return {
        "worker": "faiss_dense_kmeans",
        "affinity_before": before,
        "affinity_after": affinity_info(),
        "thread_masks": thread_mask_counts(),
        "faiss_omp_threads": faiss_omp_threads(faiss),
        "label_checksum": int(np.asarray(labels, dtype=np.int64).sum()),
    }


def faiss_pq_worker(*, n: int, dim: int, k: int, threads: int, seed: int) -> dict[str, Any]:
    before = affinity_info()
    rng = np.random.default_rng(seed)
    vectors = np.ascontiguousarray(rng.standard_normal((n, dim)).astype(np.float32))
    train = np.ascontiguousarray(vectors[: min(n, 4096)], dtype=np.float32)
    faiss = faiss_module(threads)
    codec = faiss.IndexPQ(dim, 8, 4)
    codec.pq.cp.niter = 2
    codec.train(train)
    codes = codec.sa_encode(vectors)
    clustering = faiss_clustering(faiss, dim, k, metric="sqeuclidean", iterations=3, seed=seed)
    assign_index = faiss_flat_index(faiss, dim, "sqeuclidean")
    clustering.train_encoded(codes, codec, assign_index)
    centroids = np.ascontiguousarray(faiss.vector_to_array(clustering.centroids).reshape(k, dim), dtype=np.float32)
    labels = assign_with_centroids(
        faiss=faiss,
        vectors=vectors,
        centroids=centroids,
        metric="sqeuclidean",
        batch_rows=4096,
    )
    return {
        "worker": "faiss_pq_encoded",
        "affinity_before": before,
        "affinity_after": affinity_info(),
        "thread_masks": thread_mask_counts(),
        "faiss_omp_threads": faiss_omp_threads(faiss),
        "code_checksum": int(np.asarray(codes, dtype=np.uint64).sum()),
        "label_checksum": int(np.asarray(labels, dtype=np.int64).sum()),
    }


def validate(name: str, payload: dict[str, Any], expected_cpus: int, expected_threads: int) -> None:
    before = int(payload["affinity_before"]["count"])
    after = int(payload["affinity_after"]["count"])
    omp_threads = payload.get("faiss_omp_threads")
    thread_masks = dict(payload.get("thread_masks") or [])
    if before != expected_cpus or after != expected_cpus:
        raise SystemExit(f"{name}: expected affinity count {expected_cpus}, got before={before} after={after}")
    if omp_threads is not None and int(omp_threads) != int(expected_threads):
        raise SystemExit(f"{name}: expected FAISS OMP threads {expected_threads}, got {omp_threads}")
    if int(thread_masks.get("0", 0)) >= max(2, expected_threads // 2):
        raise SystemExit(f"{name}: too many worker threads pinned to CPU 0: {thread_masks}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-affinity", default=os.environ.get("CLOSTERA_CPU_AFFINITY", "0-63"))
    parser.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "64")))
    parser.add_argument("--n", type=int, default=8192)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()

    requested_affinity = parse_cpu_list(args.cpu_affinity)
    if hasattr(os, "sched_setaffinity"):
        # Simulate the OpenMP/Rayon main-thread binding bug.
        os.sched_setaffinity(0, {requested_affinity[0]})
    parent_bad_affinity = affinity_info()

    dense = run_with_timeout(
        faiss_dense_worker,
        timeout_seconds=args.timeout_seconds,
        start_method="spawn",
        cpu_affinity=requested_affinity,
        n=args.n,
        dim=args.dim,
        k=args.k,
        threads=args.threads,
        seed=args.seed,
    )
    pq = run_with_timeout(
        faiss_pq_worker,
        timeout_seconds=args.timeout_seconds,
        start_method="spawn",
        cpu_affinity=requested_affinity,
        n=args.n,
        dim=args.dim,
        k=args.k,
        threads=args.threads,
        seed=args.seed,
    )

    validate("faiss_dense_kmeans", dense, len(requested_affinity), args.threads)
    validate("faiss_pq_encoded", pq, len(requested_affinity), args.threads)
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
