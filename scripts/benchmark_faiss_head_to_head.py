#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import site
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

for candidate in reversed(site.getsitepackages()):
    if candidate in sys.path:
        sys.path.remove(candidate)
    sys.path.insert(0, candidate)

import clostera
import numpy as np
from sklearn.cluster import MiniBatchKMeans

from hardening_utils import (
    build_bigann_float32_cache,
    collect_hardware_profile,
    ensure_parent,
    inertia_from_assignments,
    library_versions,
    load_json_or_yaml,
    mean_squared_error,
    sample_assignments_from_centroids,
    sample_bigann_rows,
    set_thread_environment,
    timed_call,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FAISS head-to-head benchmark on SIFT1B prefixes.")
    parser.add_argument("--dataset", choices=["sift1b"], default="sift1b")
    parser.add_argument("--base-bvecs", type=Path, required=True)
    parser.add_argument("--train-bvecs", type=Path)
    parser.add_argument("--float32-cache", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--hardware-profile", type=Path)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--timed-runs", type=int, default=3)
    parser.add_argument("--sample-rows", type=int, default=32_768)
    parser.add_argument("--train-rows", type=int, default=65_536)
    parser.add_argument("--batch-rows", type=int, default=262_144)
    parser.add_argument("--num-subquantizers", type=int, default=16)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--pq-iterations", type=int, default=8)
    parser.add_argument("--cluster-iterations", type=int, default=20)
    parser.add_argument("--opq-iterations", type=int, default=3)
    parser.add_argument("--skip-float-kmeans", action="store_true")
    return parser.parse_args()


def faiss_module(threads: int):
    import faiss

    faiss.omp_set_num_threads(int(threads))
    return faiss


def ensure_vectors_cache(base_bvecs: Path, cache_path: Path, rows: int) -> tuple[np.memmap, int]:
    if not cache_path.exists():
        print(
            json.dumps(
                {
                    "dataset": "sift1b",
                    "stage": "build-float32-cache",
                    "base_bvecs": str(base_bvecs),
                    "output_path": str(cache_path),
                    "rows": int(rows),
                }
            ),
            flush=True,
        )
        build_bigann_float32_cache(base_bvecs, cache_path, rows=rows)
    vectors = np.memmap(cache_path, mode="r", dtype=np.float32, shape=(rows, 128))
    return vectors, 128


def sample_indices(length: int, sample_rows: int) -> np.ndarray:
    sample_rows = min(int(sample_rows), int(length))
    return np.linspace(0, length - 1, num=sample_rows, dtype=np.int64)


def train_matrix(train_bvecs: Path, train_rows: int) -> np.ndarray:
    return sample_bigann_rows(train_bvecs, train_rows)


def temp_codes_path(scratch_dir: Path, prefix: str) -> Path:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(prefix=prefix, suffix=".uint8", dir=scratch_dir, delete=False)
    handle.close()
    return Path(handle.name)


def cleanup_memmap_array(array: np.ndarray | None, path: Path | None) -> None:
    if isinstance(array, np.memmap):
        array.flush()
        mmap_handle = getattr(array, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()
    if path is not None and path.exists():
        path.unlink()


def build_result(
    *,
    method: str,
    k: int,
    final_cluster_count: int,
    pq_fit_seconds: float,
    encode_seconds: float,
    cluster_seconds: float,
    peak_rss_bytes: int,
    reconstruction_mse_sample: float,
    inertia_sample: float,
) -> dict[str, Any]:
    return {
        "method": method,
        "k": int(k),
        "final_cluster_count": int(final_cluster_count),
        "pq_fit_seconds": float(pq_fit_seconds),
        "encode_seconds": float(encode_seconds),
        "cluster_seconds": float(cluster_seconds),
        "end_to_end_seconds": float(pq_fit_seconds + encode_seconds + cluster_seconds),
        "peak_rss_bytes": int(peak_rss_bytes),
        "reconstruction_mse_sample": float(reconstruction_mse_sample),
        "inertia_sample": float(inertia_sample),
    }


def clostera_runner(
    *,
    method: str,
    vectors: np.ndarray,
    sample_rows: np.ndarray,
    train: np.ndarray,
    k: int,
    num_subquantizers: int,
    codebook_size: int,
    pq_iterations: int,
    cluster_iterations: int,
    opq_iterations: int,
    seed: int,
    batch_rows: int,
    scratch_dir: Path,
) -> Callable[[], dict[str, Any]]:
    fastest = method == "clostera-fastest"

    def run() -> dict[str, Any]:
        encoder = clostera.PQEncoder(
            num_subquantizers=num_subquantizers,
            codebook_size=codebook_size,
            iterations=pq_iterations,
            seed=seed,
            opq_iterations=0 if fastest else opq_iterations,
        )
        _encoder, pq_fit_seconds, fit_peak = timed_call(encoder.fit, train)

        codes_path = temp_codes_path(scratch_dir, f"{method}-")
        codes: np.ndarray | None = None
        try:
            codes, encode_seconds, encode_peak = timed_call(
                encoder.transform,
                vectors,
                batch_size=batch_rows,
                output_path=codes_path,
            )
            clusterer = clostera.PQKMeans(
                encoder=encoder,
                k=k,
                iterations=cluster_iterations,
                seed=seed,
            )
            labels, cluster_seconds, cluster_peak = timed_call(clusterer.fit_predict, codes)
            sample_vectors = np.ascontiguousarray(vectors[sample_rows], dtype=np.float32)
            sample_labels = np.asarray(labels[sample_rows], dtype=np.int64)
            sample_codes = encoder.transform(sample_vectors, batch_size=min(batch_rows, len(sample_vectors)))
            reconstructed = np.asarray(encoder.inverse_transform(sample_codes), dtype=np.float32)
            decoded_centroids = np.asarray(encoder.inverse_transform(np.asarray(clusterer.cluster_centers_, dtype=np.uint8)), dtype=np.float32)
            return build_result(
                method=method,
                k=k,
                final_cluster_count=int(np.unique(labels).size),
                pq_fit_seconds=pq_fit_seconds,
                encode_seconds=encode_seconds,
                cluster_seconds=cluster_seconds,
                peak_rss_bytes=max(fit_peak, encode_peak, cluster_peak),
                reconstruction_mse_sample=mean_squared_error(sample_vectors, reconstructed),
                inertia_sample=inertia_from_assignments(sample_vectors, decoded_centroids, sample_labels),
            )
        finally:
            cleanup_memmap_array(codes, codes_path)

    return run


def faiss_float_runner(
    *,
    vectors: np.ndarray,
    sample_rows: np.ndarray,
    k: int,
    iterations: int,
    seed: int,
    threads: int,
) -> Callable[[], dict[str, Any]]:
    def run() -> dict[str, Any]:
        faiss = faiss_module(threads)

        def cluster_all() -> tuple[np.ndarray, np.ndarray]:
            kmeans = faiss.Kmeans(vectors.shape[1], k, niter=iterations, nredo=1, seed=seed, gpu=False, verbose=False)
            kmeans.cp.max_points_per_centroid = max(1, math.ceil(len(vectors) / k))
            kmeans.train(vectors)
            _distances, labels = kmeans.index.search(vectors, 1)
            return np.asarray(kmeans.centroids, dtype=np.float32), np.asarray(labels[:, 0], dtype=np.int64)

        (centroids, labels), cluster_seconds, peak_rss_bytes = timed_call(cluster_all)
        sample_vectors = np.ascontiguousarray(vectors[sample_rows], dtype=np.float32)
        sample_labels = np.asarray(labels[sample_rows], dtype=np.int64)
        return build_result(
            method="faiss-kmeans",
            k=k,
            final_cluster_count=int(np.unique(labels).size),
            pq_fit_seconds=0.0,
            encode_seconds=0.0,
            cluster_seconds=cluster_seconds,
            peak_rss_bytes=peak_rss_bytes,
            reconstruction_mse_sample=0.0,
            inertia_sample=inertia_from_assignments(sample_vectors, centroids, sample_labels),
        )

    return run


def faiss_pq_runner(
    *,
    method: str,
    vectors: np.ndarray,
    sample_rows: np.ndarray,
    train: np.ndarray,
    k: int,
    num_subquantizers: int,
    codebook_size: int,
    pq_iterations: int,
    cluster_iterations: int,
    opq_iterations: int,
    seed: int,
    batch_rows: int,
    threads: int,
    scratch_dir: Path,
) -> Callable[[], dict[str, Any]]:
    bits = int(round(math.log2(codebook_size)))
    if 1 << bits != codebook_size:
        raise ValueError("codebook_size must be a power of two for FAISS")

    def build_codec():
        faiss = faiss_module(threads)
        if method == "faiss-opq-pq":
            opq = faiss.OPQMatrix(vectors.shape[1], num_subquantizers)
            opq.niter = opq_iterations
            opq.niter_pq = pq_iterations
            codec = faiss.IndexPreTransform(opq, faiss.IndexPQ(vectors.shape[1], num_subquantizers, bits))
            faiss.downcast_index(codec.index).pq.cp.niter = pq_iterations
            return faiss, codec
        codec = faiss.IndexPQ(vectors.shape[1], num_subquantizers, bits)
        codec.pq.cp.niter = pq_iterations
        return faiss, codec

    def encode_chunks(codec: Any, codes_path: Path) -> np.ndarray:
        code_size = int(codec.sa_code_size())
        codes = np.memmap(codes_path, mode="w+", dtype=np.uint8, shape=(len(vectors), code_size))
        for start in range(0, len(vectors), batch_rows):
            end = min(start + batch_rows, len(vectors))
            batch = np.ascontiguousarray(vectors[start:end], dtype=np.float32)
            codes[start:end] = codec.sa_encode(batch)
        codes.flush()
        return codes

    def cluster_codes(codec: Any, faiss: Any, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        clustering = faiss.Clustering(vectors.shape[1], k)
        clustering.niter = cluster_iterations
        clustering.nredo = 1
        clustering.seed = seed
        clustering.verbose = False
        assign_index = faiss.IndexFlatL2(vectors.shape[1])
        clustering.train_encoded(codes, codec, assign_index)
        labels = np.empty(len(vectors), dtype=np.int64)
        for start in range(0, len(vectors), batch_rows):
            end = min(start + batch_rows, len(vectors))
            batch = np.ascontiguousarray(vectors[start:end], dtype=np.float32)
            _distances, indices = assign_index.search(batch, 1)
            labels[start:end] = indices[:, 0]
        centroids = faiss.vector_to_array(clustering.centroids).reshape(k, vectors.shape[1])
        return np.ascontiguousarray(centroids, dtype=np.float32), labels

    def run() -> dict[str, Any]:
        faiss, codec = build_codec()
        _codec, pq_fit_seconds, fit_peak = timed_call(codec.train, train)
        codes_path = temp_codes_path(scratch_dir, f"{method}-")
        codes: np.ndarray | None = None
        try:
            codes, encode_seconds, encode_peak = timed_call(encode_chunks, codec, codes_path)
            (centroids, labels), cluster_seconds, cluster_peak = timed_call(cluster_codes, codec, faiss, codes)
            sample_vectors = np.ascontiguousarray(vectors[sample_rows], dtype=np.float32)
            sample_labels = np.asarray(labels[sample_rows], dtype=np.int64)
            sample_codes = codec.sa_encode(sample_vectors)
            reconstructed = np.asarray(codec.sa_decode(sample_codes), dtype=np.float32)
            return build_result(
                method=method,
                k=k,
                final_cluster_count=int(np.unique(labels).size),
                pq_fit_seconds=pq_fit_seconds,
                encode_seconds=encode_seconds,
                cluster_seconds=cluster_seconds,
                peak_rss_bytes=max(fit_peak, encode_peak, cluster_peak),
                reconstruction_mse_sample=mean_squared_error(sample_vectors, reconstructed),
                inertia_sample=inertia_from_assignments(sample_vectors, centroids, sample_labels),
            )
        finally:
            cleanup_memmap_array(codes, codes_path)

    return run


def minibatch_runner(
    *,
    vectors: np.ndarray,
    sample_rows: np.ndarray,
    k: int,
    iterations: int,
    seed: int,
) -> Callable[[], dict[str, Any]]:
    batch_size = min(16_384, max(1_024, k * 64))

    def run() -> dict[str, Any]:
        clusterer = MiniBatchKMeans(
            n_clusters=k,
            random_state=seed,
            n_init=1,
            batch_size=batch_size,
            max_iter=iterations,
            reassignment_ratio=0.0,
            compute_labels=True,
            init="k-means++",
        )
        labels, cluster_seconds, peak_rss_bytes = timed_call(clusterer.fit_predict, vectors)
        sample_vectors = np.ascontiguousarray(vectors[sample_rows], dtype=np.float32)
        sample_labels = np.asarray(labels[sample_rows], dtype=np.int64)
        return build_result(
            method="sklearn-minibatch-kmeans",
            k=k,
            final_cluster_count=int(np.unique(labels).size),
            pq_fit_seconds=0.0,
            encode_seconds=0.0,
            cluster_seconds=cluster_seconds,
            peak_rss_bytes=peak_rss_bytes,
            reconstruction_mse_sample=0.0,
            inertia_sample=inertia_from_assignments(sample_vectors, np.asarray(clusterer.cluster_centers_, dtype=np.float32), sample_labels),
        )

    return run


def main() -> None:
    args = parse_args()
    threads = set_thread_environment(args.threads)
    hardware = (
        load_json_or_yaml(args.hardware_profile)
        if args.hardware_profile is not None and args.hardware_profile.exists()
        else collect_hardware_profile(threads=threads, storage_path=args.float32_cache.parent)
    )
    vectors, dim = ensure_vectors_cache(args.base_bvecs, args.float32_cache, args.rows)
    if dim != 128:
        raise ValueError(f"expected SIFT1B dim 128, got {dim}")
    sample_rows = sample_indices(len(vectors), args.sample_rows)
    train_source = args.train_bvecs or args.base_bvecs
    train = train_matrix(train_source, args.train_rows)
    scratch_dir = args.output_json.parent / "_scratch" / f"{args.dataset}-{args.rows}"

    methods: dict[str, Callable[[], dict[str, Any]]] = {
        "faiss-pq": faiss_pq_runner(
            method="faiss-pq",
            vectors=vectors,
            sample_rows=sample_rows,
            train=train,
            k=args.k,
            num_subquantizers=args.num_subquantizers,
            codebook_size=args.codebook_size,
            pq_iterations=args.pq_iterations,
            cluster_iterations=args.cluster_iterations,
            opq_iterations=0,
            seed=args.seed,
            batch_rows=args.batch_rows,
            threads=args.threads,
            scratch_dir=scratch_dir,
        ),
        "faiss-opq-pq": faiss_pq_runner(
            method="faiss-opq-pq",
            vectors=vectors,
            sample_rows=sample_rows,
            train=train,
            k=args.k,
            num_subquantizers=args.num_subquantizers,
            codebook_size=args.codebook_size,
            pq_iterations=args.pq_iterations,
            cluster_iterations=args.cluster_iterations,
            opq_iterations=args.opq_iterations,
            seed=args.seed,
            batch_rows=args.batch_rows,
            threads=args.threads,
            scratch_dir=scratch_dir,
        ),
        "clostera-fastest": clostera_runner(
            method="clostera-fastest",
            vectors=vectors,
            sample_rows=sample_rows,
            train=train,
            k=args.k,
            num_subquantizers=args.num_subquantizers,
            codebook_size=args.codebook_size,
            pq_iterations=args.pq_iterations,
            cluster_iterations=args.cluster_iterations,
            opq_iterations=0,
            seed=args.seed,
            batch_rows=args.batch_rows,
            scratch_dir=scratch_dir,
        ),
        "clostera-quality": clostera_runner(
            method="clostera-quality",
            vectors=vectors,
            sample_rows=sample_rows,
            train=train,
            k=args.k,
            num_subquantizers=args.num_subquantizers,
            codebook_size=args.codebook_size,
            pq_iterations=args.pq_iterations,
            cluster_iterations=args.cluster_iterations,
            opq_iterations=args.opq_iterations,
            seed=args.seed,
            batch_rows=args.batch_rows,
            scratch_dir=scratch_dir,
        ),
    }
    if not args.skip_float_kmeans:
        methods["faiss-kmeans"] = faiss_float_runner(
            vectors=vectors,
            sample_rows=sample_rows,
            k=args.k,
            iterations=args.cluster_iterations,
            seed=args.seed,
            threads=args.threads,
        )
    if len(vectors) <= 1_000_000:
        methods["sklearn-minibatch-kmeans"] = minibatch_runner(
            vectors=vectors,
            sample_rows=sample_rows,
            k=args.k,
            iterations=args.cluster_iterations,
            seed=args.seed,
        )

    results: dict[str, Any] = {}
    for method, runner in methods.items():
        print(
            json.dumps(
                {
                    "dataset": args.dataset,
                    "rows": int(args.rows),
                    "stage": "start-method",
                    "method": method,
                }
            ),
            flush=True,
        )
        results[method] = run_with_warmup(
            runner,
            warmup_runs=args.warmup_runs,
            timed_runs=args.timed_runs,
        )
        print(
            json.dumps(
                {
                    "dataset": args.dataset,
                    "rows": int(args.rows),
                    "stage": "done-method",
                    "method": method,
                }
            ),
            flush=True,
        )
    payload = {
        "dataset": args.dataset,
        "rows": int(args.rows),
        "dim": dim,
        "k": int(args.k),
        "num_subquantizers": int(args.num_subquantizers),
        "codebook_size": int(args.codebook_size),
        "pq_iterations": int(args.pq_iterations),
        "cluster_iterations": int(args.cluster_iterations),
        "opq_iterations": int(args.opq_iterations),
        "hardware": hardware,
        "versions": library_versions(),
        "train_bvecs": str(train_source),
        "results": results,
    }
    ensure_parent(args.output_json)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"output_json": str(args.output_json), "rows": int(args.rows), "methods": len(results)}, indent=2))


if __name__ == "__main__":
    main()
