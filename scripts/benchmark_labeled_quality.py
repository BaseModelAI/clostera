#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import site
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

for candidate in reversed(site.getsitepackages()):
    if candidate in sys.path:
        sys.path.remove(candidate)
    sys.path.insert(0, candidate)

import clostera
import numpy as np
from clostera._clostera import _RustPQKMeans
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits

from hardening_utils import (
    clustering_quality,
    collect_hardware_profile,
    ensure_parent,
    inertia_from_assignments,
    library_versions,
    load_fixed_size_list_parquet,
    load_json_or_yaml,
    load_labels_parquet,
    mean_squared_error,
    run_with_warmup,
    sample_assignments_from_centroids,
    set_thread_environment,
    summarize_numeric_runs,
    timed_call,
)

REQUIRED_K_GRID_VALUES = (32, 64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark labeled embedding datasets against clostera, FAISS, sklearn, and the original pqkmeans.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        action="append",
        required=True,
        help="Directory produced by build_labeled_dataset.py. Repeat for multiple datasets.",
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--hardware-profile", type=Path)
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--timed-runs", type=int, default=3)
    parser.add_argument("--sample-rows", type=int, default=32_768)
    parser.add_argument("--train-rows", type=int, default=65_536)
    parser.add_argument("--batch-rows", type=int, default=262_144)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--pq-iterations", type=int, default=8)
    parser.add_argument("--cluster-iterations", type=int, default=20)
    parser.add_argument("--opq-iterations", type=int, default=3)
    parser.add_argument("--vector-column", type=str, default="vector")
    parser.add_argument("--label-column", type=str, default="label")
    parser.add_argument("--k-multipliers", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0])
    parser.add_argument("--auto-k-sample-rows", type=int, default=32_768)
    parser.add_argument(
        "--methods",
        type=str,
        default="",
        help="Comma-separated subset of benchmark methods to run. Default: all.",
    )
    return parser.parse_args()


def infer_num_subquantizers(dim: int) -> int:
    encoder = clostera.PQEncoder()
    encoder._resolved_dim = dim  # type: ignore[attr-defined]
    encoder._resolved_num_subquantizers = None  # type: ignore[attr-defined]
    from clostera.api import _infer_num_subquantizers  # local import to keep public API clean

    return int(_infer_num_subquantizers(dim))


def k_values(true_k: int, multipliers: list[float], rows: int) -> list[int]:
    values = {max(2, int(round(true_k * multiplier))) for multiplier in multipliers}
    values.add(int(true_k))
    values.update(REQUIRED_K_GRID_VALUES)
    return sorted(value for value in values if value <= rows)


def supplementary_k_grid(method: str, *, true_k: int, full_grid: list[int]) -> list[int]:
    if method in {"sklearn-minibatch-kmeans", "original-pqkmeans"}:
        return [int(true_k)]
    return list(full_grid)


def dataset_payload(dataset_dir: Path, *, vector_column: str, label_column: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    vectors = load_fixed_size_list_parquet(dataset_dir / "vectors.parquet", vector_column=vector_column)
    labels = load_labels_parquet(dataset_dir / "labels.parquet", label_column=label_column)
    if len(vectors) != len(labels):
        raise ValueError(f"{dataset_dir}: vectors and labels row counts differ")
    return vectors, labels, manifest


def sample_indices(length: int, sample_rows: int) -> np.ndarray:
    sample_rows = min(int(sample_rows), int(length))
    if sample_rows <= 0:
        raise ValueError("sample_rows must be positive")
    return np.linspace(0, length - 1, num=sample_rows, dtype=np.int64)


def fit_train_matrix(vectors: np.ndarray, train_rows: int) -> np.ndarray:
    train_rows = min(int(train_rows), len(vectors))
    indices = np.linspace(0, len(vectors) - 1, num=train_rows, dtype=np.int64)
    return np.ascontiguousarray(vectors[indices], dtype=np.float32)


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


def faiss_module(threads: int):
    import faiss

    faiss.omp_set_num_threads(int(threads))
    return faiss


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
    sample_truth: np.ndarray,
    sample_labels: np.ndarray,
) -> dict[str, Any]:
    payload = {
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
    payload.update(clustering_quality(sample_truth, sample_labels))
    return payload


def log_event(**payload: Any) -> None:
    print(json.dumps(payload), flush=True)


def summarize_k_sweep_runs(raw_runs: list[dict[str, dict[str, Any]]]) -> dict[str, Any]:
    if not raw_runs:
        raise ValueError("raw_runs must not be empty")
    return {
        key: summarize_numeric_runs([run[key] for run in raw_runs])
        for key in raw_runs[0]
    }


def run_k_sweep_with_warmup(
    runner: Callable[[], dict[str, dict[str, Any]]],
    *,
    warmup_runs: int,
    timed_runs: int,
) -> dict[str, Any]:
    for _ in range(warmup_runs):
        runner()
    return summarize_k_sweep_runs([runner() for _ in range(timed_runs)])


def clostera_sweep_runner(
    *,
    method: str,
    vectors: np.ndarray,
    truth: np.ndarray,
    sample_rows: np.ndarray,
    train: np.ndarray,
    k_grid: list[int],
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

    def run() -> dict[str, dict[str, Any]]:
        encoder = clostera.PQEncoder(
            num_subquantizers=num_subquantizers,
            codebook_size=codebook_size,
            iterations=pq_iterations,
            seed=seed,
            opq_iterations=0 if fastest else opq_iterations,
        )
        _enc, pq_fit_seconds, fit_peak = timed_call(encoder.fit, train)

        codes_path = temp_codes_path(scratch_dir, f"{method}-")
        codes: np.ndarray | None = None
        try:
            codes, encode_seconds, encode_peak = timed_call(
                encoder.transform,
                vectors,
                batch_size=batch_rows,
                output_path=codes_path,
            )
            sample_vectors = np.ascontiguousarray(vectors[sample_rows], dtype=np.float32)
            sample_truth = np.asarray(truth[sample_rows], dtype=np.int64)
            sample_codes = encoder.transform(sample_vectors, batch_size=min(batch_rows, len(sample_vectors)))
            reconstructed = np.asarray(encoder.inverse_transform(sample_codes), dtype=np.float32)
            reconstruction_mse_sample = mean_squared_error(sample_vectors, reconstructed)
            results: dict[str, dict[str, Any]] = {}
            for current_k in k_grid:
                log_event(method=method, stage="start-k", k=int(current_k))
                clusterer = clostera.PQKMeans(
                    encoder=encoder,
                    k=current_k,
                    iterations=cluster_iterations,
                    seed=seed,
                )
                labels, cluster_seconds, cluster_peak = timed_call(clusterer.fit_predict, codes)
                sample_labels = np.asarray(labels[sample_rows], dtype=np.int64)
                decoded_centroids = np.asarray(
                    encoder.inverse_transform(np.asarray(clusterer.cluster_centers_, dtype=np.uint8)),
                    dtype=np.float32,
                )
                results[str(current_k)] = build_result(
                    method=method,
                    k=current_k,
                    final_cluster_count=int(np.unique(labels).size),
                    pq_fit_seconds=pq_fit_seconds,
                    encode_seconds=encode_seconds,
                    cluster_seconds=cluster_seconds,
                    peak_rss_bytes=max(fit_peak, encode_peak, cluster_peak),
                    reconstruction_mse_sample=reconstruction_mse_sample,
                    inertia_sample=inertia_from_assignments(sample_vectors, decoded_centroids, sample_labels),
                    sample_truth=sample_truth,
                    sample_labels=sample_labels,
                )
                log_event(method=method, stage="done-k", k=int(current_k))
            return results
        finally:
            cleanup_memmap_array(codes, codes_path)

    return run


def faiss_float_sweep_runner(
    *,
    vectors: np.ndarray,
    truth: np.ndarray,
    sample_rows: np.ndarray,
    k_grid: list[int],
    iterations: int,
    seed: int,
    threads: int,
) -> Callable[[], dict[str, dict[str, Any]]]:
    def run() -> dict[str, dict[str, Any]]:
        faiss = faiss_module(threads)
        sample_vectors = np.ascontiguousarray(vectors[sample_rows], dtype=np.float32)
        sample_truth = np.asarray(truth[sample_rows], dtype=np.int64)
        results: dict[str, dict[str, Any]] = {}
        for current_k in k_grid:
            log_event(method="faiss-kmeans", stage="start-k", k=int(current_k))
            def cluster_all() -> tuple[np.ndarray, np.ndarray]:
                kmeans = faiss.Kmeans(vectors.shape[1], current_k, niter=iterations, nredo=1, seed=seed, gpu=False, verbose=False)
                kmeans.cp.max_points_per_centroid = max(1, math.ceil(len(vectors) / current_k))
                kmeans.train(vectors)
                _distances, labels = kmeans.index.search(vectors, 1)
                return np.asarray(kmeans.centroids, dtype=np.float32), np.asarray(labels[:, 0], dtype=np.int64)

            (centroids, labels), cluster_seconds, peak_rss_bytes = timed_call(cluster_all)
            sample_labels = np.asarray(labels[sample_rows], dtype=np.int64)
            results[str(current_k)] = build_result(
                method="faiss-kmeans",
                k=current_k,
                final_cluster_count=int(np.unique(labels).size),
                pq_fit_seconds=0.0,
                encode_seconds=0.0,
                cluster_seconds=cluster_seconds,
                peak_rss_bytes=peak_rss_bytes,
                reconstruction_mse_sample=0.0,
                inertia_sample=inertia_from_assignments(sample_vectors, centroids, sample_labels),
                sample_truth=sample_truth,
                sample_labels=sample_labels,
            )
            log_event(method="faiss-kmeans", stage="done-k", k=int(current_k))
        return results

    return run


def faiss_pq_sweep_runner(
    *,
    method: str,
    vectors: np.ndarray,
    truth: np.ndarray,
    sample_rows: np.ndarray,
    train: np.ndarray,
    k_grid: list[int],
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

    def encode_chunks(codec: Any, faiss: Any, codes_path: Path) -> np.ndarray:
        code_size = int(codec.sa_code_size())
        codes = np.memmap(codes_path, mode="w+", dtype=np.uint8, shape=(len(vectors), code_size))
        for start in range(0, len(vectors), batch_rows):
            end = min(start + batch_rows, len(vectors))
            batch = np.ascontiguousarray(vectors[start:end], dtype=np.float32)
            codes[start:end] = codec.sa_encode(batch)
        codes.flush()
        return codes

    def cluster_codes(codec: Any, faiss: Any, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise RuntimeError("cluster_codes must be called with a concrete k")

    def cluster_codes_for_k(codec: Any, faiss: Any, codes: np.ndarray, current_k: int) -> tuple[np.ndarray, np.ndarray, int]:
        clustering = faiss.Clustering(vectors.shape[1], current_k)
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
        centroids = faiss.vector_to_array(clustering.centroids).reshape(current_k, vectors.shape[1])
        return np.ascontiguousarray(centroids, dtype=np.float32), labels, int(assign_index.ntotal)

    def run() -> dict[str, dict[str, Any]]:
        faiss, codec = build_codec()
        _codec, pq_fit_seconds, fit_peak = timed_call(codec.train, train)

        codes_path = temp_codes_path(scratch_dir, f"{method}-")
        codes: np.ndarray | None = None
        try:
            codes, encode_seconds, encode_peak = timed_call(encode_chunks, codec, faiss, codes_path)
            sample_vectors = np.ascontiguousarray(vectors[sample_rows], dtype=np.float32)
            sample_truth = np.asarray(truth[sample_rows], dtype=np.int64)
            sample_codes = codec.sa_encode(sample_vectors)
            reconstructed = np.asarray(codec.sa_decode(sample_codes), dtype=np.float32)
            reconstruction_mse_sample = mean_squared_error(sample_vectors, reconstructed)
            results: dict[str, dict[str, Any]] = {}
            for current_k in k_grid:
                log_event(method=method, stage="start-k", k=int(current_k))
                (centroids, labels, _produced), cluster_seconds, cluster_peak = timed_call(
                    cluster_codes_for_k, codec, faiss, codes, current_k
                )
                sample_labels = np.asarray(labels[sample_rows], dtype=np.int64)
                results[str(current_k)] = build_result(
                    method=method,
                    k=current_k,
                    final_cluster_count=int(np.unique(labels).size),
                    pq_fit_seconds=pq_fit_seconds,
                    encode_seconds=encode_seconds,
                    cluster_seconds=cluster_seconds,
                    peak_rss_bytes=max(fit_peak, encode_peak, cluster_peak),
                    reconstruction_mse_sample=reconstruction_mse_sample,
                    inertia_sample=inertia_from_assignments(sample_vectors, centroids, sample_labels),
                    sample_truth=sample_truth,
                    sample_labels=sample_labels,
                )
                log_event(method=method, stage="done-k", k=int(current_k))
            return results
        finally:
            cleanup_memmap_array(codes, codes_path)

    return run


def minibatch_sweep_runner(
    *,
    vectors: np.ndarray,
    truth: np.ndarray,
    sample_rows: np.ndarray,
    k_grid: list[int],
    iterations: int,
    seed: int,
) -> Callable[[], dict[str, dict[str, Any]]]:
    def run() -> dict[str, dict[str, Any]]:
        sample_vectors = np.ascontiguousarray(vectors[sample_rows], dtype=np.float32)
        sample_truth = np.asarray(truth[sample_rows], dtype=np.int64)
        results: dict[str, dict[str, Any]] = {}
        for current_k in k_grid:
            log_event(method="sklearn-minibatch-kmeans", stage="start-k", k=int(current_k))
            batch_size = min(len(vectors), max(16_384, current_k * 128))
            clusterer = MiniBatchKMeans(
                n_clusters=current_k,
                random_state=seed,
                n_init=1,
                batch_size=batch_size,
                max_iter=iterations,
                reassignment_ratio=0.0,
                compute_labels=True,
                init="k-means++",
            )
            with threadpool_limits(limits=1, user_api="blas"):
                labels, cluster_seconds, peak_rss_bytes = timed_call(clusterer.fit_predict, vectors)
            sample_labels = np.asarray(labels[sample_rows], dtype=np.int64)
            centroids = np.asarray(clusterer.cluster_centers_, dtype=np.float32)
            results[str(current_k)] = build_result(
                method="sklearn-minibatch-kmeans",
                k=current_k,
                final_cluster_count=int(np.unique(labels).size),
                pq_fit_seconds=0.0,
                encode_seconds=0.0,
                cluster_seconds=cluster_seconds,
                peak_rss_bytes=peak_rss_bytes,
                reconstruction_mse_sample=0.0,
                inertia_sample=inertia_from_assignments(sample_vectors, centroids, sample_labels),
                sample_truth=sample_truth,
                sample_labels=sample_labels,
            )
            log_event(method="sklearn-minibatch-kmeans", stage="done-k", k=int(current_k))
        return results

    return run


def original_sweep_runner(
    *,
    vectors: np.ndarray,
    truth: np.ndarray,
    sample_rows: np.ndarray,
    train: np.ndarray,
    k_grid: list[int],
    num_subquantizers: int,
    codebook_size: int,
    pq_iterations: int,
    cluster_iterations: int,
    seed: int,
) -> Callable[[], dict[str, dict[str, Any]]]:
    def run() -> dict[str, dict[str, Any]]:
        import pqkmeans

        encoder = pqkmeans.encoder.PQEncoder(
            iteration=pq_iterations,
            num_subdim=num_subquantizers,
            Ks=codebook_size,
        )
        _encoder, pq_fit_seconds, fit_peak = timed_call(encoder.fit, train)
        codes, encode_seconds, encode_peak = timed_call(encoder.transform, vectors)
        sample_vectors = np.ascontiguousarray(vectors[sample_rows], dtype=np.float32)
        sample_truth = np.asarray(truth[sample_rows], dtype=np.int64)
        sample_codes = np.asarray(codes[sample_rows], dtype=np.uint8)
        reconstructed = np.asarray(encoder.inverse_transform(sample_codes), dtype=np.float32)
        reconstruction_mse_sample = mean_squared_error(sample_vectors, reconstructed)
        results: dict[str, dict[str, Any]] = {}
        for current_k in k_grid:
            log_event(method="original-pqkmeans", stage="start-k", k=int(current_k))
            clusterer = pqkmeans.clustering.PQKMeans(
                encoder=encoder,
                k=current_k,
                iteration=cluster_iterations,
                verbose=False,
            )
            labels, cluster_seconds, cluster_peak = timed_call(clusterer.fit_predict, codes)
            labels_array = np.asarray(labels, dtype=np.int64)
            sample_labels = labels_array[sample_rows]
            decoded_centroids = np.asarray(
                encoder.inverse_transform(np.asarray(clusterer.cluster_centers_, dtype=np.uint8)),
                dtype=np.float32,
            )
            results[str(current_k)] = build_result(
                method="original-pqkmeans",
                k=current_k,
                final_cluster_count=int(np.unique(labels_array).size),
                pq_fit_seconds=pq_fit_seconds,
                encode_seconds=encode_seconds,
                cluster_seconds=cluster_seconds,
                peak_rss_bytes=max(fit_peak, encode_peak, cluster_peak),
                reconstruction_mse_sample=reconstruction_mse_sample,
                inertia_sample=inertia_from_assignments(sample_vectors, decoded_centroids, sample_labels),
                sample_truth=sample_truth,
                sample_labels=sample_labels,
            )
            log_event(method="original-pqkmeans", stage="done-k", k=int(current_k))
        return results

    return run


def auto_k_report(
    *,
    vectors: np.ndarray,
    truth: np.ndarray,
    train: np.ndarray,
    true_k: int,
    num_subquantizers: int,
    codebook_size: int,
    pq_iterations: int,
    opq_iterations: int,
    cluster_iterations: int,
    seed: int,
    sample_rows: int,
    candidates: list[int],
) -> dict[str, Any]:
    encoder = clostera.PQEncoder(
        num_subquantizers=num_subquantizers,
        codebook_size=codebook_size,
        iterations=pq_iterations,
        seed=seed,
        opq_iterations=opq_iterations,
    )
    encoder.fit(train)
    codes = encoder.transform(vectors)
    report = _RustPQKMeans.analyze_k_candidates(
        np.ascontiguousarray(encoder.codewords, dtype=np.float32),
        np.ascontiguousarray(codes, dtype=np.uint8),
        candidates,
        cluster_iterations,
        seed,
        False,
        1 << 30,
        min(sample_rows, len(vectors)),
        "centroid_silhouette",
    )
    selected = {str(key): int(value) for key, value in dict(report["selected_by_method"]).items()}
    abs_errors = {key: abs(value - true_k) for key, value in selected.items()}
    return {
        "true_k": int(true_k),
        "candidates": [int(value) for value in report["candidate_ks"]],
        "sample_size": int(report["sample_size"]),
        "selected_by_method": selected,
        "absolute_error": {key: int(value) for key, value in abs_errors.items()},
        "exact_match_by_method": {key: bool(value == true_k) for key, value in selected.items()},
    }


def benchmark_dataset(args: argparse.Namespace, dataset_dir: Path) -> dict[str, Any]:
    log_event(
        dataset_dir=str(dataset_dir),
        stage="start-dataset-load",
    )
    load_start = time.perf_counter()
    vectors, truth, manifest = dataset_payload(
        dataset_dir,
        vector_column=args.vector_column,
        label_column=args.label_column,
    )
    load_seconds = time.perf_counter() - load_start
    log_event(
        dataset=manifest["dataset"],
        stage="start-dataset",
        rows=int(manifest["rows"]),
        dim=int(manifest["dim"]),
        class_count=int(manifest["class_count"]),
        load_seconds=load_seconds,
    )
    dim = int(vectors.shape[1])
    true_k = int(manifest["class_count"])
    sample_rows = sample_indices(len(vectors), args.sample_rows)
    train = fit_train_matrix(vectors, args.train_rows)
    num_subquantizers = int(manifest.get("recommended_num_subquantizers") or infer_num_subquantizers(dim))
    k_grid = k_values(true_k, args.k_multipliers, len(vectors))
    scratch_dir = args.output_json.parent / "_scratch" / dataset_dir.name

    method_k_grids = {
        "faiss-kmeans": supplementary_k_grid("faiss-kmeans", true_k=true_k, full_grid=k_grid),
        "faiss-pq": supplementary_k_grid("faiss-pq", true_k=true_k, full_grid=k_grid),
        "faiss-opq-pq": supplementary_k_grid("faiss-opq-pq", true_k=true_k, full_grid=k_grid),
        "clostera-fastest": supplementary_k_grid("clostera-fastest", true_k=true_k, full_grid=k_grid),
        "clostera-quality": supplementary_k_grid("clostera-quality", true_k=true_k, full_grid=k_grid),
        "original-pqkmeans": supplementary_k_grid("original-pqkmeans", true_k=true_k, full_grid=k_grid),
    }

    methods: dict[str, Callable[[], dict[str, dict[str, Any]]]] = {
        "faiss-kmeans": faiss_float_sweep_runner(
            vectors=vectors,
            truth=truth,
            sample_rows=sample_rows,
            k_grid=method_k_grids["faiss-kmeans"],
            iterations=args.cluster_iterations,
            seed=args.seed,
            threads=args.threads,
        ),
        "faiss-pq": faiss_pq_sweep_runner(
            method="faiss-pq",
            vectors=vectors,
            truth=truth,
            sample_rows=sample_rows,
            train=train,
            k_grid=method_k_grids["faiss-pq"],
            num_subquantizers=num_subquantizers,
            codebook_size=args.codebook_size,
            pq_iterations=args.pq_iterations,
            cluster_iterations=args.cluster_iterations,
            opq_iterations=0,
            seed=args.seed,
            batch_rows=args.batch_rows,
            threads=args.threads,
            scratch_dir=scratch_dir,
        ),
        "faiss-opq-pq": faiss_pq_sweep_runner(
            method="faiss-opq-pq",
            vectors=vectors,
            truth=truth,
            sample_rows=sample_rows,
            train=train,
            k_grid=method_k_grids["faiss-opq-pq"],
            num_subquantizers=num_subquantizers,
            codebook_size=args.codebook_size,
            pq_iterations=args.pq_iterations,
            cluster_iterations=args.cluster_iterations,
            opq_iterations=args.opq_iterations,
            seed=args.seed,
            batch_rows=args.batch_rows,
            threads=args.threads,
            scratch_dir=scratch_dir,
        ),
        "clostera-fastest": clostera_sweep_runner(
            method="clostera-fastest",
            vectors=vectors,
            truth=truth,
            sample_rows=sample_rows,
            train=train,
            k_grid=method_k_grids["clostera-fastest"],
            num_subquantizers=num_subquantizers,
            codebook_size=args.codebook_size,
            pq_iterations=args.pq_iterations,
            cluster_iterations=args.cluster_iterations,
            opq_iterations=0,
            seed=args.seed,
            batch_rows=args.batch_rows,
            scratch_dir=scratch_dir,
        ),
        "clostera-quality": clostera_sweep_runner(
            method="clostera-quality",
            vectors=vectors,
            truth=truth,
            sample_rows=sample_rows,
            train=train,
            k_grid=method_k_grids["clostera-quality"],
            num_subquantizers=num_subquantizers,
            codebook_size=args.codebook_size,
            pq_iterations=args.pq_iterations,
            cluster_iterations=args.cluster_iterations,
            opq_iterations=args.opq_iterations,
            seed=args.seed,
            batch_rows=args.batch_rows,
            scratch_dir=scratch_dir,
        ),
        "original-pqkmeans": original_sweep_runner(
            vectors=vectors,
            truth=truth,
            sample_rows=sample_rows,
            train=train,
            k_grid=method_k_grids["original-pqkmeans"],
            num_subquantizers=num_subquantizers,
            codebook_size=args.codebook_size,
            pq_iterations=args.pq_iterations,
            cluster_iterations=args.cluster_iterations,
            seed=args.seed,
        ),
    }
    if len(vectors) <= 1_000_000:
        method_k_grids["sklearn-minibatch-kmeans"] = supplementary_k_grid(
            "sklearn-minibatch-kmeans",
            true_k=true_k,
            full_grid=k_grid,
        )
        methods["sklearn-minibatch-kmeans"] = minibatch_sweep_runner(
            vectors=vectors,
            truth=truth,
            sample_rows=sample_rows,
            k_grid=method_k_grids["sklearn-minibatch-kmeans"],
            iterations=args.cluster_iterations,
            seed=args.seed,
        )

    if args.methods:
        requested = {value.strip() for value in args.methods.split(",") if value.strip()}
        unknown = sorted(requested.difference(methods))
        if unknown:
            raise ValueError(f"unknown methods requested: {unknown}")
        methods = {name: methods[name] for name in methods if name in requested}
        method_k_grids = {name: method_k_grids[name] for name in method_k_grids if name in methods}

    benchmark_results: dict[str, dict[str, Any]] = {}

    def write_checkpoint() -> None:
        payload = {
            "hardware": args._hardware,
            "versions": args._versions,
            "thread_budget": int(args.threads),
            "seed": int(args.seed),
            "warmup_runs": int(args.warmup_runs),
            "timed_runs": int(args.timed_runs),
            "datasets": [
                {
                    "dataset": manifest["dataset"],
                    "dataset_dir": str(dataset_dir),
                    "manifest": manifest,
                    "num_subquantizers": num_subquantizers,
                    "codebook_size": int(args.codebook_size),
                    "pq_iterations": int(args.pq_iterations),
                    "cluster_iterations": int(args.cluster_iterations),
                    "opq_iterations": int(args.opq_iterations),
                    "k_grid": k_grid,
                    "benchmarks": benchmark_results,
                }
            ],
        }
        ensure_parent(args.output_json)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n")

    for method_name, runner in methods.items():
        log_event(
            dataset=manifest["dataset"],
            stage="start-method",
            method=method_name,
            k_grid=method_k_grids[method_name],
        )
        benchmark_results[method_name] = run_k_sweep_with_warmup(
            runner,
            warmup_runs=args.warmup_runs,
            timed_runs=args.timed_runs,
        )
        write_checkpoint()
        log_event(
            dataset=manifest["dataset"],
            stage="done-method",
            method=method_name,
        )

    result = {
        "dataset": manifest["dataset"],
        "dataset_dir": str(dataset_dir),
        "manifest": manifest,
        "num_subquantizers": num_subquantizers,
        "codebook_size": int(args.codebook_size),
        "pq_iterations": int(args.pq_iterations),
        "cluster_iterations": int(args.cluster_iterations),
        "opq_iterations": int(args.opq_iterations),
        "k_grid": k_grid,
        "benchmarks": benchmark_results,
        "auto_k": auto_k_report(
            vectors=vectors,
            truth=truth,
            train=train,
            true_k=true_k,
            num_subquantizers=num_subquantizers,
            codebook_size=args.codebook_size,
            pq_iterations=args.pq_iterations,
            opq_iterations=args.opq_iterations,
            cluster_iterations=args.cluster_iterations,
            seed=args.seed,
            sample_rows=args.auto_k_sample_rows,
            candidates=k_grid,
        ),
    }
    log_event(
        dataset=manifest["dataset"],
        stage="done-dataset",
    )
    return result


def main() -> None:
    args = parse_args()
    threads = set_thread_environment(args.threads)
    hardware = (
        load_json_or_yaml(args.hardware_profile)
        if args.hardware_profile is not None and args.hardware_profile.exists()
        else collect_hardware_profile(threads=threads, storage_path=args.output_json.parent)
    )
    args._hardware = hardware  # type: ignore[attr-defined]
    args._versions = library_versions()  # type: ignore[attr-defined]
    payload = {
        "hardware": hardware,
        "versions": args._versions,
        "thread_budget": int(args.threads),
        "seed": int(args.seed),
        "warmup_runs": int(args.warmup_runs),
        "timed_runs": int(args.timed_runs),
        "datasets": [benchmark_dataset(args, dataset_dir) for dataset_dir in args.dataset_dir],
    }
    ensure_parent(args.output_json)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"output_json": str(args.output_json), "datasets": len(payload["datasets"])}, indent=2))


if __name__ == "__main__":
    main()
