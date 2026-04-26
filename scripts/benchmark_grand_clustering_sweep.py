#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import site
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

for candidate in reversed(site.getsitepackages()):
    if candidate in sys.path:
        sys.path.remove(candidate)
    sys.path.insert(0, candidate)

import clostera
import numpy as np
from clostera._clostera import _RustPQKMeans

from benchmark_clostera_variants import (
    encoded_center_compressed_inertia,
    top_l_recall,
    variant_codec_settings,
    variant_config,
)
from external_bench_utils import load_ann_dataset
from hardening_utils import (
    clustering_quality,
    collect_hardware_profile,
    ensure_parent,
    library_versions,
    load_fixed_size_list_parquet,
    load_labels_parquet,
    set_thread_environment,
    summarize_numeric_runs,
    timed_call,
)


DEFAULT_CLOSTERA_VARIANTS = [
    "clostera-dense-exact",
    "clostera-dense-exact-random",
    "clostera-dense-exact-faisslike",
    "clostera-dense-exact-sharded",
    "clostera-dense-exact-row",
    "clostera-dense-exact-blas",
    "clostera-dense-exact-nredo",
    "clostera-dense-exact-bound",
    "clostera-fastest",
    "fastest+pq4-fastscan",
    "quality+adc",
    "quality+adc+nredo",
    "quality+adc+coreset",
    "quality+adc+pq4-fastscan",
    "quality+adc+pq4-fastscan-lut-cluster",
    "quality+hybrid-L4",
    "quality+hybrid-L8",
    "quality+hybrid-L16",
    "quality+hybrid-L4+pq4-fastscan",
    "quality+hybrid-L4+pq4-fastscan-lut-cluster",
    "quality+hybrid-exact",
    "quality+hybrid-exact+flash",
    "quality+hybrid-exact+pdx",
    "quality+hybrid-exact+pdx-prune",
]

DEFAULT_FAISS_METHODS = [
    "faiss-kmeans",
    "faiss-pq8",
    "faiss-opq-pq8",
    "faiss-pq4",
    "faiss-opq-pq4",
]

DEFAULT_AUTO_CODECS = [
    "clostera-auto-pq8",
    "clostera-auto-pq4-fastscan",
]

REQUIRED_K_GRID_VALUES = (32, 64)

ENV_KEYS = [
    "CLOSTERA_PQ4_FASTSCAN",
    "CLOSTERA_PQ4_LUT_CALIBRATION",
    "CLOSTERA_FLASH_EXACT",
    "CLOSTERA_PDX_EXACT",
    "CLOSTERA_PDX_PRUNE",
    "CLOSTERA_DENSE_EARLY_ABANDON",
    "CLOSTERA_DENSE_ASSIGN",
    "CLOSTERA_DENSE_UPDATE",
]


@dataclass(slots=True)
class LoadedDataset:
    name: str
    kind: str
    source: str
    vectors: np.ndarray
    labels: np.ndarray | None
    true_k: int | None
    manifest: dict[str, Any]
    native_metric: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the overnight Clostera/FAISS clustering Pareto sweep across labeled "
            "and unlabeled ANN datasets."
        )
    )
    parser.add_argument("--labeled-dataset-dir", type=Path, action="append", default=[])
    parser.add_argument("--ann-dataset-path", type=Path, action="append", default=[])
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--hardware-profile", type=Path)
    parser.add_argument("--scratch-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--warmup-runs", type=int, default=0)
    parser.add_argument("--timed-runs", type=int, default=1)
    parser.add_argument("--sample-rows", type=int, default=32_768)
    parser.add_argument("--train-rows", type=int, default=131_072)
    parser.add_argument("--batch-rows", type=int, default=262_144)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--pq-iterations", type=int, default=8)
    parser.add_argument("--cluster-iterations", type=int, default=20)
    parser.add_argument("--opq-iterations", type=int, default=3)
    parser.add_argument("--auto-k-sample-rows", type=int, default=32_768)
    parser.add_argument("--run-timeout-seconds", type=int, default=600)
    parser.add_argument("--metrics", type=str, default="sqeuclidean,cosine")
    parser.add_argument("--simd-mode", choices=["auto", "scalar", "avx2", "avx512", "neon"], default="auto")
    parser.add_argument("--vector-column", type=str, default="vector")
    parser.add_argument("--label-column", type=str, default="label")
    parser.add_argument("--k-multipliers", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0])
    parser.add_argument("--ann-k-grid", type=str, default="32,64,128,256,512")
    parser.add_argument("--max-ann-exact-k", type=int, default=128)
    parser.add_argument("--max-large-exact-k", type=int, default=64)
    parser.add_argument("--large-exact-row-threshold", type=int, default=500_000)
    parser.add_argument("--large-exact-dim-threshold", type=int, default=512)
    parser.add_argument("--variants", type=str, default=",".join(DEFAULT_CLOSTERA_VARIANTS))
    parser.add_argument("--faiss-methods", type=str, default=",".join(DEFAULT_FAISS_METHODS))
    parser.add_argument("--auto-codecs", type=str, default=",".join(DEFAULT_AUTO_CODECS))
    return parser.parse_args()


def split_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def log_event(**payload: Any) -> None:
    print(json.dumps(payload), flush=True)


def infer_num_subquantizers(dim: int) -> int:
    from clostera.api import _infer_num_subquantizers

    return int(_infer_num_subquantizers(dim))


def sample_indices(length: int, sample_rows: int) -> np.ndarray:
    rows = min(int(sample_rows), int(length))
    if rows <= 0:
        raise ValueError("sample_rows must be positive")
    return np.linspace(0, length - 1, num=rows, dtype=np.int64)


def train_matrix(vectors: np.ndarray, train_rows: int, *, seed: int = 0) -> np.ndarray:
    rows = min(int(train_rows), len(vectors))
    if rows == len(vectors):
        return np.ascontiguousarray(vectors, dtype=np.float32)
    rng = np.random.default_rng(int(seed))
    indices = np.sort(rng.choice(len(vectors), size=rows, replace=False))
    return np.ascontiguousarray(vectors[indices], dtype=np.float32)


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return np.ascontiguousarray(matrix / norms, dtype=np.float32)


def vectors_for_metric(vectors: np.ndarray, metric: str) -> np.ndarray:
    if metric == "cosine":
        return normalize_rows(vectors)
    return np.ascontiguousarray(vectors, dtype=np.float32)


def load_labeled_dataset(dataset_dir: Path, *, vector_column: str, label_column: str) -> LoadedDataset:
    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    vectors = load_fixed_size_list_parquet(dataset_dir / "vectors.parquet", vector_column=vector_column)
    labels = load_labels_parquet(dataset_dir / "labels.parquet", label_column=label_column)
    if len(vectors) != len(labels):
        raise ValueError(f"{dataset_dir}: vectors and labels row counts differ")
    true_k = int(
        manifest.get("class_count")
        or manifest.get("num_labels")
        or manifest.get("classes")
        or manifest.get("k")
    )
    return LoadedDataset(
        name=str(manifest.get("dataset") or manifest.get("name") or dataset_dir.name),
        kind="labeled",
        source=str(dataset_dir),
        vectors=vectors,
        labels=np.asarray(labels, dtype=np.int64),
        true_k=true_k,
        manifest=manifest,
    )


def load_ann_clustering_dataset(path: Path) -> LoadedDataset:
    dataset = load_ann_dataset(path)
    manifest = {
        "dataset": dataset.name,
        "path": str(path),
        "rows": int(dataset.train.shape[0]),
        "dim": int(dataset.train.shape[1]),
        "native_metric": dataset.metric,
        "has_ann_neighbors": True,
        "labels": None,
    }
    return LoadedDataset(
        name=dataset.name,
        kind="ann-unlabeled",
        source=str(path),
        vectors=np.ascontiguousarray(dataset.train, dtype=np.float32),
        labels=None,
        true_k=None,
        manifest=manifest,
        native_metric=dataset.metric,
    )


def labeled_k_grid(true_k: int, multipliers: list[float], rows: int) -> list[int]:
    values = {max(2, int(round(true_k * multiplier))) for multiplier in multipliers}
    values.add(int(true_k))
    values.update(REQUIRED_K_GRID_VALUES)
    return sorted(value for value in values if value <= rows)


def ann_k_grid(value: str, rows: int) -> list[int]:
    values = sorted({int(item) for item in split_csv(value)} | set(REQUIRED_K_GRID_VALUES))
    return [value for value in values if 1 < value <= rows]


def cluster_size_stats(labels: np.ndarray, k: int) -> dict[str, int]:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=int(k))
    nonzero = counts[counts > 0]
    return {
        "final_cluster_count": int(nonzero.size),
        "min_cluster_size": int(nonzero.min()) if nonzero.size else 0,
        "max_cluster_size": int(nonzero.max()) if nonzero.size else 0,
    }


def assignment_metrics(
    *,
    metric: str,
    vectors: np.ndarray,
    centers: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.int64)
    assigned = np.asarray(centers[labels], dtype=np.float32)
    if metric == "cosine":
        vectors_norm = normalize_rows(vectors)
        centers_norm = normalize_rows(assigned)
        row_cosines = np.sum(vectors_norm * centers_norm, axis=1)
        mean_cosine = float(np.mean(row_cosines))
        return {
            "assigned_center_cosine": mean_cosine,
            "cluster_cosine_loss": float(1.0 - mean_cosine),
        }

    diff = np.asarray(vectors, dtype=np.float32) - assigned
    sse = float(np.sum(diff * diff))
    return {
        "cluster_sse_sample": sse,
        "cluster_sse_per_row": float(sse / max(1, len(vectors))),
        "cluster_mse": float(np.mean(diff * diff)),
    }


def reconstruction_metrics(metric: str, sample_vectors: np.ndarray, reconstructed: np.ndarray) -> dict[str, float]:
    diff = np.asarray(sample_vectors, dtype=np.float32) - np.asarray(reconstructed, dtype=np.float32)
    payload = {
        "reconstruction_mse": float(np.mean(diff * diff)),
    }
    if metric == "cosine":
        left = normalize_rows(sample_vectors)
        right = normalize_rows(reconstructed)
        cosine = float(np.mean(np.sum(left * right, axis=1)))
        payload["reconstruction_cosine"] = cosine
        payload["reconstruction_cosine_loss"] = float(1.0 - cosine)
    return payload


def maybe_label_metrics(truth: np.ndarray | None, sample_rows: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    if truth is None:
        return {}
    return clustering_quality(np.asarray(truth[sample_rows], dtype=np.int64), np.asarray(labels[sample_rows], dtype=np.int64))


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


@contextmanager
def clostera_variant_environment(config: dict[str, Any]) -> Iterator[None]:
    previous = {key: os.environ.get(key) for key in ENV_KEYS}
    os.environ["CLOSTERA_PQ4_LUT_CALIBRATION"] = str(config.get("pq4_lut_calibration", "global"))
    if config.get("pq4_fastscan"):
        os.environ["CLOSTERA_PQ4_FASTSCAN"] = "1"
    else:
        os.environ.pop("CLOSTERA_PQ4_FASTSCAN", None)
    if config.get("flash_exact"):
        os.environ["CLOSTERA_FLASH_EXACT"] = "1"
    else:
        os.environ.pop("CLOSTERA_FLASH_EXACT", None)
    if config.get("pdx_exact"):
        os.environ["CLOSTERA_PDX_EXACT"] = "1"
    else:
        os.environ.pop("CLOSTERA_PDX_EXACT", None)
    if config.get("pdx_prune"):
        os.environ["CLOSTERA_PDX_PRUNE"] = "1"
    else:
        os.environ.pop("CLOSTERA_PDX_PRUNE", None)
    if config.get("dense_early_abandon"):
        os.environ["CLOSTERA_DENSE_EARLY_ABANDON"] = str(config["dense_early_abandon"])
    else:
        os.environ.pop("CLOSTERA_DENSE_EARLY_ABANDON", None)
    if config.get("dense_assign"):
        os.environ["CLOSTERA_DENSE_ASSIGN"] = str(config["dense_assign"])
    else:
        os.environ.pop("CLOSTERA_DENSE_ASSIGN", None)
    if config.get("dense_update"):
        os.environ["CLOSTERA_DENSE_UPDATE"] = str(config["dense_update"])
    else:
        os.environ.pop("CLOSTERA_DENSE_UPDATE", None)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def build_clostera_runner(
    *,
    variant: str,
    metric: str,
    vectors: np.ndarray,
    truth: np.ndarray | None,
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
    config = variant_config(variant)
    if config.get("dense_exact", False):
        def run_dense() -> dict[str, Any]:
            with clostera_variant_environment(config):
                clusterer = clostera.DenseKMeans(
                    k=int(k),
                    iterations=int(cluster_iterations),
                    seed=int(seed),
                    metric=metric,
                    nredo=int(config.get("nredo", 1)),
                    init=str(config.get("dense_init", "kmeans++")),
                )
                labels, cluster_seconds, cluster_peak = timed_call(clusterer.fit_predict, vectors)
            labels = np.asarray(labels, dtype=np.int64)
            sample_vectors = np.ascontiguousarray(vectors[sample_rows], dtype=np.float32)
            sample_labels = np.asarray(labels[sample_rows], dtype=np.int64)
            dense_centers = np.asarray(clusterer.dense_centers_, dtype=np.float32)
            payload: dict[str, Any] = {
                "method": "clostera",
                "variant": variant,
                "metric": metric,
                "quality_mode": "dense",
                "fitted_quality_mode": clusterer.fitted_quality_mode_,
                "refine_exact_top_l": 0,
                "nredo": int(config.get("nredo", 1)),
                "num_subquantizers": 0,
                "codebook_size": 0,
                "pq_bits": 0,
                "packed_pq4_assignment": False,
                "pq4_fastscan": False,
                "pq4_lut_calibration": "none",
                "flash_exact": False,
                "pdx_exact": False,
                "pdx_prune": False,
                "dense_early_abandon": str(config.get("dense_early_abandon", "off")),
                "dense_assign": str(config.get("dense_assign", "auto")),
                "dense_update": str(config.get("dense_update", "auto")),
                "dense_init": str(config.get("dense_init", "kmeans++")),
                "training_sample": "none",
                "k": int(k),
                "pq_fit_seconds": 0.0,
                "encode_seconds": 0.0,
                "cluster_seconds": float(cluster_seconds),
                "end_to_end_seconds": float(cluster_seconds),
                "peak_rss_bytes": int(cluster_peak),
                "simd_runtime": clostera.simd_runtime(),
            }
            payload.update(
                assignment_metrics(
                    metric=metric,
                    vectors=sample_vectors,
                    centers=dense_centers,
                    labels=sample_labels,
                )
            )
            payload.update(cluster_size_stats(labels, k))
            payload.update(maybe_label_metrics(truth, sample_rows, labels))
            return payload

        return run_dense

    variant_opq_iterations = opq_iterations if config["opq_iterations"] is None else int(config["opq_iterations"])
    quality_mode = str(config["quality_mode"])
    top_l = int(config["top_l"])
    nredo = int(config["nredo"])
    training_sample = str(config.get("training_sample", "random"))
    variant_num_subquantizers, variant_codebook_size = variant_codec_settings(
        config,
        dim=int(vectors.shape[1]),
        num_subquantizers=num_subquantizers,
        codebook_size=codebook_size,
    )

    def run() -> dict[str, Any]:
        with clostera_variant_environment(config):
            encoder = clostera.PQEncoder(
                num_subquantizers=variant_num_subquantizers,
                codebook_size=variant_codebook_size,
                iterations=pq_iterations,
                seed=seed,
                opq_iterations=variant_opq_iterations,
                metric=metric,
                training_sample=training_sample,
            )
            _encoder, pq_fit_seconds, fit_peak = timed_call(encoder.fit, train)

            codes_path = temp_codes_path(scratch_dir, f"{variant}-{metric}-")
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
                    quality_mode=quality_mode,
                    refine_exact_top_l=top_l,
                    nredo=nredo,
                    metric=metric,
                )
                raw_vectors = np.ascontiguousarray(vectors, dtype=np.float32) if quality_mode == "hybrid" else None
                clusterer._prepare_core_for_fit(codes)
                labels, cluster_seconds, cluster_peak = timed_call(clusterer._fit_predict_core, codes, raw_vectors)
                labels = np.asarray(labels, dtype=np.int64)

                sample_vectors = np.ascontiguousarray(vectors[sample_rows], dtype=np.float32)
                sample_codes = np.asarray(codes[sample_rows], dtype=np.uint8)
                sample_labels = np.asarray(labels[sample_rows], dtype=np.int64)
                dense_centers = np.asarray(clusterer.dense_centers_, dtype=np.float32)
                encoded_centers = np.asarray(clusterer.encoded_centers_, dtype=np.uint8)
                reconstructed = np.asarray(encoder.inverse_transform(sample_codes), dtype=np.float32)

                payload: dict[str, Any] = {
                    "method": "clostera",
                    "variant": variant,
                    "metric": metric,
                    "quality_mode": quality_mode,
                    "fitted_quality_mode": clusterer.fitted_quality_mode_,
                    "refine_exact_top_l": int(top_l),
                    "nredo": int(nredo),
                    "num_subquantizers": int(variant_num_subquantizers),
                    "codebook_size": int(variant_codebook_size),
                    "pq_bits": int(round(math.log2(variant_codebook_size))),
                    "packed_pq4_assignment": bool(variant_codebook_size == 16),
                    "pq4_fastscan": bool(config.get("pq4_fastscan", False)),
                    "pq4_lut_calibration": str(config.get("pq4_lut_calibration", "global")),
                    "flash_exact": bool(config.get("flash_exact", False)),
                    "pdx_exact": bool(config.get("pdx_exact", False)),
                    "pdx_prune": bool(config.get("pdx_prune", False)),
                    "dense_early_abandon": str(config.get("dense_early_abandon", "off")),
                    "training_sample": training_sample,
                    "k": int(k),
                    "pq_fit_seconds": float(pq_fit_seconds),
                    "encode_seconds": float(encode_seconds),
                    "cluster_seconds": float(cluster_seconds),
                    "end_to_end_seconds": float(pq_fit_seconds + encode_seconds + cluster_seconds),
                    "peak_rss_bytes": int(max(fit_peak, encode_peak, cluster_peak)),
                    "simd_runtime": clostera.simd_runtime(),
                }
                payload.update(reconstruction_metrics(metric, sample_vectors, reconstructed))
                payload.update(
                    assignment_metrics(
                        metric=metric,
                        vectors=sample_vectors,
                        centers=dense_centers,
                        labels=sample_labels,
                    )
                )
                if metric == "sqeuclidean":
                    payload["compressed_inertia"] = encoded_center_compressed_inertia(
                        encoder=encoder,
                        sample_codes=sample_codes,
                        encoded_centers=encoded_centers,
                        labels=sample_labels,
                    )
                payload["top_l_recall"] = top_l_recall(
                    encoder=encoder,
                    sample_vectors=sample_vectors,
                    sample_codes=sample_codes,
                    dense_centers=dense_centers,
                    top_l=top_l,
                )
                payload.update(cluster_size_stats(labels, k))
                payload.update(maybe_label_metrics(truth, sample_rows, labels))
                return payload
            finally:
                cleanup_memmap_array(codes, codes_path)

    return run


def faiss_module(threads: int):
    import faiss

    faiss.omp_set_num_threads(int(threads))
    return faiss


def faiss_flat_index(faiss: Any, dim: int, metric: str) -> Any:
    return faiss.IndexFlatIP(dim) if metric == "cosine" else faiss.IndexFlatL2(dim)


def assign_with_centroids(
    *,
    faiss: Any,
    vectors: np.ndarray,
    centroids: np.ndarray,
    metric: str,
    batch_rows: int,
) -> np.ndarray:
    centroids = np.ascontiguousarray(centroids, dtype=np.float32)
    if metric == "cosine":
        centroids = normalize_rows(centroids)
    index = faiss_flat_index(faiss, centroids.shape[1], metric)
    index.add(centroids)
    labels = np.empty(len(vectors), dtype=np.int64)
    for start in range(0, len(vectors), batch_rows):
        end = min(start + batch_rows, len(vectors))
        batch = np.ascontiguousarray(vectors[start:end], dtype=np.float32)
        _distances, indices = index.search(batch, 1)
        labels[start:end] = indices[:, 0]
    return labels


def faiss_clustering(faiss: Any, dim: int, k: int, *, metric: str, iterations: int, seed: int) -> Any:
    clustering = faiss.Clustering(dim, k)
    clustering.niter = int(iterations)
    clustering.nredo = 1
    clustering.seed = int(seed)
    clustering.verbose = False
    clustering.max_points_per_centroid = 1 << 30
    clustering.min_points_per_centroid = 1
    if metric == "cosine":
        clustering.spherical = True
    return clustering


def build_faiss_kmeans_runner(
    *,
    metric: str,
    vectors: np.ndarray,
    truth: np.ndarray | None,
    sample_rows: np.ndarray,
    k: int,
    cluster_iterations: int,
    seed: int,
    batch_rows: int,
    threads: int,
) -> Callable[[], dict[str, Any]]:
    def run() -> dict[str, Any]:
        faiss = faiss_module(threads)

        def cluster_all() -> tuple[np.ndarray, np.ndarray]:
            clustering = faiss_clustering(
                faiss,
                vectors.shape[1],
                k,
                metric=metric,
                iterations=cluster_iterations,
                seed=seed,
            )
            assign_index = faiss_flat_index(faiss, vectors.shape[1], metric)
            clustering.train(np.ascontiguousarray(vectors, dtype=np.float32), assign_index)
            centroids = faiss.vector_to_array(clustering.centroids).reshape(k, vectors.shape[1])
            labels = assign_with_centroids(
                faiss=faiss,
                vectors=vectors,
                centroids=centroids,
                metric=metric,
                batch_rows=batch_rows,
            )
            return np.ascontiguousarray(centroids, dtype=np.float32), labels

        (centroids, labels), cluster_seconds, peak_rss_bytes = timed_call(cluster_all)
        sample_vectors = np.ascontiguousarray(vectors[sample_rows], dtype=np.float32)
        sample_labels = np.asarray(labels[sample_rows], dtype=np.int64)
        payload: dict[str, Any] = {
            "method": "faiss-kmeans",
            "metric": metric,
            "k": int(k),
            "pq_fit_seconds": 0.0,
            "encode_seconds": 0.0,
            "cluster_seconds": float(cluster_seconds),
            "end_to_end_seconds": float(cluster_seconds),
            "peak_rss_bytes": int(peak_rss_bytes),
            "faiss_compile_options": faiss.get_compile_options(),
        }
        payload.update(assignment_metrics(metric=metric, vectors=sample_vectors, centers=centroids, labels=sample_labels))
        payload.update(cluster_size_stats(labels, k))
        payload.update(maybe_label_metrics(truth, sample_rows, labels))
        return payload

    return run


def build_faiss_pq_runner(
    *,
    method: str,
    metric: str,
    vectors: np.ndarray,
    truth: np.ndarray | None,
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
    if (1 << bits) != codebook_size:
        raise ValueError("codebook_size must be a power of two for FAISS")
    opq = method.startswith("faiss-opq")

    def build_codec(faiss: Any) -> Any:
        if opq:
            opq_matrix = faiss.OPQMatrix(vectors.shape[1], num_subquantizers)
            opq_matrix.niter = int(opq_iterations)
            opq_matrix.niter_pq = int(pq_iterations)
            codec = faiss.IndexPreTransform(
                opq_matrix,
                faiss.IndexPQ(vectors.shape[1], num_subquantizers, bits),
            )
            faiss.downcast_index(codec.index).pq.cp.niter = int(pq_iterations)
            return codec
        codec = faiss.IndexPQ(vectors.shape[1], num_subquantizers, bits)
        codec.pq.cp.niter = int(pq_iterations)
        return codec

    def encode_chunks(codec: Any, codes_path: Path) -> np.ndarray:
        code_size = int(codec.sa_code_size())
        codes = np.memmap(codes_path, mode="w+", dtype=np.uint8, shape=(len(vectors), code_size))
        for start in range(0, len(vectors), batch_rows):
            end = min(start + batch_rows, len(vectors))
            batch = np.ascontiguousarray(vectors[start:end], dtype=np.float32)
            codes[start:end] = codec.sa_encode(batch)
        codes.flush()
        return codes

    def cluster_codes_for_k(faiss: Any, codec: Any, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        clustering = faiss_clustering(
            faiss,
            vectors.shape[1],
            k,
            metric=metric,
            iterations=cluster_iterations,
            seed=seed,
        )
        assign_index = faiss_flat_index(faiss, vectors.shape[1], metric)
        clustering.train_encoded(codes, codec, assign_index)
        centroids = faiss.vector_to_array(clustering.centroids).reshape(k, vectors.shape[1])
        labels = assign_with_centroids(
            faiss=faiss,
            vectors=vectors,
            centroids=centroids,
            metric=metric,
            batch_rows=batch_rows,
        )
        return np.ascontiguousarray(centroids, dtype=np.float32), labels

    def run() -> dict[str, Any]:
        faiss = faiss_module(threads)
        codec = build_codec(faiss)
        _codec, pq_fit_seconds, fit_peak = timed_call(codec.train, train)
        codes_path = temp_codes_path(scratch_dir, f"{method}-{metric}-")
        codes: np.ndarray | None = None
        try:
            codes, encode_seconds, encode_peak = timed_call(encode_chunks, codec, codes_path)
            (centroids, labels), cluster_seconds, cluster_peak = timed_call(cluster_codes_for_k, faiss, codec, codes)
            sample_vectors = np.ascontiguousarray(vectors[sample_rows], dtype=np.float32)
            sample_labels = np.asarray(labels[sample_rows], dtype=np.int64)
            sample_codes = codec.sa_encode(sample_vectors)
            reconstructed = np.asarray(codec.sa_decode(sample_codes), dtype=np.float32)
            payload: dict[str, Any] = {
                "method": method,
                "metric": metric,
                "k": int(k),
                "num_subquantizers": int(num_subquantizers),
                "codebook_size": int(codebook_size),
                "pq_bits": int(bits),
                "opq": bool(opq),
                "pq_fit_seconds": float(pq_fit_seconds),
                "encode_seconds": float(encode_seconds),
                "cluster_seconds": float(cluster_seconds),
                "end_to_end_seconds": float(pq_fit_seconds + encode_seconds + cluster_seconds),
                "peak_rss_bytes": int(max(fit_peak, encode_peak, cluster_peak)),
                "faiss_compile_options": faiss.get_compile_options(),
            }
            payload.update(reconstruction_metrics(metric, sample_vectors, reconstructed))
            payload.update(assignment_metrics(metric=metric, vectors=sample_vectors, centers=centroids, labels=sample_labels))
            payload.update(cluster_size_stats(labels, k))
            payload.update(maybe_label_metrics(truth, sample_rows, labels))
            return payload
        finally:
            cleanup_memmap_array(codes, codes_path)

    return run


def summarize_runner(runner: Callable[[], dict[str, Any]], *, warmup_runs: int, timed_runs: int) -> dict[str, Any]:
    for _ in range(warmup_runs):
        runner()
    return summarize_numeric_runs([runner() for _ in range(timed_runs)])


def auto_codec_settings(
    name: str,
    *,
    dim: int,
    num_subquantizers: int,
    codebook_size: int,
) -> tuple[int, int, dict[str, Any]]:
    if name == "clostera-auto-pq8":
        return num_subquantizers, codebook_size, {}
    if name == "clostera-auto-pq4-fastscan":
        config = variant_config("fastest+pq4-fastscan")
        resolved_m, resolved_codebook = variant_codec_settings(
            config,
            dim=dim,
            num_subquantizers=num_subquantizers,
            codebook_size=codebook_size,
        )
        return resolved_m, resolved_codebook, config
    raise ValueError(f"unknown auto codec {name!r}")


def run_auto_k_report(
    *,
    name: str,
    metric: str,
    vectors: np.ndarray,
    truth_k: int | None,
    train: np.ndarray,
    candidates: list[int],
    num_subquantizers: int,
    codebook_size: int,
    pq_iterations: int,
    opq_iterations: int,
    cluster_iterations: int,
    seed: int,
    sample_rows: int,
    batch_rows: int,
    scratch_dir: Path,
) -> dict[str, Any]:
    resolved_m, resolved_codebook, config = auto_codec_settings(
        name,
        dim=int(vectors.shape[1]),
        num_subquantizers=num_subquantizers,
        codebook_size=codebook_size,
    )
    auto_opq_iterations = int(config.get("opq_iterations", 0) or 0)
    with clostera_variant_environment(config):
        encoder = clostera.PQEncoder(
            num_subquantizers=resolved_m,
            codebook_size=resolved_codebook,
            iterations=pq_iterations,
            seed=seed,
            opq_iterations=auto_opq_iterations,
            metric=metric,
        )
        _encoder, pq_fit_seconds, fit_peak = timed_call(encoder.fit, train)
        codes_path = temp_codes_path(scratch_dir, f"{name}-{metric}-autok-")
        codes: np.ndarray | None = None
        try:
            codes, encode_seconds, encode_peak = timed_call(
                encoder.transform,
                vectors,
                batch_size=batch_rows,
                output_path=codes_path,
            )
            report, analyze_seconds, analyze_peak = timed_call(
                _RustPQKMeans.analyze_k_candidates,
                np.ascontiguousarray(encoder.codewords, dtype=np.float32),
                np.ascontiguousarray(codes, dtype=np.uint8),
                [int(value) for value in candidates],
                int(cluster_iterations),
                int(seed),
                False,
                1 << 30,
                min(int(sample_rows), len(vectors)),
                "centroid_silhouette",
            )
        finally:
            cleanup_memmap_array(codes, codes_path)

    selected = {str(key): int(value) for key, value in dict(report["selected_by_method"]).items()}
    payload: dict[str, Any] = {
        "codec": name,
        "metric": metric,
        "num_subquantizers": int(resolved_m),
        "codebook_size": int(resolved_codebook),
        "pq_bits": int(round(math.log2(resolved_codebook))),
        "opq_iterations": int(auto_opq_iterations),
        "candidate_ks": [int(value) for value in report["candidate_ks"]],
        "sample_size": int(report["sample_size"]),
        "selected_method": str(report["selected_method"]),
        "selected_k": int(report["selected_k"]),
        "selected_by_method": selected,
        "inertia": [float(value) for value in report["inertia"]],
        "bic": [float(value) for value in report["bic"]],
        "davies_bouldin": [float(value) for value in report["davies_bouldin"]],
        "centroid_silhouette": [float(value) for value in report["centroid_silhouette"]],
        "elbow": [float(value) for value in report["elbow"]],
        "min_cluster_size": [int(value) for value in report["min_cluster_size"]],
        "max_cluster_size": [int(value) for value in report["max_cluster_size"]],
        "pq_fit_seconds": float(pq_fit_seconds),
        "encode_seconds": float(encode_seconds),
        "analyze_seconds": float(analyze_seconds),
        "end_to_end_seconds": float(pq_fit_seconds + encode_seconds + analyze_seconds),
        "peak_rss_bytes": int(max(fit_peak, encode_peak, analyze_peak)),
    }
    if truth_k is not None:
        payload["true_k"] = int(truth_k)
        payload["absolute_error"] = {key: int(abs(value - truth_k)) for key, value in selected.items()}
        payload["exact_match_by_method"] = {key: bool(value == truth_k) for key, value in selected.items()}
    return payload


def exact_dense_method(name: str) -> bool:
    return (
        name == "faiss-kmeans"
        or name.startswith("clostera-dense-exact")
        or name.startswith("dense-exact")
        or name.startswith("quality+hybrid-exact")
    )


def skip_reason_for_method(
    *,
    args: argparse.Namespace,
    dataset: LoadedDataset,
    name: str,
    k: int,
) -> str | None:
    if not exact_dense_method(name):
        return None
    rows = int(dataset.vectors.shape[0])
    dim = int(dataset.vectors.shape[1])
    if dataset.kind == "ann-unlabeled" and k > args.max_ann_exact_k:
        return f"exact dense ANN baseline capped at K<={args.max_ann_exact_k}"
    if (
        rows >= args.large_exact_row_threshold
        and dim >= args.large_exact_dim_threshold
        and k > args.max_large_exact_k
    ):
        return (
            "exact dense high-dimensional baseline capped at "
            f"K<={args.max_large_exact_k} for rows>={args.large_exact_row_threshold}, "
            f"dim>={args.large_exact_dim_threshold}"
        )
    return None


def skipped_payload(*, name: str, metric: str, k: int, reason: str) -> dict[str, Any]:
    return {
        "method": name,
        "metric": metric,
        "k": int(k),
        "skipped": True,
        "skip_reason": reason,
    }


def write_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    ensure_parent(path)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def run_metric_sweep(
    *,
    args: argparse.Namespace,
    results: dict[str, Any],
    dataset: LoadedDataset,
    metric: str,
    k_grid: list[int],
    variants: list[str],
    faiss_methods: list[str],
    auto_codecs: list[str],
) -> None:
    log_event(dataset=dataset.name, metric=metric, stage="prepare-metric")
    vectors = vectors_for_metric(dataset.vectors, metric)
    train = train_matrix(vectors, args.train_rows, seed=args.seed)
    sample_rows = sample_indices(len(vectors), args.sample_rows)
    num_subquantizers = int(dataset.manifest.get("recommended_num_subquantizers") or infer_num_subquantizers(vectors.shape[1]))
    scratch_dir = args.scratch_dir / dataset.name / metric
    metric_results: dict[str, Any] = {
        "metric": metric,
        "native_metric": dataset.native_metric,
        "rows": int(len(vectors)),
        "dim": int(vectors.shape[1]),
        "sample_rows": int(len(sample_rows)),
        "train_rows": int(len(train)),
        "num_subquantizers": int(num_subquantizers),
        "k_grid": [int(value) for value in k_grid],
        "clostera": {},
        "faiss": {},
        "auto_k": {},
    }
    results["datasets"][dataset.name]["metrics"][metric] = metric_results
    write_checkpoint(args.output_json, results)

    try:
        for auto_codec in auto_codecs:
            log_event(dataset=dataset.name, metric=metric, auto_codec=auto_codec, stage="start-auto-k")
            metric_results["auto_k"][auto_codec] = run_auto_k_report(
                name=auto_codec,
                metric=metric,
                vectors=vectors,
                truth_k=dataset.true_k,
                train=train,
                candidates=k_grid,
                num_subquantizers=num_subquantizers,
                codebook_size=args.codebook_size,
                pq_iterations=args.pq_iterations,
                opq_iterations=args.opq_iterations,
                cluster_iterations=args.cluster_iterations,
                seed=args.seed,
                sample_rows=args.auto_k_sample_rows,
                batch_rows=args.batch_rows,
                scratch_dir=scratch_dir,
            )
            log_event(dataset=dataset.name, metric=metric, auto_codec=auto_codec, stage="done-auto-k")
            write_checkpoint(args.output_json, results)

        for current_k in k_grid:
            for variant in variants:
                key = f"{variant}:k={current_k}"
                reason = skip_reason_for_method(args=args, dataset=dataset, name=variant, k=int(current_k))
                if reason is not None:
                    log_event(dataset=dataset.name, metric=metric, variant=variant, k=int(current_k), stage="skip", reason=reason)
                    metric_results["clostera"][key] = skipped_payload(
                        name=variant,
                        metric=metric,
                        k=int(current_k),
                        reason=reason,
                    )
                    write_checkpoint(args.output_json, results)
                    continue
                log_event(dataset=dataset.name, metric=metric, variant=variant, k=int(current_k), stage="start")
                runner = build_clostera_runner(
                    variant=variant,
                    metric=metric,
                    vectors=vectors,
                    truth=dataset.labels,
                    sample_rows=sample_rows,
                    train=train,
                    k=int(current_k),
                    num_subquantizers=num_subquantizers,
                    codebook_size=args.codebook_size,
                    pq_iterations=args.pq_iterations,
                    cluster_iterations=args.cluster_iterations,
                    opq_iterations=args.opq_iterations,
                    seed=args.seed,
                    batch_rows=args.batch_rows,
                    scratch_dir=scratch_dir,
                )
                metric_results["clostera"][key] = summarize_runner(
                    runner,
                    warmup_runs=args.warmup_runs,
                    timed_runs=args.timed_runs,
                )
                log_event(dataset=dataset.name, metric=metric, variant=variant, k=int(current_k), stage="done")
                write_checkpoint(args.output_json, results)

            for method in faiss_methods:
                key = f"{method}:k={current_k}"
                reason = skip_reason_for_method(args=args, dataset=dataset, name=method, k=int(current_k))
                if reason is not None:
                    log_event(dataset=dataset.name, metric=metric, method=method, k=int(current_k), stage="skip", reason=reason)
                    metric_results["faiss"][key] = skipped_payload(
                        name=method,
                        metric=metric,
                        k=int(current_k),
                        reason=reason,
                    )
                    write_checkpoint(args.output_json, results)
                    continue
                log_event(dataset=dataset.name, metric=metric, method=method, k=int(current_k), stage="start")
                if method == "faiss-kmeans":
                    runner = build_faiss_kmeans_runner(
                        metric=metric,
                        vectors=vectors,
                        truth=dataset.labels,
                        sample_rows=sample_rows,
                        k=int(current_k),
                        cluster_iterations=args.cluster_iterations,
                        seed=args.seed,
                        batch_rows=args.batch_rows,
                        threads=args.threads,
                    )
                elif method in {"faiss-pq8", "faiss-opq-pq8", "faiss-pq4", "faiss-opq-pq4"}:
                    pq_bits = 4 if method.endswith("pq4") else 8
                    pq_codebook_size = 1 << pq_bits
                    pq_m = num_subquantizers * (2 if pq_bits == 4 and vectors.shape[1] % (num_subquantizers * 2) == 0 else 1)
                    runner = build_faiss_pq_runner(
                        method=method,
                        metric=metric,
                        vectors=vectors,
                        truth=dataset.labels,
                        sample_rows=sample_rows,
                        train=train,
                        k=int(current_k),
                        num_subquantizers=int(pq_m),
                        codebook_size=int(pq_codebook_size),
                        pq_iterations=args.pq_iterations,
                        cluster_iterations=args.cluster_iterations,
                        opq_iterations=args.opq_iterations if method.startswith("faiss-opq") else 0,
                        seed=args.seed,
                        batch_rows=args.batch_rows,
                        threads=args.threads,
                        scratch_dir=scratch_dir,
                    )
                else:
                    raise ValueError(f"unknown FAISS method {method!r}")
                metric_results["faiss"][key] = summarize_runner(
                    runner,
                    warmup_runs=args.warmup_runs,
                    timed_runs=args.timed_runs,
                )
                log_event(dataset=dataset.name, metric=metric, method=method, k=int(current_k), stage="done")
                write_checkpoint(args.output_json, results)
    finally:
        del vectors
        del train
        gc.collect()


def main() -> None:
    args = parse_args()
    os.environ["CLOSTERA_SIMD"] = args.simd_mode
    threads = set_thread_environment(args.threads)
    metrics = split_csv(args.metrics)
    variants = split_csv(args.variants)
    faiss_methods = split_csv(args.faiss_methods)
    auto_codecs = split_csv(args.auto_codecs)
    if not args.labeled_dataset_dir and not args.ann_dataset_path:
        raise ValueError("pass at least one labeled dataset dir or ANN dataset path")

    hardware = collect_hardware_profile(threads=threads, storage_path=args.output_json.parent)
    if args.hardware_profile is not None:
        write_checkpoint(args.hardware_profile, hardware)

    results: dict[str, Any] = {
        "benchmark": "grand-clustering-pareto-sweep",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "threads": threads,
        "thread_budget": int(args.threads),
        "simd_mode": args.simd_mode,
        "simd_runtime": clostera.simd_runtime(),
        "seed": int(args.seed),
        "warmup_runs": int(args.warmup_runs),
        "timed_runs": int(args.timed_runs),
        "versions": library_versions(),
        "hardware": hardware,
        "clostera_variants": variants,
        "faiss_methods": faiss_methods,
        "auto_codecs": auto_codecs,
        "datasets": {},
    }
    write_checkpoint(args.output_json, results)

    dataset_paths: list[tuple[str, Path]] = [("labeled", path) for path in args.labeled_dataset_dir]
    dataset_paths.extend(("ann", path) for path in args.ann_dataset_path)
    for kind, path in dataset_paths:
        log_event(source=str(path), kind=kind, stage="start-dataset-load")
        dataset = (
            load_labeled_dataset(path, vector_column=args.vector_column, label_column=args.label_column)
            if kind == "labeled"
            else load_ann_clustering_dataset(path)
        )
        log_event(
            dataset=dataset.name,
            kind=dataset.kind,
            rows=int(dataset.vectors.shape[0]),
            dim=int(dataset.vectors.shape[1]),
            stage="done-dataset-load",
        )
        k_grid = (
            labeled_k_grid(int(dataset.true_k), args.k_multipliers, len(dataset.vectors))
            if dataset.true_k is not None
            else ann_k_grid(args.ann_k_grid, len(dataset.vectors))
        )
        if not k_grid:
            raise ValueError(f"{dataset.name}: empty K grid")
        results["datasets"][dataset.name] = {
            "dataset": dataset.name,
            "kind": dataset.kind,
            "source": dataset.source,
            "manifest": dataset.manifest,
            "true_k": dataset.true_k,
            "rows": int(dataset.vectors.shape[0]),
            "dim": int(dataset.vectors.shape[1]),
            "k_grid": [int(value) for value in k_grid],
            "metrics": {},
        }
        write_checkpoint(args.output_json, results)
        for metric in metrics:
            if metric not in {"sqeuclidean", "cosine"}:
                raise ValueError("metrics must contain only sqeuclidean and/or cosine")
            run_metric_sweep(
                args=args,
                results=results,
                dataset=dataset,
                metric=metric,
                k_grid=k_grid,
                variants=variants,
                faiss_methods=faiss_methods,
                auto_codecs=auto_codecs,
            )
        del dataset
        gc.collect()

    results["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_checkpoint(args.output_json, results)
    print(json.dumps({"output_json": str(args.output_json), "datasets": len(results["datasets"])}, indent=2))


if __name__ == "__main__":
    main()
