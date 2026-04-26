#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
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

from hardening_utils import (
    clustering_quality,
    collect_hardware_profile,
    ensure_parent,
    inertia_from_assignments,
    library_versions,
    load_fixed_size_list_parquet,
    load_labels_parquet,
    mean_squared_error,
    set_thread_environment,
    summarize_numeric_runs,
    timed_call,
)

REQUIRED_K_GRID_VALUES = (32, 64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Clostera-only quality/speed variant sweeps.")
    parser.add_argument("--dataset-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--hardware-profile", type=Path)
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--warmup-runs", type=int, default=0)
    parser.add_argument("--timed-runs", type=int, default=1)
    parser.add_argument("--sample-rows", type=int, default=32_768)
    parser.add_argument("--train-rows", type=int, default=65_536)
    parser.add_argument("--batch-rows", type=int, default=262_144)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--pq-iterations", type=int, default=8)
    parser.add_argument("--cluster-iterations", type=int, default=20)
    parser.add_argument("--opq-iterations", type=int, default=3)
    parser.add_argument("--simd-mode", choices=["auto", "scalar", "avx2", "avx512", "neon"], default="auto")
    parser.add_argument("--vector-column", type=str, default="vector")
    parser.add_argument("--label-column", type=str, default="label")
    parser.add_argument("--k", type=int)
    parser.add_argument("--k-multipliers", type=float, nargs="+", default=[1.0])
    parser.add_argument(
        "--variants",
        type=str,
        default="clostera-dense-exact,clostera-dense-exact-random,clostera-dense-exact-faisslike,clostera-dense-exact-sharded,clostera-dense-exact-row,clostera-dense-exact-blas,clostera-dense-exact-nredo,clostera-dense-exact-bound,clostera-fastest,clostera-quality,quality-adc,quality-hybrid-L2,quality-hybrid-L4,quality-hybrid-L8,quality-hybrid-L16",
    )
    return parser.parse_args()


def log_event(**payload: Any) -> None:
    print(json.dumps(payload), flush=True)


def infer_num_subquantizers(dim: int) -> int:
    from clostera.api import _infer_num_subquantizers

    return int(_infer_num_subquantizers(dim))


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


def train_matrix(vectors: np.ndarray, train_rows: int, *, seed: int = 0) -> np.ndarray:
    rows = min(int(train_rows), len(vectors))
    if rows == len(vectors):
        return np.ascontiguousarray(vectors, dtype=np.float32)
    rng = np.random.default_rng(int(seed))
    indices = np.sort(rng.choice(len(vectors), size=rows, replace=False))
    return np.ascontiguousarray(vectors[indices], dtype=np.float32)


def k_values(manifest: dict[str, Any], explicit_k: int | None, multipliers: list[float], rows: int) -> list[int]:
    if explicit_k is not None:
        return [int(explicit_k)]
    true_k = int(
        manifest.get("class_count")
        or manifest.get("num_labels")
        or manifest.get("classes")
        or manifest.get("k")
        or 0
    )
    if true_k <= 0:
        raise ValueError("pass --k when the dataset manifest does not expose a label count")
    values = {max(2, int(round(true_k * multiplier))) for multiplier in multipliers}
    values.add(true_k)
    values.update(REQUIRED_K_GRID_VALUES)
    return sorted(value for value in values if value <= rows)


def temp_codes_path(prefix: str) -> Path:
    handle = tempfile.NamedTemporaryFile(prefix=prefix, suffix=".uint8", delete=False)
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


def variant_config(variant: str) -> dict[str, Any]:
    if variant in {"clostera-dense-exact", "dense-exact"}:
        return {
            "dense_exact": True,
            "opq_iterations": 0,
            "quality_mode": "dense",
            "top_l": 0,
            "nredo": 1,
        }
    if variant in {"clostera-dense-exact-row", "dense-exact-row"}:
        return {
            "dense_exact": True,
            "opq_iterations": 0,
            "quality_mode": "dense",
            "top_l": 0,
            "nredo": 1,
            "dense_assign": "row",
        }
    if variant in {"clostera-dense-exact-random", "dense-exact-random"}:
        return {
            "dense_exact": True,
            "opq_iterations": 0,
            "quality_mode": "dense",
            "top_l": 0,
            "nredo": 1,
            "dense_init": "random",
        }
    if variant in {"clostera-dense-exact-faisslike", "dense-exact-faisslike"}:
        return {
            "dense_exact": True,
            "opq_iterations": 0,
            "quality_mode": "dense",
            "top_l": 0,
            "nredo": 1,
            "dense_init": "random",
            "dense_assign": "blas",
            "dense_update": "sharded",
        }
    if variant in {"clostera-dense-exact-sharded", "dense-exact-sharded"}:
        return {
            "dense_exact": True,
            "opq_iterations": 0,
            "quality_mode": "dense",
            "top_l": 0,
            "nredo": 1,
            "dense_update": "sharded",
        }
    if variant in {"clostera-dense-exact-blas", "dense-exact-blas"}:
        return {
            "dense_exact": True,
            "opq_iterations": 0,
            "quality_mode": "dense",
            "top_l": 0,
            "nredo": 1,
            "dense_assign": "blas",
        }
    if variant in {"clostera-dense-exact-nredo", "dense-exact-nredo"}:
        return {
            "dense_exact": True,
            "opq_iterations": 0,
            "quality_mode": "dense",
            "top_l": 0,
            "nredo": 3,
        }
    if variant in {"clostera-dense-exact-bound", "dense-exact-bound"}:
        return {
            "dense_exact": True,
            "opq_iterations": 0,
            "quality_mode": "dense",
            "top_l": 0,
            "nredo": 1,
            "dense_early_abandon": "auto",
        }
    if variant in {"clostera-fastest", "fastest+speed-wins"}:
        return {"opq_iterations": 0, "quality_mode": "compressed", "top_l": 1, "nredo": 1}
    if variant == "fastest+pq4":
        return {
            "opq_iterations": 0,
            "quality_mode": "compressed",
            "top_l": 1,
            "nredo": 1,
            "codebook_size": 16,
            "num_subquantizers_factor": 2,
        }
    if variant == "fastest+pq4-fastscan":
        return {
            "opq_iterations": 0,
            "quality_mode": "compressed",
            "top_l": 1,
            "nredo": 1,
            "codebook_size": 16,
            "num_subquantizers_factor": 2,
            "pq4_fastscan": True,
        }
    if variant == "clostera-quality":
        return {"opq_iterations": None, "quality_mode": "compressed", "top_l": 1, "nredo": 1}
    if variant in {"quality-adc", "quality+adc"}:
        return {"opq_iterations": None, "quality_mode": "adc", "top_l": 1, "nredo": 1}
    if variant == "quality+adc+nredo":
        return {"opq_iterations": None, "quality_mode": "adc", "top_l": 1, "nredo": 4}
    if variant == "quality+adc+coreset":
        return {
            "opq_iterations": None,
            "quality_mode": "adc",
            "top_l": 1,
            "nredo": 1,
            "training_sample": "lightweight_coreset",
        }
    if variant == "quality+adc+pq4":
        return {
            "opq_iterations": None,
            "quality_mode": "adc",
            "top_l": 1,
            "nredo": 1,
            "codebook_size": 16,
            "num_subquantizers_factor": 2,
        }
    if variant == "quality+adc+pq4-fastscan":
        return {
            "opq_iterations": None,
            "quality_mode": "adc",
            "top_l": 1,
            "nredo": 1,
            "codebook_size": 16,
            "num_subquantizers_factor": 2,
            "pq4_fastscan": True,
        }
    if variant == "quality+adc+pq4-fastscan-lut-cluster":
        return {
            "opq_iterations": None,
            "quality_mode": "adc",
            "top_l": 1,
            "nredo": 1,
            "codebook_size": 16,
            "num_subquantizers_factor": 2,
            "pq4_fastscan": True,
            "pq4_lut_calibration": "cluster",
        }
    if variant == "quality+hybrid-exact":
        return {"opq_iterations": None, "quality_mode": "hybrid", "top_l": 1_000_000_000, "nredo": 1}
    if variant == "quality+hybrid-exact+flash":
        return {
            "opq_iterations": None,
            "quality_mode": "hybrid",
            "top_l": 1_000_000_000,
            "nredo": 1,
            "flash_exact": True,
        }
    if variant == "quality+hybrid-exact+pdx":
        return {
            "opq_iterations": None,
            "quality_mode": "hybrid",
            "top_l": 1_000_000_000,
            "nredo": 1,
            "pdx_exact": True,
        }
    if variant == "quality+hybrid-exact+pdx-prune":
        return {
            "opq_iterations": None,
            "quality_mode": "hybrid",
            "top_l": 1_000_000_000,
            "nredo": 1,
            "pdx_exact": True,
            "pdx_prune": True,
        }
    if variant.startswith("quality+hybrid-L") and variant.endswith("+pq4"):
        top_l = int(variant.removeprefix("quality+hybrid-L").removesuffix("+pq4"))
        return {
            "opq_iterations": None,
            "quality_mode": "hybrid",
            "top_l": top_l,
            "nredo": 1,
            "codebook_size": 16,
            "num_subquantizers_factor": 2,
        }
    if variant.startswith("quality+hybrid-L") and variant.endswith("+pq4-fastscan"):
        top_l = int(variant.removeprefix("quality+hybrid-L").removesuffix("+pq4-fastscan"))
        return {
            "opq_iterations": None,
            "quality_mode": "hybrid",
            "top_l": top_l,
            "nredo": 1,
            "codebook_size": 16,
            "num_subquantizers_factor": 2,
            "pq4_fastscan": True,
        }
    if variant.startswith("quality+hybrid-L") and variant.endswith("+pq4-fastscan-lut-cluster"):
        top_l = int(variant.removeprefix("quality+hybrid-L").removesuffix("+pq4-fastscan-lut-cluster"))
        return {
            "opq_iterations": None,
            "quality_mode": "hybrid",
            "top_l": top_l,
            "nredo": 1,
            "codebook_size": 16,
            "num_subquantizers_factor": 2,
            "pq4_fastscan": True,
            "pq4_lut_calibration": "cluster",
        }
    for prefix in ("quality-hybrid-L", "quality+hybrid-L"):
        if variant.startswith(prefix):
            return {"opq_iterations": None, "quality_mode": "hybrid", "top_l": int(variant.removeprefix(prefix)), "nredo": 1}
    raise ValueError(f"unknown variant {variant!r}")


def variant_codec_settings(config: dict[str, Any], *, dim: int, num_subquantizers: int, codebook_size: int) -> tuple[int, int]:
    resolved_codebook_size = int(config.get("codebook_size", codebook_size))
    factor = int(config.get("num_subquantizers_factor", 1))
    requested_m = int(num_subquantizers) * max(1, factor)
    if dim % requested_m == 0:
        return requested_m, resolved_codebook_size
    return int(num_subquantizers), resolved_codebook_size


def reconstruction_mse(encoder: clostera.PQEncoder, sample_vectors: np.ndarray, batch_rows: int) -> float:
    sample_codes = encoder.transform(sample_vectors, batch_size=min(batch_rows, len(sample_vectors)))
    reconstructed = np.asarray(encoder.inverse_transform(sample_codes), dtype=np.float32)
    return mean_squared_error(sample_vectors, reconstructed)


def encoded_center_compressed_inertia(
    *,
    encoder: clostera.PQEncoder,
    sample_codes: np.ndarray,
    encoded_centers: np.ndarray,
    labels: np.ndarray,
) -> float:
    codewords = np.asarray(encoder.codewords, dtype=np.float32)
    total = 0.0
    for code_row, label in zip(sample_codes, labels):
        center = encoded_centers[int(label)]
        for subspace, code in enumerate(code_row):
            diff = codewords[subspace, int(code)] - codewords[subspace, int(center[subspace])]
            total += float(np.dot(diff, diff))
    return total


def top_l_recall(
    *,
    encoder: clostera.PQEncoder,
    sample_vectors: np.ndarray,
    sample_codes: np.ndarray,
    dense_centers: np.ndarray,
    top_l: int,
) -> float:
    top_l = max(1, min(int(top_l), len(dense_centers)))
    codewords = np.asarray(encoder.codewords, dtype=np.float32)
    centers = np.asarray(dense_centers, dtype=np.float32)
    centers_pq = centers if encoder.rotation is None else np.asarray(centers @ encoder.rotation, dtype=np.float32)
    subdim = codewords.shape[2]
    hits = 0
    for vector, code_row in zip(sample_vectors, sample_codes):
        exact = np.sum((centers - vector) ** 2, axis=1)
        adc = np.zeros(len(centers), dtype=np.float32)
        for subspace, code in enumerate(code_row):
            start = subspace * subdim
            stop = start + subdim
            diff = centers_pq[:, start:stop] - codewords[subspace, int(code)]
            adc += np.sum(diff * diff, axis=1)
        exact_best = int(np.argmin(exact))
        if exact_best in np.argpartition(adc, top_l - 1)[:top_l]:
            hits += 1
    return float(hits / len(sample_vectors))


def cluster_size_stats(labels: np.ndarray, k: int) -> dict[str, int]:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=int(k))
    nonzero = counts[counts > 0]
    return {
        "final_cluster_count": int(nonzero.size),
        "min_cluster_size": int(nonzero.min()) if nonzero.size else 0,
        "max_cluster_size": int(nonzero.max()) if nonzero.size else 0,
    }


def build_runner(
    *,
    variant: str,
    vectors: np.ndarray,
    truth: np.ndarray,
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
) -> Callable[[], dict[str, Any]]:
    config = variant_config(variant)
    if config.get("dense_exact", False):
        def run_dense() -> dict[str, Any]:
            previous_bound = os.environ.get("CLOSTERA_DENSE_EARLY_ABANDON")
            previous_assign = os.environ.get("CLOSTERA_DENSE_ASSIGN")
            previous_update = os.environ.get("CLOSTERA_DENSE_UPDATE")
            dense_early_abandon = config.get("dense_early_abandon")
            dense_assign = config.get("dense_assign")
            dense_update = config.get("dense_update")
            dense_init = str(config.get("dense_init", "kmeans++"))
            if dense_early_abandon:
                os.environ["CLOSTERA_DENSE_EARLY_ABANDON"] = str(dense_early_abandon)
            else:
                os.environ.pop("CLOSTERA_DENSE_EARLY_ABANDON", None)
            if dense_assign:
                os.environ["CLOSTERA_DENSE_ASSIGN"] = str(dense_assign)
            else:
                os.environ.pop("CLOSTERA_DENSE_ASSIGN", None)
            if dense_update:
                os.environ["CLOSTERA_DENSE_UPDATE"] = str(dense_update)
            else:
                os.environ.pop("CLOSTERA_DENSE_UPDATE", None)
            clusterer = clostera.DenseKMeans(
                k=int(k),
                iterations=int(cluster_iterations),
                seed=int(seed),
                metric="sqeuclidean",
                nredo=int(config.get("nredo", 1)),
                init=dense_init,
            )
            try:
                labels, cluster_seconds, cluster_peak = timed_call(clusterer.fit_predict, vectors)
            finally:
                if previous_bound is None:
                    os.environ.pop("CLOSTERA_DENSE_EARLY_ABANDON", None)
                else:
                    os.environ["CLOSTERA_DENSE_EARLY_ABANDON"] = previous_bound
                if previous_assign is None:
                    os.environ.pop("CLOSTERA_DENSE_ASSIGN", None)
                else:
                    os.environ["CLOSTERA_DENSE_ASSIGN"] = previous_assign
                if previous_update is None:
                    os.environ.pop("CLOSTERA_DENSE_UPDATE", None)
                else:
                    os.environ["CLOSTERA_DENSE_UPDATE"] = previous_update
            labels = np.asarray(labels, dtype=np.int64)
            sample_vectors = np.ascontiguousarray(vectors[sample_rows], dtype=np.float32)
            sample_truth = np.asarray(truth[sample_rows], dtype=np.int64)
            sample_labels = np.asarray(labels[sample_rows], dtype=np.int64)
            dense_centers = np.asarray(clusterer.dense_centers_, dtype=np.float32)
            payload = {
                "variant": variant,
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
                "dense_early_abandon": str(dense_early_abandon or "off"),
                "dense_assign": str(dense_assign or "auto"),
                "dense_update": str(dense_update or "auto"),
                "dense_init": dense_init,
                "training_sample": "none",
                "k": int(k),
                "pq_fit_seconds": 0.0,
                "encode_seconds": 0.0,
                "cluster_seconds": float(cluster_seconds),
                "end_to_end_seconds": float(cluster_seconds),
                "peak_rss_bytes": int(cluster_peak),
                "cluster_sse_sample": inertia_from_assignments(sample_vectors, dense_centers, sample_labels),
            }
            payload.update(cluster_size_stats(labels, k))
            payload.update(clustering_quality(sample_truth, sample_labels))
            return payload

        return run_dense

    variant_opq_iterations = opq_iterations if config["opq_iterations"] is None else int(config["opq_iterations"])
    quality_mode = str(config["quality_mode"])
    top_l = int(config["top_l"])
    nredo = int(config["nredo"])
    pq4_fastscan = bool(config.get("pq4_fastscan", False))
    flash_exact = bool(config.get("flash_exact", False))
    pdx_exact = bool(config.get("pdx_exact", False))
    pdx_prune = bool(config.get("pdx_prune", False))
    pq4_lut_calibration = str(config.get("pq4_lut_calibration", "global"))
    training_sample = str(config.get("training_sample", "random"))
    variant_num_subquantizers, variant_codebook_size = variant_codec_settings(
        config,
        dim=int(vectors.shape[1]),
        num_subquantizers=num_subquantizers,
        codebook_size=codebook_size,
    )

    def run() -> dict[str, Any]:
        previous_env = {
            "CLOSTERA_PQ4_FASTSCAN": os.environ.get("CLOSTERA_PQ4_FASTSCAN"),
            "CLOSTERA_PQ4_LUT_CALIBRATION": os.environ.get("CLOSTERA_PQ4_LUT_CALIBRATION"),
            "CLOSTERA_FLASH_EXACT": os.environ.get("CLOSTERA_FLASH_EXACT"),
            "CLOSTERA_PDX_EXACT": os.environ.get("CLOSTERA_PDX_EXACT"),
            "CLOSTERA_PDX_PRUNE": os.environ.get("CLOSTERA_PDX_PRUNE"),
            "CLOSTERA_DENSE_EARLY_ABANDON": os.environ.get("CLOSTERA_DENSE_EARLY_ABANDON"),
        }
        os.environ["CLOSTERA_PQ4_LUT_CALIBRATION"] = pq4_lut_calibration
        if pq4_fastscan:
            os.environ["CLOSTERA_PQ4_FASTSCAN"] = "1"
        else:
            os.environ.pop("CLOSTERA_PQ4_FASTSCAN", None)
        if flash_exact:
            os.environ["CLOSTERA_FLASH_EXACT"] = "1"
        else:
            os.environ.pop("CLOSTERA_FLASH_EXACT", None)
        if pdx_exact:
            os.environ["CLOSTERA_PDX_EXACT"] = "1"
        else:
            os.environ.pop("CLOSTERA_PDX_EXACT", None)
        if pdx_prune:
            os.environ["CLOSTERA_PDX_PRUNE"] = "1"
        else:
            os.environ.pop("CLOSTERA_PDX_PRUNE", None)
        os.environ.pop("CLOSTERA_DENSE_EARLY_ABANDON", None)
        try:
            encoder = clostera.PQEncoder(
                num_subquantizers=variant_num_subquantizers,
                codebook_size=variant_codebook_size,
                iterations=pq_iterations,
                seed=seed,
                opq_iterations=variant_opq_iterations,
                training_sample=training_sample,
            )
            _encoder, pq_fit_seconds, fit_peak = timed_call(encoder.fit, train)

            codes_path = temp_codes_path(f"{variant}-")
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
                )
                raw_vectors = np.ascontiguousarray(vectors, dtype=np.float32) if quality_mode == "hybrid" else None
                clusterer._prepare_core_for_fit(codes)
                labels, cluster_seconds, cluster_peak = timed_call(clusterer._fit_predict_core, codes, raw_vectors)
                labels = np.asarray(labels, dtype=np.int64)
                sample_vectors = np.ascontiguousarray(vectors[sample_rows], dtype=np.float32)
                sample_truth = np.asarray(truth[sample_rows], dtype=np.int64)
                sample_codes = np.asarray(codes[sample_rows], dtype=np.uint8)
                sample_labels = np.asarray(labels[sample_rows], dtype=np.int64)
                dense_centers = np.asarray(clusterer.dense_centers_, dtype=np.float32)
                encoded_centers = np.asarray(clusterer.encoded_centers_, dtype=np.uint8)
                payload = {
                    "variant": variant,
                    "quality_mode": quality_mode,
                    "refine_exact_top_l": top_l,
                    "nredo": nredo,
                    "num_subquantizers": int(variant_num_subquantizers),
                    "codebook_size": int(variant_codebook_size),
                    "pq_bits": int(np.log2(variant_codebook_size)) if variant_codebook_size > 0 else 0,
                    "packed_pq4_assignment": bool(variant_codebook_size == 16),
                    "pq4_fastscan": bool(pq4_fastscan),
                    "pq4_lut_calibration": pq4_lut_calibration,
                    "flash_exact": bool(flash_exact),
                    "pdx_exact": bool(pdx_exact),
                    "pdx_prune": bool(pdx_prune),
                    "training_sample": training_sample,
                    "k": int(k),
                    "pq_fit_seconds": float(pq_fit_seconds),
                    "encode_seconds": float(encode_seconds),
                    "cluster_seconds": float(cluster_seconds),
                    "end_to_end_seconds": float(pq_fit_seconds + encode_seconds + cluster_seconds),
                    "peak_rss_bytes": int(max(fit_peak, encode_peak, cluster_peak)),
                    "reconstruction_mse": reconstruction_mse(encoder, sample_vectors, batch_rows),
                    "exact_inertia": inertia_from_assignments(sample_vectors, dense_centers, sample_labels),
                    "compressed_inertia": encoded_center_compressed_inertia(
                        encoder=encoder,
                        sample_codes=sample_codes,
                        encoded_centers=encoded_centers,
                        labels=sample_labels,
                    ),
                    "top_l_recall": top_l_recall(
                        encoder=encoder,
                        sample_vectors=sample_vectors,
                        sample_codes=sample_codes,
                        dense_centers=dense_centers,
                        top_l=top_l,
                    ),
                }
                payload.update(cluster_size_stats(labels, k))
                payload.update(clustering_quality(sample_truth, sample_labels))
                return payload
            finally:
                cleanup_memmap_array(codes, codes_path)
        finally:
            for key, value in previous_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    return run


def run_with_warmup(runner: Callable[[], dict[str, Any]], *, warmup_runs: int, timed_runs: int) -> dict[str, Any]:
    for _ in range(warmup_runs):
        runner()
    return summarize_numeric_runs([runner() for _ in range(timed_runs)])


def main() -> None:
    args = parse_args()
    os.environ["CLOSTERA_SIMD"] = args.simd_mode
    threads = set_thread_environment(args.threads)
    variants = [value.strip() for value in args.variants.split(",") if value.strip()]
    results: dict[str, Any] = {
        "benchmark": "clostera-variants",
        "threads": threads,
        "simd_mode": args.simd_mode,
        "simd_runtime": clostera.simd_runtime(),
        "versions": library_versions(),
        "datasets": {},
    }

    if args.hardware_profile is not None:
        ensure_parent(args.hardware_profile)
        args.hardware_profile.write_text(
            json.dumps(collect_hardware_profile(threads=threads, storage_path=args.output_json.parent), indent=2)
        )

    for dataset_dir in args.dataset_dir:
        vectors, truth, manifest = dataset_payload(
            dataset_dir,
            vector_column=args.vector_column,
            label_column=args.label_column,
        )
        sample_rows = sample_indices(len(vectors), args.sample_rows)
        train = train_matrix(vectors, args.train_rows, seed=args.seed)
        num_subquantizers = infer_num_subquantizers(vectors.shape[1])
        dataset_name = str(manifest.get("name") or dataset_dir.name)
        dataset_results: dict[str, Any] = {
            "manifest": manifest,
            "rows": int(len(vectors)),
            "dim": int(vectors.shape[1]),
            "num_subquantizers": int(num_subquantizers),
            "variants": {},
        }
        for current_k in k_values(manifest, args.k, args.k_multipliers, len(vectors)):
            for variant in variants:
                log_event(dataset=dataset_name, variant=variant, k=int(current_k), stage="start")
                runner = build_runner(
                    variant=variant,
                    vectors=vectors,
                    truth=truth,
                    sample_rows=sample_rows,
                    train=train,
                    k=current_k,
                    num_subquantizers=num_subquantizers,
                    codebook_size=args.codebook_size,
                    pq_iterations=args.pq_iterations,
                    cluster_iterations=args.cluster_iterations,
                    opq_iterations=args.opq_iterations,
                    seed=args.seed,
                    batch_rows=args.batch_rows,
                )
                dataset_results["variants"][f"{variant}:k={current_k}"] = run_with_warmup(
                    runner,
                    warmup_runs=args.warmup_runs,
                    timed_runs=args.timed_runs,
                )
                dataset_results["variants"][f"{variant}:k={current_k}"]["simd_mode"] = args.simd_mode
                dataset_results["variants"][f"{variant}:k={current_k}"]["simd_runtime"] = clostera.simd_runtime()
                log_event(dataset=dataset_name, variant=variant, k=int(current_k), stage="done")
                results["datasets"][dataset_name] = dataset_results
                ensure_parent(args.output_json)
                args.output_json.write_text(json.dumps(results, indent=2))

    ensure_parent(args.output_json)
    args.output_json.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
