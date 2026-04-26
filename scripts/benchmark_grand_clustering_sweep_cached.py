#!/usr/bin/env python3
from __future__ import annotations

import gc
import json
import math
import multiprocessing as mp
import os
import queue
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

import clostera
import numpy as np

from benchmark_clostera_variants import (
    encoded_center_compressed_inertia,
    top_l_recall,
    variant_codec_settings,
    variant_config,
)
from benchmark_grand_clustering_sweep import (
    DEFAULT_AUTO_CODECS,
    DEFAULT_CLOSTERA_VARIANTS,
    DEFAULT_FAISS_METHODS,
    ENV_KEYS,
    LoadedDataset,
    ann_k_grid,
    assign_with_centroids,
    build_faiss_kmeans_runner,
    cleanup_memmap_array,
    clostera_variant_environment,
    cluster_size_stats,
    exact_dense_method,
    faiss_clustering,
    faiss_flat_index,
    faiss_module,
    infer_num_subquantizers,
    labeled_k_grid,
    load_ann_clustering_dataset,
    load_labeled_dataset,
    log_event,
    maybe_label_metrics,
    parse_args,
    reconstruction_metrics,
    run_auto_k_report,
    sample_indices,
    skip_reason_for_method,
    skipped_payload,
    split_csv,
    temp_codes_path,
    vectors_for_metric,
    write_checkpoint,
    assignment_metrics,
)
from hardening_utils import collect_hardware_profile, library_versions, set_thread_environment, summarize_numeric_runs, timed_call


class BenchmarkTimeoutError(RuntimeError):
    pass


class BenchmarkChildError(RuntimeError):
    pass


def _timeout_worker(result_queue: Any, fn: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    try:
        result_queue.put(("ok", fn(*args, **kwargs)))
    except BaseException as exc:  # noqa: BLE001 - serialize worker failures into the benchmark JSON.
        result_queue.put(
            (
                "error",
                type(exc).__name__,
                str(exc),
                traceback.format_exc(limit=20),
            )
        )


def run_with_timeout(fn: Any, *args: Any, timeout_seconds: int, **kwargs: Any) -> Any:
    timeout_seconds = int(timeout_seconds)
    if timeout_seconds <= 0:
        return fn(*args, **kwargs)

    context = mp.get_context("fork")
    result_queue = context.Queue(maxsize=1)
    process = context.Process(target=_timeout_worker, args=(result_queue, fn, args, kwargs))
    process.start()
    process.join(timeout_seconds)
    if process.is_alive():
        process.kill()
        process.join(10)
        if process.is_alive():
            process.terminate()
            process.join(10)
        raise BenchmarkTimeoutError(f"run exceeded {timeout_seconds} seconds")

    try:
        status = result_queue.get_nowait()
    except queue.Empty as exc:
        raise BenchmarkChildError(f"worker exited with code {process.exitcode} without a result") from exc

    if status[0] == "ok":
        return status[1]
    _, error_type, message, stack = status
    raise BenchmarkChildError(f"{error_type}: {message}\n{stack}")


def failure_payload(
    *,
    name: str,
    metric: str,
    k: int | None = None,
    failure_type: str,
    error: str,
    timeout_seconds: int | None = None,
    variant: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "method": name,
        "metric": metric,
        "failed": True,
        "failure_type": failure_type,
        "error": error[:4000],
    }
    if variant is not None:
        payload["variant"] = variant
    if k is not None:
        payload["k"] = int(k)
    if timeout_seconds is not None:
        payload["timeout_seconds"] = int(timeout_seconds)
    return payload


def run_payload_or_failure(
    fn: Any,
    *,
    args: Any,
    display_name: str,
    metric: str,
    failure_k: int | None = None,
    failure_variant: str | None = None,
    pass_metric_to_fn: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    try:
        if pass_metric_to_fn:
            kwargs.setdefault("metric", metric)
        payload = run_with_timeout(fn, timeout_seconds=int(args.run_timeout_seconds), **kwargs)
        return summarize_one(payload)
    except BenchmarkTimeoutError as exc:
        return failure_payload(
            name=display_name,
            metric=metric,
            k=failure_k,
            variant=failure_variant,
            failure_type="timeout",
            error=str(exc),
            timeout_seconds=int(args.run_timeout_seconds),
        )
    except BenchmarkChildError as exc:
        return failure_payload(
            name=display_name,
            metric=metric,
            k=failure_k,
            variant=failure_variant,
            failure_type="exception",
            error=str(exc),
            timeout_seconds=int(args.run_timeout_seconds),
        )


def random_train_matrix(vectors: np.ndarray, train_rows: int, *, seed: int) -> np.ndarray:
    rows = min(int(train_rows), len(vectors))
    if rows <= 0:
        raise ValueError("train_rows must be positive")
    if rows == len(vectors):
        return np.ascontiguousarray(vectors, dtype=np.float32)
    rng = np.random.default_rng(int(seed))
    indices = np.sort(rng.choice(len(vectors), size=rows, replace=False))
    return np.ascontiguousarray(vectors[indices], dtype=np.float32)


def is_complete(row: Any) -> bool:
    if not isinstance(row, dict) or row.get("incomplete"):
        return False
    if row.get("failed"):
        return row.get("failure_type") == "timeout"
    return True


def summarize_one(payload: dict[str, Any]) -> dict[str, Any]:
    return summarize_numeric_runs([payload])


def load_or_initialize_results(args: Any, *, threads: dict[str, int]) -> dict[str, Any]:
    if args.output_json.exists():
        results = json.loads(args.output_json.read_text())
        results["resume_started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        results["cached_resume"] = True
        results.setdefault("resume_events", []).append(
            {
                "utc": results["resume_started_utc"],
                "mode": "cached-codec-groups",
                "reason": "resume missing rows after stopping the uncached grand sweep",
            }
        )
        return results

    hardware = collect_hardware_profile(threads=threads, storage_path=args.output_json.parent)
    if args.hardware_profile is not None:
        write_checkpoint(args.hardware_profile, hardware)
    return {
        "benchmark": "grand-clustering-pareto-sweep",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cached_resume": True,
        "threads": threads,
        "thread_budget": int(args.threads),
        "simd_mode": args.simd_mode,
        "simd_runtime": clostera.simd_runtime(),
        "seed": int(args.seed),
        "warmup_runs": int(args.warmup_runs),
        "timed_runs": int(args.timed_runs),
        "versions": library_versions(),
        "hardware": hardware,
        "clostera_variants": split_csv(args.variants),
        "faiss_methods": split_csv(args.faiss_methods),
        "auto_codecs": split_csv(args.auto_codecs),
        "datasets": {},
    }


def ensure_dataset_entry(results: dict[str, Any], dataset: LoadedDataset, k_grid: list[int]) -> dict[str, Any]:
    resolved_k_grid = [int(value) for value in k_grid]
    entry = results.setdefault("datasets", {}).setdefault(
        dataset.name,
        {
            "dataset": dataset.name,
            "kind": dataset.kind,
            "source": dataset.source,
            "manifest": dataset.manifest,
            "true_k": dataset.true_k,
            "rows": int(dataset.vectors.shape[0]),
            "dim": int(dataset.vectors.shape[1]),
            "k_grid": resolved_k_grid,
            "metrics": {},
        },
    )
    entry.setdefault("metrics", {})
    entry["k_grid"] = sorted({int(value) for value in entry.get("k_grid", [])} | set(resolved_k_grid))
    return entry


def ensure_metric_entry(
    results: dict[str, Any],
    dataset: LoadedDataset,
    metric: str,
    vectors: np.ndarray,
    train: np.ndarray,
    sample_rows: np.ndarray,
    num_subquantizers: int,
    k_grid: list[int],
) -> dict[str, Any]:
    resolved_k_grid = [int(value) for value in k_grid]
    dataset_entry = ensure_dataset_entry(results, dataset, k_grid)
    metric_entry = dataset_entry["metrics"].setdefault(
        metric,
        {
            "metric": metric,
            "native_metric": dataset.native_metric,
            "rows": int(len(vectors)),
            "dim": int(vectors.shape[1]),
            "sample_rows": int(len(sample_rows)),
            "train_rows": int(len(train)),
            "num_subquantizers": int(num_subquantizers),
            "k_grid": resolved_k_grid,
            "clostera": {},
            "faiss": {},
            "auto_k": {},
        },
    )
    metric_entry["k_grid"] = sorted({int(value) for value in metric_entry.get("k_grid", [])} | set(resolved_k_grid))
    metric_entry.setdefault("clostera", {})
    metric_entry.setdefault("faiss", {})
    metric_entry.setdefault("auto_k", {})
    return metric_entry


def clostera_codec_key(
    *,
    variant: str,
    metric: str,
    dim: int,
    num_subquantizers: int,
    codebook_size: int,
    opq_iterations: int,
) -> tuple[Any, ...]:
    config = variant_config(variant)
    variant_opq_iterations = opq_iterations if config["opq_iterations"] is None else int(config["opq_iterations"])
    resolved_m, resolved_codebook = variant_codec_settings(
        config,
        dim=dim,
        num_subquantizers=num_subquantizers,
        codebook_size=codebook_size,
    )
    return (
        metric,
        int(resolved_m),
        int(resolved_codebook),
        int(variant_opq_iterations),
        str(config.get("training_sample", "random")),
    )


def clostera_group_config(
    *,
    codec_key: tuple[Any, ...],
    variants: list[str],
    dim: int,
    num_subquantizers: int,
    codebook_size: int,
    opq_iterations: int,
) -> dict[str, Any]:
    for variant in variants:
        if clostera_codec_key(
            variant=variant,
            metric=str(codec_key[0]),
            dim=dim,
            num_subquantizers=num_subquantizers,
            codebook_size=codebook_size,
            opq_iterations=opq_iterations,
        ) == codec_key:
            return variant_config(variant)
    return {}


def fit_clostera_codec_group(
    *,
    codec_key: tuple[Any, ...],
    representative_config: dict[str, Any],
    train: np.ndarray,
    vectors: np.ndarray,
    pq_iterations: int,
    seed: int,
    batch_rows: int,
    scratch_dir: Path,
) -> dict[str, Any]:
    metric, resolved_m, resolved_codebook, resolved_opq, training_sample = codec_key
    with clostera_variant_environment(representative_config):
        encoder = clostera.PQEncoder(
            num_subquantizers=int(resolved_m),
            codebook_size=int(resolved_codebook),
            iterations=int(pq_iterations),
            seed=int(seed),
            opq_iterations=int(resolved_opq),
            metric=str(metric),
            training_sample=str(training_sample),
        )
        _encoder, pq_fit_seconds, fit_peak = timed_call(encoder.fit, train)
        codes_path = temp_codes_path(scratch_dir, f"clostera-cache-m{resolved_m}-ks{resolved_codebook}-opq{resolved_opq}-{metric}-")
        codes, encode_seconds, encode_peak = timed_call(
            encoder.transform,
            vectors,
            batch_size=batch_rows,
            output_path=codes_path,
        )
    return {
        "encoder": encoder,
        "codes": codes,
        "codes_path": codes_path,
        "pq_fit_seconds": float(pq_fit_seconds),
        "encode_seconds": float(encode_seconds),
        "fit_peak": int(fit_peak),
        "encode_peak": int(encode_peak),
        "codec_group_id": "|".join(str(part) for part in codec_key),
    }


def clostera_payload_from_cache(
    *,
    cache: dict[str, Any],
    variant: str,
    metric: str,
    vectors: np.ndarray,
    truth: np.ndarray | None,
    sample_rows: np.ndarray,
    k: int,
    cluster_iterations: int,
    seed: int,
    batch_rows: int,
) -> dict[str, Any]:
    config = variant_config(variant)
    quality_mode = str(config["quality_mode"])
    top_l = int(config["top_l"])
    nredo = int(config["nredo"])
    encoder = cache["encoder"]
    codes = cache["codes"]
    with clostera_variant_environment(config):
        clusterer = clostera.PQKMeans(
            encoder=encoder,
            k=int(k),
            iterations=int(cluster_iterations),
            seed=int(seed),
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
        "num_subquantizers": int(encoder.num_subquantizers),
        "codebook_size": int(encoder.codebook_size),
        "pq_bits": int(round(math.log2(encoder.codebook_size))),
        "packed_pq4_assignment": bool(encoder.codebook_size == 16),
        "pq4_fastscan": bool(config.get("pq4_fastscan", False)),
        "pq4_lut_calibration": str(config.get("pq4_lut_calibration", "global")),
        "flash_exact": bool(config.get("flash_exact", False)),
        "pdx_exact": bool(config.get("pdx_exact", False)),
        "pdx_prune": bool(config.get("pdx_prune", False)),
        "dense_early_abandon": str(config.get("dense_early_abandon", "off")),
        "training_sample": str(config.get("training_sample", "random")),
        "k": int(k),
        "pq_fit_seconds": float(cache["pq_fit_seconds"]),
        "encode_seconds": float(cache["encode_seconds"]),
        "cluster_seconds": float(cluster_seconds),
        "end_to_end_seconds": float(cache["pq_fit_seconds"] + cache["encode_seconds"] + cluster_seconds),
        "peak_rss_bytes": int(max(cache["fit_peak"], cache["encode_peak"], cluster_peak)),
        "simd_runtime": clostera.simd_runtime(),
        "codec_cache_reused": True,
        "codec_group_id": cache["codec_group_id"],
    }
    payload.update(reconstruction_metrics(metric, sample_vectors, reconstructed))
    payload.update(assignment_metrics(metric=metric, vectors=sample_vectors, centers=dense_centers, labels=sample_labels))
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
    payload.update(cluster_size_stats(labels, int(k)))
    payload.update(maybe_label_metrics(truth, sample_rows, labels))
    return payload


def clostera_dense_payload(
    *,
    variant: str,
    metric: str,
    vectors: np.ndarray,
    truth: np.ndarray | None,
    sample_rows: np.ndarray,
    k: int,
    cluster_iterations: int,
    seed: int,
) -> dict[str, Any]:
    config = variant_config(variant)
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
        "codec_cache_reused": False,
        "codec_group_id": "dense-exact",
    }
    payload.update(assignment_metrics(metric=metric, vectors=sample_vectors, centers=dense_centers, labels=sample_labels))
    payload.update(cluster_size_stats(labels, int(k)))
    payload.update(maybe_label_metrics(truth, sample_rows, labels))
    return payload


def clostera_codec_group_payloads(
    *,
    codec_key: tuple[Any, ...],
    representative_config: dict[str, Any],
    train: np.ndarray,
    vectors: np.ndarray,
    truth: np.ndarray | None,
    sample_rows: np.ndarray,
    jobs: list[tuple[str, int, str]],
    pq_iterations: int,
    cluster_iterations: int,
    seed: int,
    batch_rows: int,
    scratch_dir: Path,
) -> dict[str, dict[str, Any]]:
    metric = str(codec_key[0])
    cache = fit_clostera_codec_group(
        codec_key=codec_key,
        representative_config=representative_config,
        train=train,
        vectors=vectors,
        pq_iterations=pq_iterations,
        seed=seed,
        batch_rows=batch_rows,
        scratch_dir=scratch_dir,
    )
    try:
        payloads: dict[str, dict[str, Any]] = {}
        for variant, current_k, row_key in jobs:
            payloads[row_key] = clostera_payload_from_cache(
                cache=cache,
                variant=variant,
                metric=metric,
                vectors=vectors,
                truth=truth,
                sample_rows=sample_rows,
                k=int(current_k),
                cluster_iterations=cluster_iterations,
                seed=seed,
                batch_rows=batch_rows,
            )
        return payloads
    finally:
        cleanup_memmap_array(cache.get("codes"), cache.get("codes_path"))
        del cache
        gc.collect()


def faiss_pq_settings(method: str, *, dim: int, num_subquantizers: int) -> tuple[int, int, bool]:
    bits = 4 if method.endswith("pq4") else 8
    codebook_size = 1 << bits
    resolved_m = num_subquantizers * (2 if bits == 4 and dim % (num_subquantizers * 2) == 0 else 1)
    return int(resolved_m), int(codebook_size), bool(method.startswith("faiss-opq"))


def faiss_codec_key(method: str, *, metric: str, dim: int, num_subquantizers: int, opq_iterations: int) -> tuple[Any, ...]:
    resolved_m, codebook_size, opq = faiss_pq_settings(method, dim=dim, num_subquantizers=num_subquantizers)
    return (method, metric, int(resolved_m), int(codebook_size), int(opq_iterations if opq else 0))


def build_faiss_codec(
    faiss: Any,
    *,
    method: str,
    dim: int,
    num_subquantizers: int,
    codebook_size: int,
    pq_iterations: int,
    opq_iterations: int,
) -> Any:
    bits = int(round(math.log2(codebook_size)))
    if method.startswith("faiss-opq"):
        opq = faiss.OPQMatrix(dim, num_subquantizers)
        opq.niter = int(opq_iterations)
        opq.niter_pq = int(pq_iterations)
        codec = faiss.IndexPreTransform(opq, faiss.IndexPQ(dim, num_subquantizers, bits))
        faiss.downcast_index(codec.index).pq.cp.niter = int(pq_iterations)
        return codec
    codec = faiss.IndexPQ(dim, num_subquantizers, bits)
    codec.pq.cp.niter = int(pq_iterations)
    return codec


def fit_faiss_codec_group(
    *,
    method: str,
    metric: str,
    vectors: np.ndarray,
    train: np.ndarray,
    num_subquantizers: int,
    codebook_size: int,
    pq_iterations: int,
    opq_iterations: int,
    batch_rows: int,
    threads: int,
    scratch_dir: Path,
) -> dict[str, Any]:
    faiss = faiss_module(threads)
    codec = build_faiss_codec(
        faiss,
        method=method,
        dim=int(vectors.shape[1]),
        num_subquantizers=int(num_subquantizers),
        codebook_size=int(codebook_size),
        pq_iterations=int(pq_iterations),
        opq_iterations=int(opq_iterations),
    )
    _codec, pq_fit_seconds, fit_peak = timed_call(codec.train, train)
    codes_path = temp_codes_path(scratch_dir, f"{method}-{metric}-cache-")
    code_size = int(codec.sa_code_size())

    def encode_chunks() -> np.ndarray:
        codes = np.memmap(codes_path, mode="w+", dtype=np.uint8, shape=(len(vectors), code_size))
        for start in range(0, len(vectors), batch_rows):
            end = min(start + batch_rows, len(vectors))
            codes[start:end] = codec.sa_encode(np.ascontiguousarray(vectors[start:end], dtype=np.float32))
        codes.flush()
        return codes

    codes, encode_seconds, encode_peak = timed_call(encode_chunks)
    return {
        "faiss": faiss,
        "codec": codec,
        "codes": codes,
        "codes_path": codes_path,
        "pq_fit_seconds": float(pq_fit_seconds),
        "encode_seconds": float(encode_seconds),
        "fit_peak": int(fit_peak),
        "encode_peak": int(encode_peak),
        "codec_group_id": f"{method}|{metric}|m={num_subquantizers}|ks={codebook_size}|opq={opq_iterations}",
    }


def faiss_pq_payload_from_cache(
    *,
    cache: dict[str, Any],
    method: str,
    metric: str,
    vectors: np.ndarray,
    truth: np.ndarray | None,
    sample_rows: np.ndarray,
    k: int,
    cluster_iterations: int,
    seed: int,
    batch_rows: int,
) -> dict[str, Any]:
    faiss = cache["faiss"]
    codec = cache["codec"]
    codes = cache["codes"]

    def cluster_codes() -> tuple[np.ndarray, np.ndarray]:
        clustering = faiss_clustering(faiss, vectors.shape[1], int(k), metric=metric, iterations=cluster_iterations, seed=seed)
        assign_index = faiss_flat_index(faiss, vectors.shape[1], metric)
        clustering.train_encoded(codes, codec, assign_index)
        centroids = faiss.vector_to_array(clustering.centroids).reshape(int(k), vectors.shape[1])
        labels = assign_with_centroids(
            faiss=faiss,
            vectors=vectors,
            centroids=centroids,
            metric=metric,
            batch_rows=batch_rows,
        )
        return np.ascontiguousarray(centroids, dtype=np.float32), labels

    (centroids, labels), cluster_seconds, cluster_peak = timed_call(cluster_codes)
    labels = np.asarray(labels, dtype=np.int64)
    sample_vectors = np.ascontiguousarray(vectors[sample_rows], dtype=np.float32)
    sample_labels = np.asarray(labels[sample_rows], dtype=np.int64)
    sample_codes = codec.sa_encode(sample_vectors)
    reconstructed = np.asarray(codec.sa_decode(sample_codes), dtype=np.float32)
    payload: dict[str, Any] = {
        "method": method,
        "metric": metric,
        "k": int(k),
        "num_subquantizers": int(cache["codes"].shape[1] * 2 if method.endswith("pq4") else cache["codes"].shape[1]),
        "codebook_size": 16 if method.endswith("pq4") else 256,
        "pq_bits": 4 if method.endswith("pq4") else 8,
        "opq": bool(method.startswith("faiss-opq")),
        "pq_fit_seconds": float(cache["pq_fit_seconds"]),
        "encode_seconds": float(cache["encode_seconds"]),
        "cluster_seconds": float(cluster_seconds),
        "end_to_end_seconds": float(cache["pq_fit_seconds"] + cache["encode_seconds"] + cluster_seconds),
        "peak_rss_bytes": int(max(cache["fit_peak"], cache["encode_peak"], cluster_peak)),
        "faiss_compile_options": faiss.get_compile_options(),
        "codec_cache_reused": True,
        "codec_group_id": cache["codec_group_id"],
    }
    payload.update(reconstruction_metrics(metric, sample_vectors, reconstructed))
    payload.update(assignment_metrics(metric=metric, vectors=sample_vectors, centers=centroids, labels=sample_labels))
    payload.update(cluster_size_stats(labels, int(k)))
    payload.update(maybe_label_metrics(truth, sample_rows, labels))
    return payload


def faiss_codec_group_payloads(
    *,
    method: str,
    metric: str,
    vectors: np.ndarray,
    truth: np.ndarray | None,
    sample_rows: np.ndarray,
    train: np.ndarray,
    jobs: list[tuple[str, int, str]],
    num_subquantizers: int,
    codebook_size: int,
    pq_iterations: int,
    opq_iterations: int,
    cluster_iterations: int,
    seed: int,
    batch_rows: int,
    threads: int,
    scratch_dir: Path,
) -> dict[str, dict[str, Any]]:
    cache = fit_faiss_codec_group(
        method=method,
        metric=metric,
        vectors=vectors,
        train=train,
        num_subquantizers=num_subquantizers,
        codebook_size=codebook_size,
        pq_iterations=pq_iterations,
        opq_iterations=opq_iterations,
        batch_rows=batch_rows,
        threads=threads,
        scratch_dir=scratch_dir,
    )
    try:
        payloads: dict[str, dict[str, Any]] = {}
        for method_name, current_k, row_key in jobs:
            payloads[row_key] = faiss_pq_payload_from_cache(
                cache=cache,
                method=method_name,
                metric=metric,
                vectors=vectors,
                truth=truth,
                sample_rows=sample_rows,
                k=int(current_k),
                cluster_iterations=cluster_iterations,
                seed=seed,
                batch_rows=batch_rows,
            )
        return payloads
    finally:
        cleanup_memmap_array(cache.get("codes"), cache.get("codes_path"))
        del cache
        gc.collect()


def expected_row_keys(
    *,
    args: Any,
    dataset: LoadedDataset,
    k_grid: list[int],
    variants: list[str],
    faiss_methods: list[str],
) -> tuple[list[str], list[str]]:
    clostera_keys: list[str] = []
    faiss_keys: list[str] = []
    for k in k_grid:
        for variant in variants:
            clostera_keys.append(f"{variant}:k={k}")
        for method in faiss_methods:
            faiss_keys.append(f"{method}:k={k}")
    return clostera_keys, faiss_keys


def metric_complete(metric_entry: dict[str, Any], clostera_keys: list[str], faiss_keys: list[str], auto_codecs: list[str]) -> bool:
    return (
        all(is_complete(metric_entry.get("clostera", {}).get(key)) for key in clostera_keys)
        and all(is_complete(metric_entry.get("faiss", {}).get(key)) for key in faiss_keys)
        and all(is_complete(metric_entry.get("auto_k", {}).get(codec)) for codec in auto_codecs)
    )


def run_metric_cached(
    *,
    args: Any,
    results: dict[str, Any],
    dataset: LoadedDataset,
    metric: str,
    k_grid: list[int],
    variants: list[str],
    faiss_methods: list[str],
    auto_codecs: list[str],
) -> None:
    vectors = vectors_for_metric(dataset.vectors, metric)
    train = random_train_matrix(vectors, args.train_rows, seed=args.seed)
    sample_rows = sample_indices(len(vectors), args.sample_rows)
    num_subquantizers = int(dataset.manifest.get("recommended_num_subquantizers") or infer_num_subquantizers(vectors.shape[1]))
    scratch_dir = args.scratch_dir / dataset.name / metric
    metric_entry = ensure_metric_entry(results, dataset, metric, vectors, train, sample_rows, num_subquantizers, k_grid)
    clostera_keys, faiss_keys = expected_row_keys(
        args=args,
        dataset=dataset,
        k_grid=k_grid,
        variants=variants,
        faiss_methods=faiss_methods,
    )
    if metric_complete(metric_entry, clostera_keys, faiss_keys, auto_codecs):
        log_event(dataset=dataset.name, metric=metric, stage="skip-complete-metric")
        return

    write_checkpoint(args.output_json, results)

    for auto_codec in auto_codecs:
        if is_complete(metric_entry["auto_k"].get(auto_codec)):
            continue
        log_event(dataset=dataset.name, metric=metric, auto_codec=auto_codec, stage="start-auto-k")
        metric_entry["auto_k"][auto_codec] = run_payload_or_failure(
            run_auto_k_report,
            args=args,
            display_name=auto_codec,
            metric=metric,
            name=auto_codec,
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

    clostera_groups: dict[tuple[Any, ...], list[tuple[str, int, str]]] = defaultdict(list)
    for current_k in k_grid:
        for variant in variants:
            row_key = f"{variant}:k={current_k}"
            if is_complete(metric_entry["clostera"].get(row_key)):
                continue
            reason = skip_reason_for_method(args=args, dataset=dataset, name=variant, k=int(current_k))
            if reason is not None:
                log_event(dataset=dataset.name, metric=metric, variant=variant, k=int(current_k), stage="skip", reason=reason)
                metric_entry["clostera"][row_key] = skipped_payload(name=variant, metric=metric, k=int(current_k), reason=reason)
                write_checkpoint(args.output_json, results)
                continue
            config = variant_config(variant)
            if config.get("dense_exact", False):
                log_event(dataset=dataset.name, metric=metric, variant=variant, k=int(current_k), stage="start-dense")
                metric_entry["clostera"][row_key] = run_payload_or_failure(
                    clostera_dense_payload,
                    args=args,
                    display_name="clostera",
                    metric=metric,
                    failure_k=int(current_k),
                    failure_variant=variant,
                    variant=variant,
                    vectors=vectors,
                    truth=dataset.labels,
                    sample_rows=sample_rows,
                    k=int(current_k),
                    cluster_iterations=args.cluster_iterations,
                    seed=args.seed,
                )
                log_event(dataset=dataset.name, metric=metric, variant=variant, k=int(current_k), stage="done-dense")
                write_checkpoint(args.output_json, results)
                continue
            key = clostera_codec_key(
                variant=variant,
                metric=metric,
                dim=int(vectors.shape[1]),
                num_subquantizers=num_subquantizers,
                codebook_size=args.codebook_size,
                opq_iterations=args.opq_iterations,
            )
            clostera_groups[key].append((variant, int(current_k), row_key))

    for codec_key, jobs in clostera_groups.items():
        representative = clostera_group_config(
            codec_key=codec_key,
            variants=[job[0] for job in jobs],
            dim=int(vectors.shape[1]),
            num_subquantizers=num_subquantizers,
            codebook_size=args.codebook_size,
            opq_iterations=args.opq_iterations,
        )
        log_event(dataset=dataset.name, metric=metric, codec_group="clostera", key=list(codec_key), jobs=len(jobs), stage="fit-encode-start")
        try:
            payloads = run_with_timeout(
                clostera_codec_group_payloads,
                timeout_seconds=int(args.run_timeout_seconds),
                codec_key=codec_key,
                representative_config=representative,
                train=train,
                vectors=vectors,
                truth=dataset.labels,
                sample_rows=sample_rows,
                jobs=jobs,
                pq_iterations=args.pq_iterations,
                cluster_iterations=args.cluster_iterations,
                seed=args.seed,
                batch_rows=args.batch_rows,
                scratch_dir=scratch_dir,
            )
        except BenchmarkTimeoutError as exc:
            log_event(dataset=dataset.name, metric=metric, codec_group="clostera", key=list(codec_key), stage="fit-encode-timeout", error=str(exc))
            for variant, current_k, row_key in jobs:
                metric_entry["clostera"][row_key] = failure_payload(
                    name="clostera",
                    variant=variant,
                    metric=metric,
                    k=int(current_k),
                    failure_type="timeout",
                    error=str(exc),
                    timeout_seconds=int(args.run_timeout_seconds),
                )
            write_checkpoint(args.output_json, results)
            continue
        except BenchmarkChildError as exc:
            log_event(dataset=dataset.name, metric=metric, codec_group="clostera", key=list(codec_key), stage="fit-encode-failed", error=str(exc))
            for variant, current_k, row_key in jobs:
                metric_entry["clostera"][row_key] = failure_payload(
                    name="clostera",
                    variant=variant,
                    metric=metric,
                    k=int(current_k),
                    failure_type="exception",
                    error=str(exc),
                    timeout_seconds=int(args.run_timeout_seconds),
                )
            write_checkpoint(args.output_json, results)
            continue
        except Exception as exc:  # noqa: BLE001 - record benchmark failures and continue.
            log_event(dataset=dataset.name, metric=metric, codec_group="clostera", key=list(codec_key), stage="fit-encode-failed", error=str(exc))
            for variant, current_k, row_key in jobs:
                metric_entry["clostera"][row_key] = failure_payload(
                    name="clostera",
                    variant=variant,
                    metric=metric,
                    k=int(current_k),
                    failure_type="codec-fit-exception",
                    error=str(exc),
                    timeout_seconds=int(args.run_timeout_seconds),
                )
            write_checkpoint(args.output_json, results)
            continue
        log_event(dataset=dataset.name, metric=metric, codec_group="clostera", key=list(codec_key), jobs=len(jobs), stage="fit-encode-done")
        for variant, current_k, row_key in jobs:
            if is_complete(metric_entry["clostera"].get(row_key)):
                continue
            log_event(dataset=dataset.name, metric=metric, variant=variant, k=int(current_k), stage="done-cached")
            metric_entry["clostera"][row_key] = summarize_one(payloads[row_key])
            write_checkpoint(args.output_json, results)

    # FAISS dense KMeans is inherently per-K. Keep it separate.
    for current_k in k_grid:
        row_key = f"faiss-kmeans:k={current_k}"
        if "faiss-kmeans" not in faiss_methods or is_complete(metric_entry["faiss"].get(row_key)):
            continue
        reason = skip_reason_for_method(args=args, dataset=dataset, name="faiss-kmeans", k=int(current_k))
        if reason is not None:
            log_event(dataset=dataset.name, metric=metric, method="faiss-kmeans", k=int(current_k), stage="skip", reason=reason)
            metric_entry["faiss"][row_key] = skipped_payload(name="faiss-kmeans", metric=metric, k=int(current_k), reason=reason)
            write_checkpoint(args.output_json, results)
            continue
        log_event(dataset=dataset.name, metric=metric, method="faiss-kmeans", k=int(current_k), stage="start")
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
        metric_entry["faiss"][row_key] = run_payload_or_failure(
            runner,
            args=args,
            display_name="faiss-kmeans",
            metric=metric,
            failure_k=int(current_k),
            pass_metric_to_fn=False,
        )
        log_event(dataset=dataset.name, metric=metric, method="faiss-kmeans", k=int(current_k), stage="done")
        write_checkpoint(args.output_json, results)

    faiss_groups: dict[tuple[Any, ...], list[tuple[str, int, str]]] = defaultdict(list)
    for current_k in k_grid:
        for method in faiss_methods:
            if method == "faiss-kmeans":
                continue
            row_key = f"{method}:k={current_k}"
            if is_complete(metric_entry["faiss"].get(row_key)):
                continue
            reason = skip_reason_for_method(args=args, dataset=dataset, name=method, k=int(current_k))
            if reason is not None:
                log_event(dataset=dataset.name, metric=metric, method=method, k=int(current_k), stage="skip", reason=reason)
                metric_entry["faiss"][row_key] = skipped_payload(name=method, metric=metric, k=int(current_k), reason=reason)
                write_checkpoint(args.output_json, results)
                continue
            key = faiss_codec_key(method, metric=metric, dim=int(vectors.shape[1]), num_subquantizers=num_subquantizers, opq_iterations=args.opq_iterations)
            faiss_groups[key].append((method, int(current_k), row_key))

    for codec_key, jobs in faiss_groups.items():
        method, _, resolved_m, resolved_codebook, resolved_opq = codec_key
        log_event(dataset=dataset.name, metric=metric, codec_group="faiss", key=list(codec_key), jobs=len(jobs), stage="fit-encode-start")
        try:
            payloads = run_with_timeout(
                faiss_codec_group_payloads,
                timeout_seconds=int(args.run_timeout_seconds),
                method=str(method),
                metric=metric,
                vectors=vectors,
                truth=dataset.labels,
                sample_rows=sample_rows,
                train=train,
                jobs=jobs,
                num_subquantizers=int(resolved_m),
                codebook_size=int(resolved_codebook),
                pq_iterations=args.pq_iterations,
                opq_iterations=int(resolved_opq),
                cluster_iterations=args.cluster_iterations,
                seed=args.seed,
                batch_rows=args.batch_rows,
                threads=args.threads,
                scratch_dir=scratch_dir,
            )
        except BenchmarkTimeoutError as exc:
            log_event(dataset=dataset.name, metric=metric, codec_group="faiss", key=list(codec_key), stage="fit-encode-timeout", error=str(exc))
            for method_name, current_k, row_key in jobs:
                metric_entry["faiss"][row_key] = failure_payload(
                    name=method_name,
                    metric=metric,
                    k=int(current_k),
                    failure_type="timeout",
                    error=str(exc),
                    timeout_seconds=int(args.run_timeout_seconds),
                )
            write_checkpoint(args.output_json, results)
            continue
        except BenchmarkChildError as exc:
            log_event(dataset=dataset.name, metric=metric, codec_group="faiss", key=list(codec_key), stage="fit-encode-failed", error=str(exc))
            for method_name, current_k, row_key in jobs:
                metric_entry["faiss"][row_key] = failure_payload(
                    name=method_name,
                    metric=metric,
                    k=int(current_k),
                    failure_type="exception",
                    error=str(exc),
                    timeout_seconds=int(args.run_timeout_seconds),
                )
            write_checkpoint(args.output_json, results)
            continue
        except Exception as exc:  # noqa: BLE001 - record benchmark failures and continue.
            log_event(dataset=dataset.name, metric=metric, codec_group="faiss", key=list(codec_key), stage="fit-encode-failed", error=str(exc))
            for method_name, current_k, row_key in jobs:
                metric_entry["faiss"][row_key] = failure_payload(
                    name=method_name,
                    metric=metric,
                    k=int(current_k),
                    failure_type="codec-fit-exception",
                    error=str(exc),
                    timeout_seconds=int(args.run_timeout_seconds),
                )
            write_checkpoint(args.output_json, results)
            continue
        log_event(dataset=dataset.name, metric=metric, codec_group="faiss", key=list(codec_key), jobs=len(jobs), stage="fit-encode-done")
        for method_name, current_k, row_key in jobs:
            if is_complete(metric_entry["faiss"].get(row_key)):
                continue
            log_event(dataset=dataset.name, metric=metric, method=method_name, k=int(current_k), stage="done-cached")
            metric_entry["faiss"][row_key] = summarize_one(payloads[row_key])
            write_checkpoint(args.output_json, results)

    del vectors
    del train
    gc.collect()


def main() -> None:
    args = parse_args()
    os.environ["CLOSTERA_SIMD"] = args.simd_mode
    threads = set_thread_environment(args.threads)
    variants = split_csv(args.variants)
    faiss_methods = split_csv(args.faiss_methods)
    auto_codecs = split_csv(args.auto_codecs)
    metrics = split_csv(args.metrics)
    results = load_or_initialize_results(args, threads=threads)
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
        k_grid = (
            labeled_k_grid(int(dataset.true_k), args.k_multipliers, len(dataset.vectors))
            if dataset.true_k is not None
            else ann_k_grid(args.ann_k_grid, len(dataset.vectors))
        )
        ensure_dataset_entry(results, dataset, k_grid)
        write_checkpoint(args.output_json, results)
        for metric in metrics:
            if metric not in {"sqeuclidean", "cosine"}:
                raise ValueError("metrics must contain only sqeuclidean and/or cosine")
            log_event(dataset=dataset.name, metric=metric, stage="resume-metric")
            run_metric_cached(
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
    print(json.dumps({"output_json": str(args.output_json), "datasets": len(results["datasets"]), "cached_resume": True}, indent=2))


if __name__ == "__main__":
    main()
