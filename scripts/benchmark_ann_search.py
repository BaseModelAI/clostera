#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import faiss
import numpy as np
import scann

from external_bench_utils import load_ann_dataset, normalize_if_angular, recall_at_k, timed_call


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark FAISS and ScaNN on ANN-Benchmarks datasets.")
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--train-rows", type=int, default=100_000)
    parser.add_argument("--num-neighbors", type=int, default=10)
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
    ):
        os.environ[key] = text
    os.environ["OMP_DYNAMIC"] = "FALSE"
    os.environ["MKL_DYNAMIC"] = "FALSE"
    faiss.omp_set_num_threads(threads)


def infer_num_subquantizers(dim: int) -> int:
    if dim % 16 == 0 and dim >= 64:
        return min(32, dim // 4)
    for candidate in (32, 24, 20, 16, 12, 10, 8, 6, 4, 2, 1):
        if dim % candidate == 0:
            return candidate
    return 1


def search_faiss(dataset_name: str, metric: str, train: np.ndarray, test: np.ndarray, truth: np.ndarray, args: argparse.Namespace) -> dict[str, object]:
    dim = train.shape[1]
    nlist = min(max(128, int(round(math.sqrt(len(train))))), 4096)
    nprobe_values = sorted({4, 16, 64, max(1, nlist // 32)})
    metric_type = faiss.METRIC_INNER_PRODUCT if "angular" in metric else faiss.METRIC_L2
    quantizer = faiss.IndexFlatIP(dim) if metric_type == faiss.METRIC_INNER_PRODUCT else faiss.IndexFlatL2(dim)
    m = infer_num_subquantizers(dim)
    train_sample = np.ascontiguousarray(train[: min(args.train_rows, len(train))], dtype=np.float32)

    def build_index() -> faiss.IndexIVFPQ:
        index = faiss.IndexIVFPQ(quantizer, dim, nlist, m, 8, metric_type)
        index.train(train_sample)
        index.add(train)
        return index

    index, build_seconds, build_peak = timed_call(build_index)
    operating_points: list[dict[str, object]] = []
    for nprobe in nprobe_values:
        index.nprobe = min(nprobe, nlist)
        (distances, neighbors), search_seconds, search_peak = timed_call(index.search, test, args.num_neighbors)
        operating_points.append(
            {
                "algorithm": "faiss-ivfpq",
                "dataset_name": dataset_name,
                "metric": metric,
                "params": {"nlist": nlist, "nprobe": int(index.nprobe), "m": m, "nbits": 8},
                "build_seconds": build_seconds,
                "build_peak_rss_bytes": build_peak,
                "search_seconds": search_seconds,
                "search_peak_rss_bytes": search_peak,
                "queries_per_second": float(len(test) / search_seconds),
                "recall_at_k": recall_at_k(neighbors, truth, args.num_neighbors),
            }
        )
    return {"algorithm": "faiss-ivfpq", "operating_points": operating_points}


def search_faiss_rerank(
    dataset_name: str,
    metric: str,
    train: np.ndarray,
    test: np.ndarray,
    truth: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, object]:
    dim = train.shape[1]
    nlist = min(max(128, int(round(math.sqrt(len(train))))), 4096)
    nprobe_values = sorted({4, 16, 64, max(1, nlist // 32)})
    metric_type = faiss.METRIC_INNER_PRODUCT if "angular" in metric else faiss.METRIC_L2
    quantizer = faiss.IndexFlatIP(dim) if metric_type == faiss.METRIC_INNER_PRODUCT else faiss.IndexFlatL2(dim)
    m = infer_num_subquantizers(dim)
    train_sample = np.ascontiguousarray(train[: min(args.train_rows, len(train))], dtype=np.float32)
    reorder_k = max(args.num_neighbors * 10, 100)

    def build_index() -> faiss.IndexRefineFlat:
        index = faiss.IndexIVFPQ(quantizer, dim, nlist, m, 8, metric_type)
        index.train(train_sample)
        index.add(train)
        refine = faiss.IndexRefineFlat(index, faiss.swig_ptr(train))
        refine.k_factor = max(1.0, reorder_k / max(args.num_neighbors, 1))
        return refine

    refine, build_seconds, build_peak = timed_call(build_index)
    base_index = faiss.downcast_index(refine.base_index)
    operating_points: list[dict[str, object]] = []
    for nprobe in nprobe_values:
        base_index.nprobe = min(nprobe, nlist)
        (distances, neighbors), search_seconds, search_peak = timed_call(refine.search, test, args.num_neighbors)
        operating_points.append(
            {
                "algorithm": "faiss-ivfpq-rflat",
                "dataset_name": dataset_name,
                "metric": metric,
                "params": {
                    "nlist": nlist,
                    "nprobe": int(base_index.nprobe),
                    "m": m,
                    "nbits": 8,
                    "reorder_k": reorder_k,
                },
                "build_seconds": build_seconds,
                "build_peak_rss_bytes": build_peak,
                "search_seconds": search_seconds,
                "search_peak_rss_bytes": search_peak,
                "queries_per_second": float(len(test) / search_seconds),
                "recall_at_k": recall_at_k(neighbors, truth, args.num_neighbors),
            }
        )
    return {"algorithm": "faiss-ivfpq-rflat", "operating_points": operating_points}


def search_scann(dataset_name: str, metric: str, train: np.ndarray, test: np.ndarray, truth: np.ndarray, args: argparse.Namespace) -> dict[str, object]:
    dim = train.shape[1]
    num_leaves = min(max(128, int(round(math.sqrt(len(train))))), 8192)
    leaves_to_search_values = sorted({max(1, num_leaves // 100), max(1, num_leaves // 50), max(1, num_leaves // 20)})
    training_sample_size = min(args.train_rows, len(train))
    distance_measure = "dot_product" if "angular" in metric else "squared_l2"
    dimensions_per_block = max(2, min(16, dim // 64 if dim >= 64 else 2))
    reorder_k = max(args.num_neighbors * 10, 100)
    operating_points: list[dict[str, object]] = []

    for leaves_to_search in leaves_to_search_values:
        def build_searcher():
            builder = scann.scann_ops_pybind.builder(train, args.num_neighbors, distance_measure)
            builder = builder.tree(
                num_leaves=num_leaves,
                num_leaves_to_search=leaves_to_search,
                training_sample_size=training_sample_size,
            )
            ah_kwargs = {"dimensions_per_block": dimensions_per_block}
            if distance_measure == "dot_product":
                ah_kwargs["anisotropic_quantization_threshold"] = 0.2
            builder = builder.score_ah(**ah_kwargs).reorder(reorder_k)
            return builder.build()

        searcher, build_seconds, build_peak = timed_call(build_searcher)
        (neighbors, distances), search_seconds, search_peak = timed_call(searcher.search_batched, test)
        operating_points.append(
            {
                "algorithm": "scann-tree-ah",
                "dataset_name": dataset_name,
                "metric": metric,
                "params": {
                    "num_leaves": num_leaves,
                    "num_leaves_to_search": leaves_to_search,
                    "dimensions_per_block": dimensions_per_block,
                    "reorder_k": reorder_k,
                },
                "build_seconds": build_seconds,
                "build_peak_rss_bytes": build_peak,
                "search_seconds": search_seconds,
                "search_peak_rss_bytes": search_peak,
                "queries_per_second": float(len(test) / search_seconds),
                "recall_at_k": recall_at_k(neighbors, truth, args.num_neighbors),
            }
        )
    return {"algorithm": "scann-tree-ah", "operating_points": operating_points}


def main() -> None:
    args = parse_args()
    apply_thread_settings(args.threads)

    dataset = load_ann_dataset(args.dataset_path)
    train = normalize_if_angular(dataset.train, dataset.metric)
    test = normalize_if_angular(dataset.test, dataset.metric)
    truth = np.asarray(dataset.neighbors[:, : args.num_neighbors], dtype=np.int64)

    payload = {
        "dataset_name": dataset.name,
        "metric": dataset.metric,
        "rows": int(len(train)),
        "queries": int(len(test)),
        "dim": int(train.shape[1]),
        "num_neighbors": args.num_neighbors,
        "threads": args.threads,
        "results": [
            search_faiss(dataset.name, dataset.metric, train, test, truth, args),
            search_faiss_rerank(dataset.name, dataset.metric, train, test, truth, args),
            search_scann(dataset.name, dataset.metric, train, test, truth, args),
        ],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
