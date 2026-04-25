#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import faiss
import numpy as np

import clostera
from external_bench_utils import (
    chunk_ranges,
    evenly_spaced_indices,
    evenly_spaced_rows,
    load_ann_dataset,
    mean_squared_error,
    normalize_if_angular,
    open_synthetic_vectors,
    timed_call,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark clostera and FAISS on the codec overlap (PQ / OPQ).")
    parser.add_argument("--dataset-kind", choices=["ann", "synthetic"], required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=65_536)
    parser.add_argument("--sample-rows", type=int, default=16_384)
    parser.add_argument("--batch-rows", type=int, default=131_072)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--num-subquantizers", type=int, default=16)
    parser.add_argument("--codebook-bits", type=int, default=8)
    parser.add_argument("--pq-iterations", type=int, default=8)
    parser.add_argument("--opq-iterations", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--max-ram-bytes", type=int, default=0)
    return parser.parse_args()


def apply_thread_settings(threads: int) -> None:
    if threads <= 0:
        return
    text = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = text
    os.environ["OMP_NUM_THREADS"] = text
    os.environ["MKL_NUM_THREADS"] = text
    os.environ["BLIS_NUM_THREADS"] = text
    os.environ["RAYON_NUM_THREADS"] = text
    faiss.omp_set_num_threads(threads)


def prepare_scratch_dir(output_json: Path) -> Path:
    scratch_dir = output_json.parent / "_scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(scratch_dir)
    os.environ.setdefault("TMPDIR", str(scratch_dir))
    return scratch_dir


def load_matrix(args: argparse.Namespace) -> tuple[str, str, np.ndarray]:
    if args.dataset_kind == "ann":
        dataset = load_ann_dataset(args.dataset_path)
        matrix = normalize_if_angular(dataset.train, dataset.metric)
        if args.max_rows > 0:
            matrix = np.ascontiguousarray(matrix[: args.max_rows], dtype=np.float32)
        return dataset.name, dataset.metric, matrix

    vectors, _labels, metadata = open_synthetic_vectors(args.dataset_path)
    rows = metadata["rows"] if args.max_rows <= 0 else min(metadata["rows"], args.max_rows)
    return str(args.dataset_path.name), "squared_l2", vectors[:rows]


def mean_cosine_similarity(reference: np.ndarray, reconstructed: np.ndarray) -> float:
    left = np.asarray(reference, dtype=np.float32)
    right = np.asarray(reconstructed, dtype=np.float32)
    left /= np.maximum(np.linalg.norm(left, axis=1, keepdims=True), 1e-12)
    right /= np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-12)
    return float(np.mean(np.sum(left * right, axis=1)))


def clostera_variant(
    *,
    data: np.ndarray,
    train: np.ndarray,
    sample_vectors: np.ndarray,
    args: argparse.Namespace,
    opq_iterations: int,
    scratch_dir: Path,
) -> dict[str, Any]:
    encoder = clostera.PQEncoder(
        num_subquantizers=args.num_subquantizers,
        codebook_size=1 << args.codebook_bits,
        iterations=args.pq_iterations,
        opq_iterations=opq_iterations,
        seed=args.seed,
    )
    _, fit_seconds, fit_peak = timed_call(encoder.fit, train, max_ram_bytes=args.max_ram_bytes or None)

    temp_codes = Path(tempfile.mkstemp(prefix="clostera-codec-", suffix=".uint8", dir=scratch_dir)[1])
    try:
        codes, encode_seconds, encode_peak = timed_call(
            encoder.transform,
            data,
            batch_size=args.batch_rows,
            output_path=temp_codes,
            max_ram_bytes=args.max_ram_bytes or None,
        )
        del codes
        sample_codes = encoder.transform(sample_vectors, batch_size=min(args.batch_rows, len(sample_vectors)))
        reconstructed = np.asarray(encoder.inverse_transform(sample_codes), dtype=np.float32)
    finally:
        if temp_codes.exists():
            temp_codes.unlink()

    return {
        "pq_fit_seconds": fit_seconds,
        "encode_seconds": encode_seconds,
        "fit_peak_rss_bytes": fit_peak,
        "encode_peak_rss_bytes": encode_peak,
        "reconstruction_mse_sample": mean_squared_error(sample_vectors, reconstructed),
        "cosine_similarity_sample": mean_cosine_similarity(sample_vectors, reconstructed),
        "encode_vectors_per_second": float(len(data) / encode_seconds),
    }


def faiss_encode_chunks(
    matrix: np.ndarray,
    *,
    pq: faiss.ProductQuantizer,
    opq: faiss.OPQMatrix | None,
    batch_rows: int,
    scratch_dir: Path,
) -> tuple[float, int]:
    code_size = pq.code_size
    temp_codes = Path(tempfile.mkstemp(prefix="faiss-codec-", suffix=".uint8", dir=scratch_dir)[1])
    codes = np.memmap(temp_codes, mode="w+", dtype=np.uint8, shape=(len(matrix), code_size))
    try:
        def encode_all() -> np.memmap:
            for start, end in chunk_ranges(len(matrix), batch_rows):
                batch = np.ascontiguousarray(matrix[start:end], dtype=np.float32)
                if opq is not None:
                    batch = opq.apply_py(batch)
                codes[start:end] = pq.compute_codes(batch)
            codes.flush()
            return codes

        _codes, encode_seconds, encode_peak = timed_call(encode_all)
    finally:
        del codes
        if temp_codes.exists():
            temp_codes.unlink()
    return encode_seconds, encode_peak


def faiss_variant(
    *,
    data: np.ndarray,
    train: np.ndarray,
    sample_vectors: np.ndarray,
    args: argparse.Namespace,
    opq_iterations: int,
    scratch_dir: Path,
) -> dict[str, Any]:
    opq: faiss.OPQMatrix | None = None
    train_for_pq = train
    fit_peak = 0

    if opq_iterations > 0:
        opq = faiss.OPQMatrix(train.shape[1], args.num_subquantizers)
        opq.niter = opq_iterations
        opq.niter_pq = args.pq_iterations
        opq.verbose = False
        _, opq_seconds, opq_peak = timed_call(opq.train, train)
        train_for_pq = opq.apply_py(train)
        fit_peak = max(fit_peak, opq_peak)
    else:
        opq_seconds = 0.0

    pq = faiss.ProductQuantizer(train.shape[1], args.num_subquantizers, args.codebook_bits)
    _, pq_seconds, pq_peak = timed_call(pq.train, train_for_pq)
    fit_peak = max(fit_peak, pq_peak)

    encode_seconds, encode_peak = faiss_encode_chunks(
        data,
        pq=pq,
        opq=opq,
        batch_rows=args.batch_rows,
        scratch_dir=scratch_dir,
    )

    sample_input = sample_vectors
    if opq is not None:
        sample_input = opq.apply_py(sample_vectors)
    sample_codes = pq.compute_codes(sample_input)
    reconstructed = pq.decode(sample_codes)
    if opq is not None:
        reconstructed = opq.reverse_transform(reconstructed)

    return {
        "pq_fit_seconds": opq_seconds + pq_seconds,
        "encode_seconds": encode_seconds,
        "fit_peak_rss_bytes": fit_peak,
        "encode_peak_rss_bytes": encode_peak,
        "reconstruction_mse_sample": mean_squared_error(sample_vectors, reconstructed),
        "cosine_similarity_sample": mean_cosine_similarity(sample_vectors, reconstructed),
        "encode_vectors_per_second": float(len(data) / encode_seconds),
    }


def main() -> None:
    args = parse_args()
    apply_thread_settings(args.threads)
    scratch_dir = prepare_scratch_dir(args.output_json)

    dataset_name, metric, data = load_matrix(args)
    train = evenly_spaced_rows(data, args.train_rows)
    sample_vectors = np.ascontiguousarray(data[evenly_spaced_indices(len(data), args.sample_rows)], dtype=np.float32)

    variants = {
        "clostera-fastest": clostera_variant(
            data=data,
            train=train,
            sample_vectors=sample_vectors,
            args=args,
            opq_iterations=0,
            scratch_dir=scratch_dir,
        ),
        "clostera-quality": clostera_variant(
            data=data,
            train=train,
            sample_vectors=sample_vectors,
            args=args,
            opq_iterations=args.opq_iterations,
            scratch_dir=scratch_dir,
        ),
        "faiss-fastest": faiss_variant(
            data=data,
            train=train,
            sample_vectors=sample_vectors,
            args=args,
            opq_iterations=0,
            scratch_dir=scratch_dir,
        ),
        "faiss-quality": faiss_variant(
            data=data,
            train=train,
            sample_vectors=sample_vectors,
            args=args,
            opq_iterations=args.opq_iterations,
            scratch_dir=scratch_dir,
        ),
    }

    payload = {
        "dataset_name": dataset_name,
        "dataset_kind": args.dataset_kind,
        "metric": metric,
        "rows": int(len(data)),
        "dim": int(data.shape[1]),
        "train_rows": int(len(train)),
        "sample_rows": int(len(sample_vectors)),
        "num_subquantizers": args.num_subquantizers,
        "codebook_bits": args.codebook_bits,
        "pq_iterations": args.pq_iterations,
        "opq_iterations": args.opq_iterations,
        "threads": args.threads,
        "max_ram_bytes": args.max_ram_bytes or None,
        "variants": variants,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
