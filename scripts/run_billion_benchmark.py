#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np

from benchmark_faiss_head_to_head import (
    clostera_runner,
    faiss_float_runner,
    faiss_pq_runner,
    sample_indices,
)
from hardening_utils import (
    build_bigann_float32_cache,
    collect_hardware_profile,
    ensure_parent,
    library_versions,
    load_json_or_yaml,
    run_with_warmup,
    sample_bigann_rows,
    set_thread_environment,
)


BIGANN_BASE_URL = "ftp://ftp.irisa.fr/local/texmex/corpus/bigann_base.bvecs.gz"
BIGANN_LEARN_URL = "ftp://ftp.irisa.fr/local/texmex/corpus/bigann_learn.bvecs.gz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the clostera billion-scale benchmark on SIFT1B.")
    parser.add_argument("--dataset", choices=["sift1b"], default="sift1b")
    parser.add_argument("--download-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--hardware-profile", type=Path)
    parser.add_argument("--backends", type=str, default="faiss,clostera-fastest,clostera-quality")
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--timed-runs", type=int, default=3)
    parser.add_argument("--rows", type=int, default=1_000_000_000)
    parser.add_argument("--sample-rows", type=int, default=1_000_000)
    parser.add_argument("--train-rows", type=int, default=262_144)
    parser.add_argument("--batch-rows", type=int, default=262_144)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--num-subquantizers", type=int, default=16)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--pq-iterations", type=int, default=8)
    parser.add_argument("--cluster-iterations", type=int, default=20)
    parser.add_argument("--opq-iterations", type=int, default=3)
    return parser.parse_args()


def download_file(url: str, path: Path) -> None:
    ensure_parent(path)
    print(json.dumps({"stage": "download", "url": url, "path": str(path)}), flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "clostera-hardening/1.0"})
    with urllib.request.urlopen(request) as response, path.open("wb") as output:
        shutil.copyfileobj(response, output, 1 << 20)


def gunzip_file(path: Path, output_path: Path) -> None:
    ensure_parent(output_path)
    print(json.dumps({"stage": "decompress", "path": str(path), "output": str(output_path)}), flush=True)
    pigz = shutil.which("pigz")
    if pigz is not None:
        with output_path.open("wb") as target:
            subprocess.run([pigz, "-d", "-c", str(path)], check=True, stdout=target)
        return
    with gzip.open(path, "rb") as source, output_path.open("wb") as target:
        shutil.copyfileobj(source, target, 1 << 20)


def ensure_sift1b(download_dir: Path) -> tuple[Path, Path]:
    download_dir.mkdir(parents=True, exist_ok=True)
    base_gz = download_dir / "bigann_base.bvecs.gz"
    learn_gz = download_dir / "bigann_learn.bvecs.gz"
    base = download_dir / "bigann_base.bvecs"
    learn = download_dir / "bigann_learn.bvecs"
    if not base.exists():
        if not base_gz.exists():
            download_file(BIGANN_BASE_URL, base_gz)
        gunzip_file(base_gz, base)
    if not learn.exists():
        if not learn_gz.exists():
            download_file(BIGANN_LEARN_URL, learn_gz)
        gunzip_file(learn_gz, learn)
    return base, learn


def ensure_float32_cache(base_bvecs: Path, output_path: Path, rows: int) -> np.memmap:
    if not output_path.exists():
        print(
            json.dumps(
                {
                    "stage": "build-float32-cache",
                    "base_bvecs": str(base_bvecs),
                    "output_path": str(output_path),
                    "rows": int(rows),
                }
            ),
            flush=True,
        )
        build_bigann_float32_cache(base_bvecs, output_path, rows=rows)
    return np.memmap(output_path, mode="r", dtype=np.float32, shape=(rows, 128))


def main() -> None:
    args = parse_args()
    threads = set_thread_environment(args.threads)
    hardware = (
        load_json_or_yaml(args.hardware_profile)
        if args.hardware_profile is not None and args.hardware_profile.exists()
        else collect_hardware_profile(threads=threads, storage_path=args.download_dir)
    )
    base_bvecs, learn_bvecs = ensure_sift1b(args.download_dir)
    float32_cache = args.download_dir / f"sift1b_base_{args.rows}.f32"
    vectors = ensure_float32_cache(base_bvecs, float32_cache, args.rows)
    train = sample_bigann_rows(learn_bvecs, args.train_rows)
    holdout = sample_indices(len(vectors), args.sample_rows)
    scratch_dir = args.output_json.parent / "_scratch" / f"sift1b-{args.rows}"

    requested = [value.strip() for value in args.backends.split(",") if value.strip()]
    alias_map: dict[str, tuple[str, Callable[[], dict[str, object]]]] = {
        "faiss": (
            "faiss-opq-pq",
            faiss_pq_runner(
                method="faiss-opq-pq",
                vectors=vectors,
                sample_rows=holdout,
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
        ),
        "faiss-fastest": (
            "faiss-pq",
            faiss_pq_runner(
                method="faiss-pq",
                vectors=vectors,
                sample_rows=holdout,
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
        ),
        "faiss-quality": (
            "faiss-opq-pq",
            faiss_pq_runner(
                method="faiss-opq-pq",
                vectors=vectors,
                sample_rows=holdout,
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
        ),
        "faiss-kmeans": (
            "faiss-kmeans",
            faiss_float_runner(
                vectors=vectors,
                sample_rows=holdout,
                k=args.k,
                iterations=args.cluster_iterations,
                seed=args.seed,
                threads=args.threads,
            ),
        ),
        "clostera-fastest": (
            "clostera-fastest",
            clostera_runner(
                method="clostera-fastest",
                vectors=vectors,
                sample_rows=holdout,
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
        ),
        "clostera-quality": (
            "clostera-quality",
            clostera_runner(
                method="clostera-quality",
                vectors=vectors,
                sample_rows=holdout,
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
        ),
    }

    results: dict[str, object] = {}
    for name in requested:
        if name not in alias_map:
            raise ValueError(f"unsupported backend {name!r}")
        canonical_name, runner = alias_map[name]
        print(
            json.dumps(
                {
                    "dataset": args.dataset,
                    "rows": int(args.rows),
                    "stage": "start-backend",
                    "backend": canonical_name,
                }
            ),
            flush=True,
        )
        results[canonical_name] = run_with_warmup(
            runner,
            warmup_runs=args.warmup_runs,
            timed_runs=args.timed_runs,
        )
        print(
            json.dumps(
                {
                    "dataset": args.dataset,
                    "rows": int(args.rows),
                    "stage": "done-backend",
                    "backend": canonical_name,
                }
            ),
            flush=True,
        )

    payload = {
        "dataset": args.dataset,
        "rows": int(args.rows),
        "dim": 128,
        "k": int(args.k),
        "num_subquantizers": int(args.num_subquantizers),
        "codebook_size": int(args.codebook_size),
        "pq_iterations": int(args.pq_iterations),
        "cluster_iterations": int(args.cluster_iterations),
        "opq_iterations": int(args.opq_iterations),
        "hardware": hardware,
        "versions": library_versions(),
        "download_dir": str(args.download_dir),
        "base_bvecs": str(base_bvecs),
        "learn_bvecs": str(learn_bvecs),
        "float32_cache": str(float32_cache),
        "results": results,
    }
    ensure_parent(args.output_json)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"output_json": str(args.output_json), "backends": list(results)}, indent=2))


if __name__ == "__main__":
    main()
