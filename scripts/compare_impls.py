#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare the original implementation, clostera, and optional internal reference variants.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--baseline-python", type=Path)
    parser.add_argument("--original-python", type=Path, required=True)
    parser.add_argument("--enhanced-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--train-rows", type=int, default=65_536)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--metric-sample-rows", type=int, default=131_072)
    parser.add_argument("--num-subquantizers", type=int, default=64)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--pq-iterations", type=int, default=8)
    parser.add_argument("--cluster-k", type=int, default=64)
    parser.add_argument("--cluster-iterations", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--opq-iterations", type=int, default=4)
    parser.add_argument("--blas-threads", type=int, default=1)
    parser.add_argument("--omp-threads", type=int, default=1)
    parser.add_argument("--rayon-threads", type=int, default=0)
    parser.add_argument("--rotation-batch-mib", type=int, default=0)
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def run_one(
    python_executable: Path,
    implementation: str,
    args: argparse.Namespace,
    *,
    label: str,
    opq_iterations: int,
) -> dict:
    command = [
        str(python_executable),
        str(Path(__file__).with_name("run_impl_eval.py")),
        "--implementation",
        implementation,
        "--dataset-dir",
        str(args.dataset_dir),
        "--train-rows",
        str(args.train_rows),
        "--max-rows",
        str(args.max_rows),
        "--metric-sample-rows",
        str(args.metric_sample_rows),
        "--num-subquantizers",
        str(args.num_subquantizers),
        "--codebook-size",
        str(args.codebook_size),
        "--pq-iterations",
        str(args.pq_iterations),
        "--cluster-k",
        str(args.cluster_k),
        "--cluster-iterations",
        str(args.cluster_iterations),
        "--seed",
        str(args.seed),
        "--opq-iterations",
        str(opq_iterations),
        "--blas-threads",
        str(args.blas_threads),
        "--omp-threads",
        str(args.omp_threads),
        "--rayon-threads",
        str(args.rayon_threads),
        "--rotation-batch-mib",
        str(args.rotation_batch_mib),
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    print(completed.stdout, flush=True)
    result = json.loads(completed.stdout)
    result["variant"] = label
    return result


def main() -> None:
    args = parse_args()
    runs = [
        ("original", args.original_python, "original", 0),
        ("enhanced", args.enhanced_python, "enhanced_simd", 0),
        ("enhanced", args.enhanced_python, "enhanced_opq", args.opq_iterations),
    ]
    if args.baseline_python is not None:
        runs.insert(1, ("baseline", args.baseline_python, "baseline", 0))
    results = [
        run_one(python_executable, implementation, args, label=label, opq_iterations=opq_iterations)
        for implementation, python_executable, label, opq_iterations in runs
    ]

    summary = {"results": results}
    payload = json.dumps(summary, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
