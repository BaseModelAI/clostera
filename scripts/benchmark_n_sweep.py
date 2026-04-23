#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


DEFAULT_N_VALUES = [50_000, 100_000, 200_000, 400_000, 800_000]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate one deterministic dataset and sweep runtime over multiple dataset sizes.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--baseline-python", type=Path)
    parser.add_argument("--original-python", type=Path, required=True)
    parser.add_argument("--enhanced-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--rows", type=int, default=800_000)
    parser.add_argument("--dim", type=int, default=2048)
    parser.add_argument("--dataset-clusters", type=int, default=64)
    parser.add_argument("--distribution", type=str, default="block_mixed")
    parser.add_argument("--noise", type=float, default=0.18)
    parser.add_argument("--active-block-ratio", type=float, default=0.125)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--train-rows", type=int, default=32_768)
    parser.add_argument("--num-subquantizers", type=int, default=64)
    parser.add_argument("--codebook-size", type=int, default=64)
    parser.add_argument("--pq-iterations", type=int, default=6)
    parser.add_argument("--cluster-k", type=int, default=64)
    parser.add_argument("--cluster-iterations", type=int, default=4)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--n-values", type=int, nargs="+", default=DEFAULT_N_VALUES)
    parser.add_argument("--warmup-rows", type=int, default=16_384)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--blas-threads", type=int, default=24)
    parser.add_argument("--omp-threads", type=int, default=24)
    parser.add_argument("--rayon-threads", type=int, default=24)
    parser.add_argument("--rotation-batch-mib", type=int, default=32)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def run(command: list[str], *, cwd: Path) -> str:
    print(" ".join(command), flush=True)
    completed = subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True)
    if completed.stderr:
        print(completed.stderr, file=sys.stderr, flush=True)
    return completed.stdout


def build_dataset_command(args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).with_name("generate_synthetic_dataset.py")),
        "--output-dir",
        str(args.dataset_dir),
        "--distribution",
        args.distribution,
        "--rows",
        str(args.rows),
        "--dim",
        str(args.dim),
        "--clusters",
        str(args.dataset_clusters),
        "--seed",
        str(args.seed),
        "--noise",
        str(args.noise),
        "--active-block-ratio",
        str(args.active_block_ratio),
        "--block-size",
        str(args.block_size),
    ]
    if args.force:
        command.append("--force")
    return command


def build_sweep_command(
    python_executable: Path,
    implementation: str,
    args: argparse.Namespace,
    *,
    output_json: Path,
) -> list[str]:
    return [
        str(python_executable),
        str(Path(__file__).with_name("run_n_sweep_impl.py")),
        "--implementation",
        implementation,
        "--dataset-dir",
        str(args.dataset_dir),
        "--train-rows",
        str(args.train_rows),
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
        "--n-values",
        ",".join(str(value) for value in args.n_values),
        "--warmup-rows",
        str(args.warmup_rows),
        "--repeats",
        str(args.repeats),
        "--blas-threads",
        str(args.blas_threads),
        "--omp-threads",
        str(args.omp_threads),
        "--rayon-threads",
        str(args.rayon_threads),
        "--rotation-batch-mib",
        str(args.rotation_batch_mib),
        "--output-json",
        str(output_json),
    ]


def main() -> None:
    args = parse_args()
    args.dataset_dir.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)

    if max(args.n_values) > args.rows:
        raise ValueError("max n-values entry must be <= rows")

    metadata_json = args.dataset_dir / "metadata.json"
    if args.force or not metadata_json.exists():
        run(build_dataset_command(args), cwd=Path.cwd())

    implementations = [
        ("original", args.original_python, "original"),
        ("enhanced", args.enhanced_python, "enhanced_simd"),
    ]
    if args.baseline_python is not None:
        implementations.insert(1, ("baseline", args.baseline_python, "baseline"))

    results = []
    for implementation, python_executable, variant in implementations:
        temp_output = args.dataset_dir / f"n-sweep-{variant}.json"
        stdout = run(
            build_sweep_command(
                python_executable,
                implementation,
                args,
                output_json=temp_output,
            ),
            cwd=Path.cwd(),
        )
        result = json.loads(stdout)
        result["variant"] = variant
        results.append(result)

    payload = {
        "dataset": {
            "distribution": args.distribution,
            "rows": args.rows,
            "dim": args.dim,
            "dataset_clusters": args.dataset_clusters,
            "noise": args.noise,
            "active_block_ratio": args.active_block_ratio,
            "block_size": args.block_size,
            "seed": args.seed,
            "train_rows": args.train_rows,
            "cluster_k": args.cluster_k,
        },
        "thread_settings": {
            "blas_threads": args.blas_threads,
            "omp_threads": args.omp_threads,
            "rayon_threads": args.rayon_threads,
            "rotation_batch_mib": args.rotation_batch_mib,
        },
        "n_values": args.n_values,
        "benchmark_method": {
            "warmup_rows": args.warmup_rows,
            "repeats": args.repeats,
            "summary": "median",
        },
        "results": results,
    }
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"output_json": str(args.output_json), "variants": len(results)}, indent=2))


if __name__ == "__main__":
    main()
