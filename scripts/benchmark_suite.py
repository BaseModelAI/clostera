#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


SCENARIOS = [
    {
        "name": "gaussian_10m_256",
        "distribution": "gaussian_mixture",
        "rows": 10_000_000,
        "dim": 256,
        "clusters": 64,
        "noise": 0.16,
        "num_subquantizers": 16,
        "codebook_size": 64,
        "train_rows": 16_384,
        "metric_sample_rows": 16_384,
        "pq_iterations": 6,
        "cluster_iterations": 4,
        "opq_iterations": 3,
        "seed": 17,
    },
    {
        "name": "anisotropic_10m_256",
        "distribution": "anisotropic_gaussian",
        "rows": 10_000_000,
        "dim": 256,
        "clusters": 64,
        "noise": 0.14,
        "anisotropy": 1.1,
        "num_subquantizers": 16,
        "codebook_size": 64,
        "train_rows": 16_384,
        "metric_sample_rows": 16_384,
        "pq_iterations": 6,
        "cluster_iterations": 4,
        "opq_iterations": 3,
        "seed": 23,
    },
    {
        "name": "student_t_10m_256",
        "distribution": "student_t",
        "rows": 10_000_000,
        "dim": 256,
        "clusters": 64,
        "noise": 0.11,
        "degrees_of_freedom": 2.5,
        "num_subquantizers": 16,
        "codebook_size": 64,
        "train_rows": 16_384,
        "metric_sample_rows": 16_384,
        "pq_iterations": 6,
        "cluster_iterations": 4,
        "opq_iterations": 3,
        "seed": 29,
    },
    {
        "name": "block_mixed_10m_2048",
        "distribution": "block_mixed",
        "rows": 10_000_000,
        "dim": 2048,
        "clusters": 64,
        "noise": 0.18,
        "active_block_ratio": 0.125,
        "block_size": 32,
        "num_subquantizers": 64,
        "codebook_size": 64,
        "train_rows": 32_768,
        "metric_sample_rows": 32_768,
        "pq_iterations": 6,
        "cluster_iterations": 4,
        "opq_iterations": 3,
        "seed": 11,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate datasets and compare implementations across benchmark scenarios.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-python", type=Path)
    parser.add_argument("--original-python", type=Path, required=True)
    parser.add_argument("--enhanced-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--blas-threads", type=int, default=1)
    parser.add_argument("--omp-threads", type=int, default=1)
    parser.add_argument("--rayon-threads", type=int, default=24)
    parser.add_argument("--rotation-batch-mib", type=int, default=32)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def run(command: list[str], *, cwd: Path) -> None:
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def build_dataset_command(dataset_dir: Path, scenario: dict[str, object], *, force: bool) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).with_name("generate_synthetic_dataset.py")),
        "--output-dir",
        str(dataset_dir),
        "--distribution",
        str(scenario["distribution"]),
        "--rows",
        str(scenario["rows"]),
        "--dim",
        str(scenario["dim"]),
        "--clusters",
        str(scenario["clusters"]),
        "--seed",
        str(scenario["seed"]),
        "--noise",
        str(scenario["noise"]),
    ]
    if "active_block_ratio" in scenario:
        command.extend(["--active-block-ratio", str(scenario["active_block_ratio"])])
    if "block_size" in scenario:
        command.extend(["--block-size", str(scenario["block_size"])])
    if "anisotropy" in scenario:
        command.extend(["--anisotropy", str(scenario["anisotropy"])])
    if "degrees_of_freedom" in scenario:
        command.extend(["--degrees-of-freedom", str(scenario["degrees_of_freedom"])])
    if force:
        command.append("--force")
    return command


def build_compare_command(dataset_dir: Path, output_json: Path, args: argparse.Namespace, scenario: dict[str, object]) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).with_name("compare_impls.py")),
        "--dataset-dir",
        str(dataset_dir),
        "--original-python",
        str(args.original_python),
        "--enhanced-python",
        str(args.enhanced_python),
        "--train-rows",
        str(scenario["train_rows"]),
        "--metric-sample-rows",
        str(scenario["metric_sample_rows"]),
        "--num-subquantizers",
        str(scenario["num_subquantizers"]),
        "--codebook-size",
        str(scenario["codebook_size"]),
        "--pq-iterations",
        str(scenario["pq_iterations"]),
        "--cluster-k",
        str(scenario["clusters"]),
        "--cluster-iterations",
        str(scenario["cluster_iterations"]),
        "--opq-iterations",
        str(scenario["opq_iterations"]),
        "--seed",
        str(scenario["seed"]),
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
    if args.baseline_python is not None:
        command.extend(["--baseline-python", str(args.baseline_python)])
    return command


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    scenarios_payload: list[dict[str, object]] = []
    for scenario in SCENARIOS:
        dataset_dir = args.output_dir / scenario["name"]
        compare_json = dataset_dir / "compare.json"
        metadata_json = dataset_dir / "metadata.json"

        if args.force or not metadata_json.exists():
            run(build_dataset_command(dataset_dir, scenario, force=args.force), cwd=Path.cwd())

        if args.force or not compare_json.exists():
            run(build_compare_command(dataset_dir, compare_json, args, scenario), cwd=Path.cwd())

        scenarios_payload.append(
            {
                "scenario": scenario,
                "dataset_dir": str(dataset_dir),
                "metadata": json.loads(metadata_json.read_text()),
                "compare": json.loads(compare_json.read_text()),
            }
        )

    payload = {
        "thread_settings": {
            "blas_threads": args.blas_threads,
            "omp_threads": args.omp_threads,
            "rayon_threads": args.rayon_threads,
            "rotation_batch_mib": args.rotation_batch_mib,
        },
        "scenarios": scenarios_payload,
    }
    output_path = args.output_dir / "benchmark-suite.json"
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"output_json": str(output_path), "scenarios": len(scenarios_payload)}, indent=2))


if __name__ == "__main__":
    main()
