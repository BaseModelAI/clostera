#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_LABELED = [
    "fashion-mnist",
    "20newsgroups",
    "ag-news",
    "dbpedia-14",
    "cifar100",
]

DEFAULT_ANN = [
    "sift-128-euclidean.hdf5",
    "glove-100-angular.hdf5",
    "gist-960-euclidean.hdf5",
]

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the overnight grand Clostera/FAISS clustering sweep schedule.")
    parser.add_argument("--label", type=str, required=True)
    parser.add_argument("--result-label", type=str)
    parser.add_argument("--runner-script", type=str, default="scripts/benchmark_grand_clustering_sweep.py")
    parser.add_argument("--repo-root", type=Path, default=Path("/data/jack.dabrowski/clostera/repo"))
    parser.add_argument("--base-root", type=Path, default=Path("/data/jack.dabrowski/clostera"))
    parser.add_argument("--threads", type=int, default=64)
    parser.add_argument("--taskset", type=str, default="0-63")
    parser.add_argument("--simd-mode", choices=["auto", "scalar", "avx2", "avx512", "neon"], default="auto")
    parser.add_argument("--train-rows", type=int, default=131_072)
    parser.add_argument("--sample-rows", type=int, default=32_768)
    parser.add_argument("--auto-k-sample-rows", type=int, default=32_768)
    parser.add_argument("--batch-rows", type=int, default=262_144)
    parser.add_argument("--pq-iterations", type=int, default=8)
    parser.add_argument("--cluster-iterations", type=int, default=20)
    parser.add_argument("--opq-iterations", type=int, default=3)
    parser.add_argument("--run-timeout-seconds", type=int, default=600)
    parser.add_argument("--warmup-runs", type=int, default=0)
    parser.add_argument("--timed-runs", type=int, default=1)
    parser.add_argument("--metrics", type=str, default="sqeuclidean,cosine")
    parser.add_argument("--ann-k-grid", type=str, default="32,64,128,256,512")
    parser.add_argument("--max-ann-exact-k", type=int, default=128)
    parser.add_argument("--max-large-exact-k", type=int, default=64)
    parser.add_argument("--large-exact-row-threshold", type=int, default=500_000)
    parser.add_argument("--large-exact-dim-threshold", type=int, default=512)
    parser.add_argument("--k-multipliers", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0])
    parser.add_argument("--variants", type=str, default=",".join(DEFAULT_CLOSTERA_VARIANTS))
    parser.add_argument("--faiss-methods", type=str, default=",".join(DEFAULT_FAISS_METHODS))
    parser.add_argument("--auto-codecs", type=str, default=",".join(DEFAULT_AUTO_CODECS))
    parser.add_argument("--venv", type=Path, default=Path("/data/jack.dabrowski/clostera/venv"))
    parser.add_argument("--current-label", type=str, default="frontier-five-datasets-20260426")
    parser.add_argument("--code-tarball", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/schedules"))
    return parser.parse_args()


def shell_quote(value: object) -> str:
    text = str(value)
    return "'" + text.replace("'", "'\"'\"'") + "'"


def split_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def command_for(args: argparse.Namespace) -> str:
    datasets_root = args.base_root / "datasets"
    result_root = args.base_root / "results"
    logs_root = args.base_root / "logs"
    tmp_root = args.base_root / "tmp"
    result_label = args.result_label or args.label
    labeled_dirs = [datasets_root / "labeled" / name for name in DEFAULT_LABELED]
    ann_paths = [datasets_root / "ann" / name for name in DEFAULT_ANN]

    cmd: list[str] = [
        "taskset",
        "-c",
        args.taskset,
        "python",
        args.runner_script,
    ]
    for path in labeled_dirs:
        cmd.extend(["--labeled-dataset-dir", str(path)])
    for path in ann_paths:
        cmd.extend(["--ann-dataset-path", str(path)])
    cmd.extend(
        [
            "--output-json",
            str(result_root / f"{result_label}.json"),
            "--hardware-profile",
            str(result_root / f"{result_label}.hardware.json"),
            "--scratch-dir",
            str(tmp_root / args.label),
            "--threads",
            str(args.threads),
            "--sample-rows",
            str(args.sample_rows),
            "--train-rows",
            str(args.train_rows),
            "--auto-k-sample-rows",
            str(args.auto_k_sample_rows),
            "--batch-rows",
            str(args.batch_rows),
            "--pq-iterations",
            str(args.pq_iterations),
            "--cluster-iterations",
            str(args.cluster_iterations),
            "--opq-iterations",
            str(args.opq_iterations),
            "--run-timeout-seconds",
            str(args.run_timeout_seconds),
            "--warmup-runs",
            str(args.warmup_runs),
            "--timed-runs",
            str(args.timed_runs),
            "--metrics",
            args.metrics,
            "--simd-mode",
            args.simd_mode,
            "--ann-k-grid",
            args.ann_k_grid,
            "--max-ann-exact-k",
            str(args.max_ann_exact_k),
            "--max-large-exact-k",
            str(args.max_large_exact_k),
            "--large-exact-row-threshold",
            str(args.large_exact_row_threshold),
            "--large-exact-dim-threshold",
            str(args.large_exact_dim_threshold),
            "--k-multipliers",
            *[str(value) for value in args.k_multipliers],
            "--variants",
            args.variants,
            "--faiss-methods",
            args.faiss_methods,
            "--auto-codecs",
            args.auto_codecs,
        ]
    )
    return " ".join(shell_quote(part) for part in cmd)


def schedule_script(args: argparse.Namespace, command: str) -> str:
    logs_root = args.base_root / "logs"
    log_path = logs_root / f"{args.label}.log"
    status_path = logs_root / f"{args.label}.status"
    return f"""#!/usr/bin/env bash
set -euo pipefail
cd {shell_quote(args.repo_root)}
mkdir -p {shell_quote(args.base_root / "results")} {shell_quote(args.base_root / "logs")} {shell_quote(args.base_root / "tmp" / args.label)}
if [ -f {shell_quote(args.venv / "bin" / "activate")} ]; then
  source {shell_quote(args.venv / "bin" / "activate")}
fi
if [ -f "$HOME/.cargo/env" ]; then
  source "$HOME/.cargo/env"
fi
export RAYON_NUM_THREADS={args.threads}
export OPENBLAS_NUM_THREADS={args.threads}
export GOTO_NUM_THREADS={args.threads}
export OMP_NUM_THREADS={args.threads}
export OMP_THREAD_LIMIT={args.threads}
export OMP_DYNAMIC=FALSE
export MKL_NUM_THREADS={args.threads}
export MKL_DYNAMIC=FALSE
export BLIS_NUM_THREADS={args.threads}
export NUMEXPR_NUM_THREADS={args.threads}
export VECLIB_MAXIMUM_THREADS={args.threads}
export OMP_PROC_BIND=spread
export OMP_PLACES=cores
export CLOSTERA_SIMD={shell_quote(args.simd_mode)}
export CLOSTERA_CPU_AFFINITY={shell_quote(args.taskset)}
echo "started {args.label} $(date --iso-8601=seconds) on $(hostname)" > {shell_quote(log_path)}
set +e
{command} >> {shell_quote(log_path)} 2>&1
rc=$?
set -e
echo "$rc" > {shell_quote(status_path)}
echo "finished {args.label} rc=$rc $(date --iso-8601=seconds)" >> {shell_quote(log_path)}
exit "$rc"
"""


def chain_script(args: argparse.Namespace) -> str:
    logs_root = args.base_root / "logs"
    current_status = logs_root / f"{args.current_label}.driver.status"
    current_pid_file = logs_root / f"{args.current_label}.driver.pid"
    status_path = logs_root / f"{args.label}.chain.status"
    log_path = logs_root / f"{args.label}.chain.log"
    code_tarball = args.code_tarball or args.base_root / "tmp" / f"{args.label}.code.tgz"
    schedule_path = args.repo_root / "benchmarks" / "schedules" / f"{args.label}.sh"
    return f"""#!/usr/bin/env bash
set -euo pipefail
mkdir -p {shell_quote(logs_root)}
echo "chain-start {args.label} $(date --iso-8601=seconds) on $(hostname)" > {shell_quote(log_path)}
if [ -f {shell_quote(current_pid_file)} ]; then
  current_pid="$(cat {shell_quote(current_pid_file)} || true)"
  if [ -n "$current_pid" ] && ps -p "$current_pid" >/dev/null 2>&1; then
    echo "waiting for {args.current_label} pid=$current_pid" >> {shell_quote(log_path)}
    while ps -p "$current_pid" >/dev/null 2>&1; do
      sleep 60
    done
  fi
fi
if [ -f {shell_quote(current_status)} ]; then
  echo "previous-status $(cat {shell_quote(current_status)})" >> {shell_quote(log_path)}
fi
echo "extracting {code_tarball}" >> {shell_quote(log_path)}
tar -xzf {shell_quote(code_tarball)} -C {shell_quote(args.repo_root)}
cd {shell_quote(args.repo_root)}
if [ -f {shell_quote(args.venv / "bin" / "activate")} ]; then
  source {shell_quote(args.venv / "bin" / "activate")}
fi
if [ -f "$HOME/.cargo/env" ]; then
  source "$HOME/.cargo/env"
fi
echo "building clostera release extension" >> {shell_quote(log_path)}
if command -v maturin >/dev/null 2>&1; then
  maturin develop --release --quiet >> {shell_quote(log_path)} 2>&1
else
  python -m maturin develop --release --quiet >> {shell_quote(log_path)} 2>&1
fi
echo "launching {schedule_path}" >> {shell_quote(log_path)}
set +e
bash {shell_quote(schedule_path)} >> {shell_quote(log_path)} 2>&1
rc=$?
set -e
echo "$rc" > {shell_quote(status_path)}
echo "chain-finished {args.label} rc=$rc $(date --iso-8601=seconds)" >> {shell_quote(log_path)}
exit "$rc"
"""


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    command = command_for(args)
    plan: dict[str, Any] = {
        "label": args.label,
        "result_label": args.result_label or args.label,
        "runner_script": args.runner_script,
        "repo_root": str(args.repo_root),
        "base_root": str(args.base_root),
        "threads": int(args.threads),
        "taskset": args.taskset,
        "simd_mode": args.simd_mode,
        "labeled_datasets": DEFAULT_LABELED,
        "ann_datasets": DEFAULT_ANN,
        "metrics": split_csv(args.metrics),
        "ann_k_grid": [int(value) for value in split_csv(args.ann_k_grid)],
        "max_ann_exact_k": int(args.max_ann_exact_k),
        "max_large_exact_k": int(args.max_large_exact_k),
        "large_exact_row_threshold": int(args.large_exact_row_threshold),
        "large_exact_dim_threshold": int(args.large_exact_dim_threshold),
        "run_timeout_seconds": int(args.run_timeout_seconds),
        "k_multipliers": [float(value) for value in args.k_multipliers],
        "variants": split_csv(args.variants),
        "faiss_methods": split_csv(args.faiss_methods),
        "auto_codecs": split_csv(args.auto_codecs),
        "command": command,
    }
    json_path = args.output_dir / f"{args.label}.json"
    script_path = args.output_dir / f"{args.label}.sh"
    chain_path = args.output_dir / f"{args.label}.chain.sh"
    json_path.write_text(json.dumps(plan, indent=2) + "\n")
    script_path.write_text(schedule_script(args, command))
    chain_path.write_text(chain_script(args))
    script_path.chmod(0o755)
    chain_path.chmod(0o755)
    print(json.dumps({"plan": str(json_path), "script": str(script_path), "chain_script": str(chain_path)}, indent=2))


if __name__ == "__main__":
    main()
