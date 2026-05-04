#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shlex
import time
from pathlib import Path
from typing import Any


DEFAULT_REPO = Path("/data/jack.dabrowski/clostera/repo")
DEFAULT_SYNTHETIC_ROOT = Path("/home/jack.dabrowski/data/clostera/datasets/synthetic")
DEFAULT_RESULTS = Path("/data/jack.dabrowski/clostera/results")
DEFAULT_LOGS = Path("/data/jack.dabrowski/clostera/logs")
DEFAULT_TMP = Path("/data/jack.dabrowski/clostera/tmp")

DEFAULT_VARIANTS = ",".join(
    [
        "clostera-dense-exact",
        "clostera-dense-exact-random",
        "clostera-dense-exact-faisslike",
        "clostera-dense-exact-sharded",
        "clostera-dense-exact-row",
        "clostera-dense-exact-blas",
        "clostera-dense-exact-nredo",
        "clostera-dense-exact-bound",
        "clostera-default",
        "clostera-fastest",
        "fastest+pq4-fastscan",
        "quality+adc",
        "quality+adc+nredo",
        "quality+adc+pq4-fastscan",
        "quality+adc+pq4-fastscan-lut-cluster",
    ]
)

DEFAULT_FAISS = ",".join(
    [
        "faiss-pq8",
        "faiss-opq-pq8",
        "faiss-pq4",
        "faiss-opq-pq4",
        "faiss-kmeans",
    ]
)

DEFAULT_AUTO = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare, but do not launch, the large synthetic full-shard sweep.")
    parser.add_argument("--name", default=f"synthetic-large-scale-pareto-{time.strftime('%Y%m%d')}")
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--synthetic-root", type=Path, default=DEFAULT_SYNTHETIC_ROOT)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS)
    parser.add_argument("--tmp-dir", type=Path, default=DEFAULT_TMP)
    parser.add_argument("--schedule-dir", type=Path, default=Path("benchmarks/schedules"))
    parser.add_argument("--threads", type=int, default=64)
    parser.add_argument("--affinity", default="0-63")
    parser.add_argument("--metrics", default="sqeuclidean,cosine")
    parser.add_argument("--variants", default=DEFAULT_VARIANTS)
    parser.add_argument("--faiss-methods", default=DEFAULT_FAISS)
    parser.add_argument("--auto-codecs", default=DEFAULT_AUTO)
    parser.add_argument("--k-multipliers", nargs="+", default=["0.25", "0.5", "1.0", "2.0"])
    parser.add_argument("--max-k", type=int, default=4096)
    parser.add_argument("--batch-rows", type=int, default=262_144)
    parser.add_argument("--eval-batch-rows", type=int, default=65_536)
    parser.add_argument("--row-timeout-seconds", type=int, default=1800)
    parser.add_argument("--billion-row-timeout-seconds", type=int, default=0)
    parser.add_argument("--reconstruction-eval", choices=["none", "full"], default="full")
    parser.add_argument("--mode", choices=["full", "smoke"], default="full")
    parser.add_argument("--simd-mode", choices=["auto", "scalar", "avx2", "avx512", "neon"], default="auto")
    return parser.parse_args()


def shell_join(parts: list[str | Path]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def discover_inventory(root: Path) -> list[dict[str, Any]]:
    inventory: list[dict[str, Any]] = []
    if not root.exists():
        return inventory
    for metadata_path in sorted(root.glob("*/*/metadata.json")):
        dataset_dir = metadata_path.parent
        manifest_path = dataset_dir / "manifest.json"
        if not manifest_path.exists():
            continue
        metadata = json.loads(metadata_path.read_text())
        manifest = json.loads(manifest_path.read_text())
        family = metadata.get("family", {})
        inventory.append(
            {
                "dataset_dir": str(dataset_dir),
                "dataset": f"{dataset_dir.parent.name}/{dataset_dir.name}",
                "family": family.get("name") or dataset_dir.name,
                "rows": int(manifest["n_total"]),
                "dim": int(manifest["dim"]),
                "true_k": int(family.get("n_components") or 0),
                "shards": len(manifest.get("shards", [])),
                "description": family.get("description", ""),
            }
        )
    return inventory


def main() -> None:
    args = parse_args()
    output_json = args.results_dir / f"{args.name}.json"
    hardware_json = args.results_dir / f"{args.name}.hardware.json"
    log_path = args.logs_dir / f"{args.name}.log"
    status_path = args.logs_dir / f"{args.name}.status"
    scratch_dir = args.tmp_dir / args.name
    schedule_json = args.schedule_dir / f"{args.name}.json"
    schedule_sh = args.schedule_dir / f"{args.name}.sh"
    args.schedule_dir.mkdir(parents=True, exist_ok=True)

    command: list[str | Path] = [
        "taskset",
        "-c",
        args.affinity,
        "python",
        "scripts/benchmark_synthetic_large_scale_sweep.py",
        "--synthetic-root",
        args.synthetic_root,
        "--output-json",
        output_json,
        "--hardware-profile",
        hardware_json,
        "--scratch-dir",
        scratch_dir,
        "--threads",
        str(args.threads),
        "--metrics",
        args.metrics,
        "--variants",
        args.variants,
        "--faiss-methods",
        args.faiss_methods,
        "--auto-codecs",
        args.auto_codecs,
        "--k-multipliers",
        *args.k_multipliers,
        "--max-k",
        str(args.max_k),
        "--batch-rows",
        str(args.batch_rows),
        "--eval-batch-rows",
        str(args.eval_batch_rows),
        "--row-timeout-seconds",
        str(args.row_timeout_seconds),
        "--billion-row-timeout-seconds",
        str(args.billion_row_timeout_seconds),
        "--reconstruction-eval",
        args.reconstruction_eval,
        "--mode",
        args.mode,
        "--simd-mode",
        args.simd_mode,
    ]

    script = f"""#!/usr/bin/env bash
set -euo pipefail
cd {shlex.quote(str(args.repo))}
mkdir -p {shlex.quote(str(args.results_dir))} {shlex.quote(str(args.logs_dir))} {shlex.quote(str(scratch_dir))}
if [ -f '/data/jack.dabrowski/clostera/venv/bin/activate' ]; then
  source '/data/jack.dabrowski/clostera/venv/bin/activate'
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
export OMP_PROC_BIND=spread
export OMP_PLACES=cores
export MKL_NUM_THREADS={args.threads}
export MKL_DYNAMIC=FALSE
export BLIS_NUM_THREADS={args.threads}
export NUMEXPR_NUM_THREADS={args.threads}
export VECLIB_MAXIMUM_THREADS={args.threads}
export CLOSTERA_SIMD={shlex.quote(args.simd_mode)}
export CLOSTERA_CPU_AFFINITY={shlex.quote(args.affinity)}
echo "started {args.name} $(date --iso-8601=seconds) on $(hostname)" > {shlex.quote(str(log_path))}
echo "running started_at=$(date --iso-8601=seconds) host=$(hostname) pid=$$" > {shlex.quote(str(status_path))}
set +e
{shell_join(command)} >> {shlex.quote(str(log_path))} 2>&1
rc=$?
set -e
echo "$rc" > {shlex.quote(str(status_path))}
echo "finished {args.name} rc=$rc $(date --iso-8601=seconds)" >> {shlex.quote(str(log_path))}
exit "$rc"
"""
    schedule_sh.write_text(script)
    schedule_sh.chmod(0o755)

    schedule = {
        "name": args.name,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "repo": str(args.repo),
        "synthetic_root": str(args.synthetic_root),
        "output_json": str(output_json),
        "hardware_json": str(hardware_json),
        "log_path": str(log_path),
        "status_path": str(status_path),
        "scratch_dir": str(scratch_dir),
        "threads": int(args.threads),
        "affinity": args.affinity,
        "metrics": args.metrics.split(","),
        "variants": args.variants.split(","),
        "faiss_methods": args.faiss_methods.split(","),
        "auto_codecs": args.auto_codecs.split(","),
        "k_multipliers": [float(value) for value in args.k_multipliers],
        "max_k": int(args.max_k),
        "row_timeout_seconds": int(args.row_timeout_seconds),
        "billion_row_timeout_seconds": int(args.billion_row_timeout_seconds),
        "reconstruction_eval": args.reconstruction_eval,
        "mode": args.mode,
        "inventory": discover_inventory(args.synthetic_root),
        "launch_script": str(schedule_sh),
        "command": [str(part) for part in command],
        "launch_note": "Prepared only. Do not launch until the current real-world sweep finishes.",
    }
    schedule_json.write_text(json.dumps(schedule, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"schedule_json": str(schedule_json), "schedule_sh": str(schedule_sh), "datasets": len(schedule["inventory"])}, indent=2))


if __name__ == "__main__":
    main()
