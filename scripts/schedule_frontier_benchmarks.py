#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shlex
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_VARIANTS = [
    "fastest+speed-wins",
    "fastest+pq4",
    "fastest+pq4-fastscan",
    "quality+adc",
    "quality+adc+pq4",
    "quality+adc+pq4-fastscan",
    "quality+adc+nredo",
    "quality+hybrid-L2",
    "quality+hybrid-L4",
    "quality+hybrid-L4+pq4",
    "quality+hybrid-L4+pq4-fastscan",
    "quality+hybrid-L8",
    "quality+hybrid-L16",
]

CHUNK_VARIANTS = [
    "quality+adc+coreset",
    "quality+hybrid-exact",
    "quality+hybrid-exact+flash",
    "quality+hybrid-exact+pdx",
    "quality+hybrid-exact+pdx-prune",
    "quality+adc+pq4-fastscan-lut-cluster",
    "quality+hybrid-L4+pq4-fastscan-lut-cluster",
]

DEFAULT_DATASETS = ["fashion-mnist", "20newsgroups", "ag-news"]
DEFAULT_SIMD_MODES = ["auto", "avx2", "avx512"]

FUTURE_LANES = [
    {
        "name": "pdx-layout",
        "status": "benchmarkable-exact-refine",
        "reason": "PDX raw-vector blocks are available behind CLOSTERA_PDX_EXACT; lossless early-abandon pruning is benchmarkable with CLOSTERA_PDX_PRUNE.",
    },
    {
        "name": "flashassign-raw-lloyd",
        "status": "benchmarkable-exact-refine",
        "reason": "FlashAssign-style tiled exact assignment is available behind CLOSTERA_FLASH_EXACT for full exact hybrid assignment.",
    },
    {
        "name": "lightweight-coreset-training",
        "status": "benchmarkable-array-training",
        "reason": "Weighted PQ training and lightweight coreset array sampling are available through training_sample='lightweight_coreset'.",
    },
    {
        "name": "pq4-fastscan",
        "status": "benchmarkable",
        "reason": "Packed 4-bit blocked layout, quantized u8 lookup tables, and AVX2/AVX-512/NEON shuffle kernels are implemented behind CLOSTERA_PQ4_FASTSCAN.",
    },
    {
        "name": "pq4-fastscan+hybrid",
        "status": "codec-variant-benchmarkable",
        "reason": "Hybrid can benchmark PQ4 codebooks now; packed top-L shortlist kernels and exact-refine parity tests remain next.",
    },
    {
        "name": "avq-cosine",
        "status": "partially-implemented",
        "reason": "Python metric='cosine' normalizes vectors and Rust spherical dense-center updates are implemented; Tribase angle pruning remains planned.",
    },
    {
        "name": "soar-redundant-shortlist",
        "status": "planned",
        "reason": "Requires redundant representation generation and integration with hybrid top-L assignment.",
    },
    {
        "name": "rabitq-encoder",
        "status": "prototype-scaffold",
        "reason": "A native multi-bit RaBitQ-style prototype codec exists for 1/4/7-bit estimator experiments; not wired into defaults.",
    },
    {
        "name": "turboquant-encoder",
        "status": "planned",
        "reason": "Requires data-oblivious rotation/scalar quantizer implementation and ANN-to-clustering objective tests.",
    },
    {
        "name": "panorama-accretive-refinement",
        "status": "planned-tier-2",
        "reason": "Lossless dimension pruning becomes viable after PDX layout and Stiefel/Cayley rotation support.",
    },
    {
        "name": "codeq-streaming-drift",
        "status": "planned-tier-2",
        "reason": "Maintain per-cluster drift statistics and re-encode only affected clusters instead of rebuilding streaming indexes.",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate szymon3 frontier benchmark run plans.")
    parser.add_argument("--repo", type=Path, default=Path("/data/jack.dabrowski/clostera/repo"))
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/jack.dabrowski/clostera/datasets/labeled"))
    parser.add_argument("--results-root", type=Path, default=Path("/data/jack.dabrowski/clostera/results"))
    parser.add_argument("--logs-root", type=Path, default=Path("/data/jack.dabrowski/clostera/logs"))
    parser.add_argument("--tmp-root", type=Path, default=Path("/data/jack.dabrowski/clostera/tmp"))
    parser.add_argument("--venv", type=Path, default=Path("/data/jack.dabrowski/clostera/venv"))
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/schedules"))
    parser.add_argument("--label", type=str, default="")
    parser.add_argument("--datasets", type=str, default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--simd-modes", type=str, default=",".join(DEFAULT_SIMD_MODES))
    parser.add_argument("--variant-set", choices=["default", "chunks", "all"], default="default")
    parser.add_argument("--variants", type=str, default="")
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--taskset", type=str, default="0-127")
    parser.add_argument("--timed-runs", type=int, default=1)
    parser.add_argument("--warmup-runs", type=int, default=0)
    return parser.parse_args()


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def shell_join(parts: list[str | Path]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def command_for(args: argparse.Namespace, *, label: str, datasets: list[str], simd_mode: str, variants: list[str]) -> str:
    dataset_args: list[str | Path] = []
    for dataset in datasets:
        dataset_args.extend(["--dataset-dir", args.dataset_root / dataset])

    result_path = args.results_root / f"{label}-{simd_mode}.json"
    hardware_path = args.results_root / f"{label}-{simd_mode}.hardware.json"
    log_path = args.logs_root / f"{label}-{simd_mode}.log"

    env = [
        f"TMPDIR={args.tmp_root}",
        f"RAYON_NUM_THREADS={args.threads}",
        f"OPENBLAS_NUM_THREADS={args.threads}",
        f"GOTO_NUM_THREADS={args.threads}",
        f"OMP_NUM_THREADS={args.threads}",
        f"OMP_THREAD_LIMIT={args.threads}",
        "OMP_DYNAMIC=FALSE",
        f"MKL_NUM_THREADS={args.threads}",
        "MKL_DYNAMIC=FALSE",
        f"BLIS_NUM_THREADS={args.threads}",
        f"NUMEXPR_NUM_THREADS={args.threads}",
        f"VECLIB_MAXIMUM_THREADS={args.threads}",
        f"CLOSTERA_SIMD={simd_mode}",
        f"VIRTUAL_ENV={args.venv}",
        f"PATH={args.venv / 'bin'}:$HOME/.cargo/bin:$PATH",
    ]
    invocation = [
        "python",
        "scripts/benchmark_clostera_variants.py",
        *dataset_args,
        "--output-json",
        result_path,
        "--hardware-profile",
        hardware_path,
        "--threads",
        str(args.threads),
        "--warmup-runs",
        str(args.warmup_runs),
        "--timed-runs",
        str(args.timed_runs),
        "--simd-mode",
        simd_mode,
        "--variants",
        ",".join(variants),
    ]
    return (
        f"cd {shlex.quote(str(args.repo))} && "
        f"{' '.join(env)} taskset -c {shlex.quote(args.taskset)} "
        f"{shell_join(invocation)} > {shlex.quote(str(log_path))} 2>&1"
    )


def main() -> None:
    args = parse_args()
    datasets = split_csv(args.datasets)
    simd_modes = split_csv(args.simd_modes)
    if args.variants:
        variants = split_csv(args.variants)
    elif args.variant_set == "chunks":
        variants = CHUNK_VARIANTS
    elif args.variant_set == "all":
        variants = DEFAULT_VARIANTS + CHUNK_VARIANTS
    else:
        variants = DEFAULT_VARIANTS
    label = args.label or f"frontier-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

    jobs = [
        {
            "name": f"{label}-{simd_mode}",
            "simd_mode": simd_mode,
            "datasets": datasets,
            "variants": variants,
            "command": command_for(args, label=label, datasets=datasets, simd_mode=simd_mode, variants=variants),
        }
        for simd_mode in simd_modes
    ]
    schedule: dict[str, Any] = {
        "label": label,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": "szymon3",
        "threads": args.threads,
        "taskset": args.taskset,
        "repo": str(args.repo),
        "dataset_root": str(args.dataset_root),
        "results_root": str(args.results_root),
        "logs_root": str(args.logs_root),
        "implemented_jobs": jobs,
        "future_lanes": FUTURE_LANES,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / f"{label}.json"
    sh_path = args.output_dir / f"{label}.sh"
    json_path.write_text(json.dumps(schedule, indent=2) + "\n")
    sh_path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n\n"
        + "\n\n".join(job["command"] for job in jobs)
        + "\n"
    )
    sh_path.chmod(0o755)
    print(json.dumps({"schedule_json": str(json_path), "schedule_sh": str(sh_path)}, indent=2))


if __name__ == "__main__":
    main()
