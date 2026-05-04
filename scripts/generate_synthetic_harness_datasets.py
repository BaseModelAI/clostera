#!/usr/bin/env python3
"""Generate large labelled synthetic clustering datasets with cluster_harness.

The upstream harness CLI intentionally keeps a small surface and does not expose
``n_components``.  This wrapper defines the Clostera benchmark matrix where
N/K/dim are explicit, then calls the harness programmatic API so the resulting
datasets are resumable raw-f32 shard directories with labels.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


GiB = 1024**3


@dataclass(frozen=True)
class SyntheticJob:
    dataset_id: str
    family: str
    n_total: int
    k: int
    dim: int
    metric_focus: str
    params: dict[str, Any] = field(default_factory=dict)
    notes: str = ""


DEFAULT_JOBS: tuple[SyntheticJob, ...] = (
    SyntheticJob(
        dataset_id="n100m_k64_d256_swiss_roll_lifted",
        family="swiss_roll_lifted",
        n_total=100_000_000,
        k=64,
        dim=256,
        metric_focus="l2",
        notes="Non-convex manifold clusters; low K, large N.",
    ),
    SyntheticJob(
        dataset_id="n100m_k256_d512_iso_gaussian_zipf",
        family="iso_gaussian_zipf",
        n_total=100_000_000,
        k=256,
        dim=512,
        metric_focus="l2",
        notes="Imbalanced Gaussian baseline for PQ/sample-size tuning.",
    ),
    SyntheticJob(
        dataset_id="n100m_k256_d1024_mixed_curse",
        family="mixed_curse",
        n_total=100_000_000,
        k=256,
        dim=1024,
        metric_focus="l2",
        notes="High-dimensional heavy-tail, imbalance, anisotropy, noise, contamination.",
    ),
    SyntheticJob(
        dataset_id="n100m_k2048_d1024_iso_gaussian_balanced",
        family="iso_gaussian_balanced",
        n_total=100_000_000,
        k=2048,
        dim=1024,
        metric_focus="l2",
        notes="High-K high-dimensional exact-vs-PQ stress case.",
    ),
    SyntheticJob(
        dataset_id="n250m_k512_d512_noise_dim_dilution",
        family="noise_dim_dilution",
        n_total=250_000_000,
        k=512,
        dim=512,
        metric_focus="l2",
        params={"signal_dim": 64, "noise_std": 1.0, "separation": 4.0},
        notes="Large N/K with many irrelevant dimensions.",
    ),
    SyntheticJob(
        dataset_id="n250m_k1024_d256_anisotropic_powerlaw",
        family="anisotropic_powerlaw",
        n_total=250_000_000,
        k=1024,
        dim=256,
        metric_focus="l2",
        params={"intrinsic_dim": 16, "decay": 1.0, "mean_radius": 8.0},
        notes="High-K anisotropic clusters at moderate dimension.",
    ),
    SyntheticJob(
        dataset_id="n500m_k256_d256_vmf_balanced",
        family="vmf_balanced",
        n_total=500_000_000,
        k=256,
        dim=256,
        metric_focus="cosine",
        params={"kappa": 200.0},
        notes="Large cosine-friendly vMF mixture.",
    ),
    SyntheticJob(
        dataset_id="n500m_k512_d512_magnitude_confound",
        family="magnitude_confound",
        n_total=500_000_000,
        k=512,
        dim=512,
        metric_focus="cosine_and_l2",
        params={"n_directions": 64, "kappa": 400.0, "log_radii_lo": 0.0, "log_radii_hi": 3.0},
        notes="Direction/magnitude entanglement; adversarial for cosine-only assumptions.",
    ),
    SyntheticJob(
        dataset_id="n1b_k256_d256_iso_gaussian_balanced",
        family="iso_gaussian_balanced",
        n_total=1_000_000_000,
        k=256,
        dim=256,
        metric_focus="l2",
        notes="1B-vector baseline for single-machine scaling limits.",
    ),
    SyntheticJob(
        dataset_id="n1b_k1024_d256_hub_inducing",
        family="hub_inducing",
        n_total=1_000_000_000,
        k=1024,
        dim=256,
        metric_focus="l2",
        params={"shared_strength": 4.0, "sigma": 1.0},
        notes="1B-vector high-K hubness stress case.",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness-root", type=Path, required=True, help="Directory containing the harness package")
    parser.add_argument("--output", type=Path, required=True, help="Synthetic dataset root")
    parser.add_argument("--workers", type=int, default=8, help="Process workers per dataset")
    parser.add_argument("--seed", type=int, default=0xC1057E, help="Master seed")
    parser.add_argument("--sample-size", type=int, default=100_000)
    parser.add_argument(
        "--target-shard-gib",
        type=float,
        default=1.0,
        help="Approximate uncompressed vector bytes per shard before labels",
    )
    parser.add_argument("--only", nargs="*", default=None, help="Dataset ids or family names to generate")
    parser.add_argument("--max-jobs", type=int, default=None)
    parser.add_argument("--no-sample", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_harness(harness_root: Path) -> tuple[Any, Any, dict[str, Any]]:
    root = harness_root.resolve()
    if (root / "harness").is_dir():
        sys.path.insert(0, str(root))
    elif (root / "cluster_harness" / "harness").is_dir():
        sys.path.insert(0, str(root / "cluster_harness"))
    else:
        raise SystemExit(f"cannot find harness package under {root}")

    from harness import GenerationConfig, generate  # type: ignore
    from harness.families import DEFAULT_SPECS  # type: ignore

    return GenerationConfig, generate, DEFAULT_SPECS


def shard_size_for_dim(dim: int, target_gib: float) -> int:
    target_bytes = max(0.125, float(target_gib)) * GiB
    rows = int(target_bytes // (int(dim) * 4))
    return max(100_000, min(2_500_000, rows))


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
    os.replace(tmp, path)


def read_manifest(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text())
    return {
        "schema_version": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "generator": "cluster_harness",
        "jobs": {},
    }


def select_jobs(only: list[str] | None, max_jobs: int | None) -> list[SyntheticJob]:
    jobs = list(DEFAULT_JOBS)
    if only:
        wanted = set(only)
        jobs = [job for job in jobs if job.dataset_id in wanted or job.family in wanted]
    if max_jobs is not None:
        jobs = jobs[: int(max_jobs)]
    return jobs


def main() -> int:
    args = parse_args()
    GenerationConfig, generate, default_specs = load_harness(args.harness_root)
    jobs = select_jobs(args.only, args.max_jobs)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "synthetic_generation_manifest.json"
    manifest = read_manifest(manifest_path)

    for index, job in enumerate(jobs, start=1):
        if job.family not in default_specs:
            raise SystemExit(f"unknown harness family {job.family!r}")

        shard_size = shard_size_for_dim(job.dim, args.target_shard_gib)
        dataset_parent = args.output / job.dataset_id
        dataset_path = dataset_parent / job.family
        spec = default_specs[job.family].with_overrides(
            dim=int(job.dim),
            n_components=int(job.k),
            params={**default_specs[job.family].params, **job.params},
        )
        job_payload = {
            **asdict(job),
            "index": index,
            "status": "planned" if args.dry_run else "running",
            "output_dir": str(dataset_path),
            "harness_output_parent": str(dataset_parent),
            "shard_size": int(shard_size),
            "sample_size": 0 if args.no_sample else int(args.sample_size),
            "workers": int(args.workers),
            "target_shard_gib": float(args.target_shard_gib),
            "estimated_vector_bytes": int(job.n_total) * int(job.dim) * 4,
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        manifest["jobs"][job.dataset_id] = job_payload
        atomic_write_json(manifest_path, manifest)

        print(
            json.dumps(
                {
                    "stage": "planned" if args.dry_run else "start",
                    "job": job.dataset_id,
                    "family": job.family,
                    "n_total": job.n_total,
                    "k": job.k,
                    "dim": job.dim,
                    "shard_size": shard_size,
                    "output": str(dataset_path),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if args.dry_run:
            continue

        cfg = GenerationConfig(
            family=spec,
            n_total=int(job.n_total),
            output_dir=str(dataset_parent),
            shard_size=int(shard_size),
            master_seed=int(args.seed),
            write_sample=not args.no_sample,
            sample_size=int(args.sample_size),
        )
        started = time.time()
        try:
            report = generate(cfg, n_workers=int(args.workers), progress=True)
        except BaseException as exc:
            manifest["jobs"][job.dataset_id].update(
                {
                    "status": "failed",
                    "error": repr(exc),
                    "elapsed_seconds": time.time() - started,
                    "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
            )
            atomic_write_json(manifest_path, manifest)
            raise

        manifest["jobs"][job.dataset_id].update(
            {
                "status": "completed",
                "elapsed_seconds": float(report.seconds),
                "n_shards": int(report.n_shards),
                "skipped_shards": int(report.skipped_shards),
                "report": asdict(report),
                "family_spec": json.loads(spec.to_json()),
                "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        )
        atomic_write_json(manifest_path, manifest)
        print(
            json.dumps(
                {
                    "stage": "done",
                    "job": job.dataset_id,
                    "seconds": report.seconds,
                    "shards": report.n_shards,
                    "skipped": report.skipped_shards,
                },
                sort_keys=True,
            ),
            flush=True,
        )

    manifest["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_write_json(manifest_path, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
