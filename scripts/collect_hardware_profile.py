#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hardening_utils import collect_hardware_profile, ensure_parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect a HARDENING.md-compatible machine profile.")
    parser.add_argument("--output", type=Path, default=Path("machine.yaml"))
    parser.add_argument("--storage-path", type=Path, default=Path.cwd())
    parser.add_argument("--blas-threads", type=int, default=128)
    parser.add_argument("--omp-threads", type=int, default=128)
    parser.add_argument("--rayon-threads", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profile = collect_hardware_profile(
        threads={
            "blas": int(args.blas_threads),
            "omp": int(args.omp_threads),
            "rayon": int(args.rayon_threads),
        },
        storage_path=args.storage_path,
    )
    ensure_parent(args.output)
    # JSON is valid YAML, which keeps the dependency surface minimal.
    args.output.write_text(json.dumps(profile, indent=2) + "\n")
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
