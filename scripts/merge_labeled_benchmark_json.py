#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge labeled benchmark JSON fragments for one dataset.")
    parser.add_argument("--core-json", type=Path, required=True)
    parser.add_argument("--extra-json", type=Path, action="append", default=[])
    parser.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args()


def load_payload(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> None:
    args = parse_args()
    core = load_payload(args.core_json)
    merged_dataset = core["datasets"][0]
    for extra_path in args.extra_json:
        extra = load_payload(extra_path)
        extra_dataset = extra["datasets"][0]
        if extra_dataset["dataset"] != merged_dataset["dataset"]:
            raise ValueError(
                f"dataset mismatch: {extra_dataset['dataset']!r} != {merged_dataset['dataset']!r}"
            )
        merged_dataset["benchmarks"].update(extra_dataset["benchmarks"])
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(core, indent=2) + "\n")
    print(args.output_json)


if __name__ == "__main__":
    main()
