#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
VERSION_PATTERN = re.compile(r"\b\d+\.\d+\.\d+\b")

TARGETS = [
    REPO_ROOT / "Cargo.toml",
    REPO_ROOT / "pyproject.toml",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bump clostera version metadata, optionally commit, tag, and push a release."
    )
    parser.add_argument("version", help="SemVer version number, for example 1.2.3")
    parser.add_argument("--commit", action="store_true", help="Create a git commit for the version bump")
    parser.add_argument("--tag", action="store_true", help="Create an annotated git tag v<version>")
    parser.add_argument("--push", action="store_true", help="Push main and tags to the selected remote")
    parser.add_argument("--remote", default="origin", help="Git remote to push to when --push is set")
    return parser.parse_args()


def validate_version(version: str) -> None:
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise SystemExit(f"invalid version '{version}', expected SemVer like 1.2.3")


def run(*args: str) -> None:
    subprocess.run(args, cwd=REPO_ROOT, check=True)


def replace_version(path: Path, version: str) -> None:
    original = path.read_text()
    updated, count = VERSION_PATTERN.subn(version, original, count=1)
    if count != 1:
        raise SystemExit(f"could not update version in {path}")
    path.write_text(updated)


def main() -> None:
    args = parse_args()
    validate_version(args.version)

    for path in TARGETS:
        replace_version(path, args.version)

    # Refresh Cargo.lock so --locked release builds remain valid after the
    # package version changes in Cargo.toml.
    run("cargo", "metadata", "--format-version", "1", "--no-deps")

    if args.commit:
        run("git", "add", *(str(path.relative_to(REPO_ROOT)) for path in TARGETS))
        run("git", "add", "Cargo.lock")
        run("git", "commit", "-m", f"Release v{args.version}")

    if args.tag:
        run("git", "tag", "-a", f"v{args.version}", "-m", f"Release v{args.version}")

    if args.push:
        run("git", "push", args.remote, "main")
        run("git", "push", args.remote, "--tags")

    print(f"updated version metadata to {args.version}")


if __name__ == "__main__":
    main()
