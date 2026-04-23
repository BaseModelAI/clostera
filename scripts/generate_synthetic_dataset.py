#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a deterministic clustered vector dataset.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--distribution", choices=["block_mixed", "gaussian_mixture", "anisotropic_gaussian", "student_t"], default="block_mixed")
    parser.add_argument("--rows", type=int, default=10_000_000)
    parser.add_argument("--dim", type=int, default=2048)
    parser.add_argument("--clusters", type=int, default=64)
    parser.add_argument("--chunk-rows", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--noise", type=float, default=0.18)
    parser.add_argument("--active-block-ratio", type=float, default=0.125)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--anisotropy", type=float, default=2.5)
    parser.add_argument("--degrees-of-freedom", type=float, default=3.0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def fwht_inplace(matrix: np.ndarray) -> None:
    width = matrix.shape[1]
    scale = np.float32(math.sqrt(0.5))
    h = 1
    while h < width:
        reshaped = matrix.reshape(-1, width // (2 * h), 2, h)
        left = reshaped[:, :, 0, :].copy()
        right = reshaped[:, :, 1, :].copy()
        reshaped[:, :, 0, :] = (left + right) * scale
        reshaped[:, :, 1, :] = (left - right) * scale
        h *= 2


def row_cluster_ids(start: int, stop: int, clusters: int, seed: int) -> np.ndarray:
    row_ids = np.arange(start, stop, dtype=np.uint64)
    scrambled = row_ids * np.uint64(6364136223846793005) + np.uint64(seed)
    return np.asarray(scrambled % np.uint64(clusters), dtype=np.int32)


def dense_centers(clusters: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (4.0 * rng.normal(size=(clusters, dim))).astype(np.float32)


def generate_block_mixed_centers(
    *,
    clusters: int,
    dim: int,
    block_size: int,
    active_block_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if dim % block_size != 0:
        raise ValueError("dim must be divisible by block-size")
    if dim & (dim - 1):
        raise ValueError("dim must be a power of two for the fast Walsh-Hadamard mix")

    rng = np.random.default_rng(seed)
    num_blocks = dim // block_size
    active_blocks = max(2, int(round(num_blocks * active_block_ratio)))
    latent = np.zeros((clusters, dim), dtype=np.float32)

    for cluster in range(clusters):
        chosen = rng.choice(num_blocks, size=active_blocks, replace=False)
        for block in chosen:
            start = block * block_size
            stop = start + block_size
            amplitude = rng.uniform(1.5, 3.5)
            latent[cluster, start:stop] = amplitude * rng.normal(size=block_size).astype(np.float32)

    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=dim).astype(np.float32)
    permutation = rng.permutation(dim).astype(np.int32)
    mixed = latent.copy()
    mixed *= signs
    fwht_inplace(mixed)
    mixed = np.ascontiguousarray(mixed[:, permutation], dtype=np.float32)
    return latent, mixed, signs, permutation


def anisotropic_scales(clusters: int, dim: int, anisotropy: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed ^ 0x5EED5EED)
    log_scales = rng.normal(loc=0.0, scale=max(anisotropy, 1e-3), size=(clusters, dim)).astype(np.float32)
    scales = np.exp(log_scales)
    scales /= scales.mean(axis=1, keepdims=True)
    return np.ascontiguousarray(scales, dtype=np.float32)


def generate_distribution_state(args: argparse.Namespace) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    artifacts: dict[str, np.ndarray] = {}
    metadata: dict[str, Any] = {"distribution": args.distribution}

    if args.distribution == "block_mixed":
        latent, mixed, signs, permutation = generate_block_mixed_centers(
            clusters=args.clusters,
            dim=args.dim,
            block_size=args.block_size,
            active_block_ratio=args.active_block_ratio,
            seed=args.seed,
        )
        artifacts["latent_centers"] = latent
        artifacts["centers"] = mixed
        artifacts["mix_signs"] = signs
        artifacts["mix_perm"] = permutation
        metadata["active_block_ratio"] = args.active_block_ratio
        metadata["block_size"] = args.block_size
        return mixed, artifacts, metadata

    centers = dense_centers(args.clusters, args.dim, args.seed)
    artifacts["centers"] = centers

    if args.distribution == "anisotropic_gaussian":
        scales = anisotropic_scales(args.clusters, args.dim, args.anisotropy, args.seed)
        artifacts["cluster_scales"] = scales
        metadata["anisotropy"] = args.anisotropy
        return centers, artifacts, metadata

    if args.distribution == "student_t":
        metadata["degrees_of_freedom"] = args.degrees_of_freedom
        return centers, artifacts, metadata

    return centers, artifacts, metadata


def generate_chunk(
    args: argparse.Namespace,
    *,
    centers: np.ndarray,
    artifacts: dict[str, np.ndarray],
    cluster_ids: np.ndarray,
    chunk_rng: np.random.Generator,
) -> np.ndarray:
    chunk = centers[cluster_ids].copy()
    if args.distribution == "block_mixed":
        chunk += args.noise * chunk_rng.standard_normal(chunk.shape, dtype=np.float32)
        return chunk

    if args.distribution == "gaussian_mixture":
        chunk += args.noise * chunk_rng.standard_normal(chunk.shape, dtype=np.float32)
        return chunk

    if args.distribution == "anisotropic_gaussian":
        scales = artifacts["cluster_scales"][cluster_ids]
        chunk += args.noise * chunk_rng.standard_normal(chunk.shape, dtype=np.float32) * scales
        return chunk

    if args.distribution == "student_t":
        noise = chunk_rng.standard_t(args.degrees_of_freedom, size=chunk.shape).astype(np.float32, copy=False)
        chunk += args.noise * noise
        return chunk

    raise ValueError(f"unsupported distribution: {args.distribution}")


def write_artifacts(output_dir: Path, artifacts: dict[str, np.ndarray]) -> dict[str, str]:
    saved_paths: dict[str, str] = {}
    for name, array in artifacts.items():
        path = output_dir / f"{name}.npy"
        np.save(path, array)
        saved_paths[f"{name}_path"] = path.name
    return saved_paths


def write_dataset(args: argparse.Namespace) -> None:
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = output_dir / "metadata.json"
    vectors_path = output_dir / "vectors.f32"
    labels_path = output_dir / "labels.i32"

    if metadata_path.exists() and not args.force:
        raise FileExistsError(f"{metadata_path} already exists; pass --force to overwrite")

    centers, artifacts, metadata = generate_distribution_state(args)
    artifact_paths = write_artifacts(output_dir, artifacts)

    vectors = np.memmap(vectors_path, mode="w+", dtype=np.float32, shape=(args.rows, args.dim))
    labels = np.memmap(labels_path, mode="w+", dtype=np.int32, shape=(args.rows,))

    for start in range(0, args.rows, args.chunk_rows):
        stop = min(start + args.chunk_rows, args.rows)
        cluster_ids = row_cluster_ids(start, stop, args.clusters, args.seed)
        chunk_rng = np.random.default_rng(np.random.SeedSequence([args.seed, start, stop]))
        chunk = generate_chunk(
            args,
            centers=centers,
            artifacts=artifacts,
            cluster_ids=cluster_ids,
            chunk_rng=chunk_rng,
        )
        vectors[start:stop] = chunk
        labels[start:stop] = cluster_ids

        if start == 0 or stop == args.rows or start % max(args.chunk_rows * 64, 1) == 0:
            print(f"generated rows {start:,}..{stop:,} / {args.rows:,}", flush=True)

    vectors.flush()
    labels.flush()

    payload = {
        "rows": args.rows,
        "dim": args.dim,
        "clusters": args.clusters,
        "seed": args.seed,
        "noise": args.noise,
        "vectors_path": vectors_path.name,
        "labels_path": labels_path.name,
        **metadata,
        **artifact_paths,
    }
    metadata_path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


def main() -> None:
    write_dataset(parse_args())


if __name__ == "__main__":
    main()
