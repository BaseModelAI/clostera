#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import multiprocessing as mp
import os
import pickle
import queue
import site
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

for candidate in reversed(site.getsitepackages()):
    if candidate in sys.path:
        sys.path.remove(candidate)
    sys.path.insert(0, candidate)

import clostera
import numpy as np

from benchmark_clostera_variants import variant_config
from hardening_utils import collect_hardware_profile, library_versions, set_thread_environment, timed_call


DEFAULT_CLOSTERA_VARIANTS = [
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

DEFAULT_FAISS_METHODS = [
    "faiss-pq8",
    "faiss-opq-pq8",
    "faiss-pq4",
    "faiss-opq-pq4",
    "faiss-kmeans",
]

DEFAULT_AUTO_CODECS: list[str] = []

ENV_KEYS = [
    "CLOSTERA_PQ4_FASTSCAN",
    "CLOSTERA_PQ4_LUT_CALIBRATION",
    "CLOSTERA_FLASH_EXACT",
    "CLOSTERA_PDX_EXACT",
    "CLOSTERA_PDX_PRUNE",
    "CLOSTERA_DENSE_EARLY_ABANDON",
    "CLOSTERA_DENSE_ASSIGN",
    "CLOSTERA_DENSE_UPDATE",
]


class BenchmarkTimeoutError(RuntimeError):
    pass


class BenchmarkChildError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class SyntheticShard:
    vectors_path: str
    labels_path: str
    offset: int
    n_points: int
    shard_id: int


@dataclass(frozen=True, slots=True)
class SyntheticDataset:
    name: str
    family_name: str
    root: str
    rows: int
    dim: int
    true_k: int
    vectors_dtype: str
    labels_dtype: str
    shards: tuple[SyntheticShard, ...]
    metadata: dict[str, Any]
    manifest: dict[str, Any]
    mode: str = "full"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a full-shard synthetic Clostera/FAISS sweep. The sample/ folders "
            "are used only when --mode smoke is selected."
        )
    )
    parser.add_argument("--synthetic-root", type=Path, default=Path("/home/jack.dabrowski/data/clostera/datasets/synthetic"))
    parser.add_argument("--dataset-dir", type=Path, action="append", default=[])
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--hardware-profile", type=Path)
    parser.add_argument("--scratch-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--metrics", type=str, default="sqeuclidean,cosine")
    parser.add_argument("--variants", type=str, default=",".join(DEFAULT_CLOSTERA_VARIANTS))
    parser.add_argument("--faiss-methods", type=str, default=",".join(DEFAULT_FAISS_METHODS))
    parser.add_argument("--auto-codecs", type=str, default=",".join(DEFAULT_AUTO_CODECS))
    parser.add_argument("--k-multipliers", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
    parser.add_argument("--max-k", type=int, default=4096)
    parser.add_argument("--k", type=int, action="append", default=[])
    parser.add_argument("--batch-rows", type=int, default=262_144)
    parser.add_argument("--eval-batch-rows", type=int, default=65_536)
    parser.add_argument("--sample-rows", type=int, default=131_072)
    parser.add_argument("--num-subquantizers", type=int)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--pq-iterations", type=int, default=20)
    parser.add_argument("--cluster-iterations", type=int, default=20)
    parser.add_argument("--opq-iterations", type=int, default=3)
    parser.add_argument("--auto-k-sample-rows", type=int, default=65_536)
    parser.add_argument("--row-timeout-seconds", type=int, default=1800)
    parser.add_argument(
        "--billion-row-timeout-seconds",
        type=int,
        default=0,
        help="Override per-row timeout for datasets with at least 1B rows; 0 disables the override.",
    )
    parser.add_argument("--reconstruction-eval", choices=["none", "full"], default="full")
    parser.add_argument("--mode", choices=["full", "smoke", "list"], default="full")
    parser.add_argument("--smoke-max-datasets", type=int, default=2)
    parser.add_argument("--simd-mode", choices=["auto", "scalar", "avx2", "avx512", "neon"], default="auto")
    parser.add_argument("--reuse-codec-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--predictive-timeout-pruning", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cross-metric-timeout-pruning", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cross-variant-timeout-pruning", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dedupe-dense-reference-family", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--timeout-prune-safety-factor", type=float, default=1.12)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def split_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"Object of type {value.__class__.__name__} is not JSON serializable")


def log_event(**payload: Any) -> None:
    print(json.dumps(payload, sort_keys=True, default=json_default), flush=True)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=json_default) + "\n")
    tmp.replace(path)


def _parse_cpu_affinity(value: str | None) -> tuple[int, ...]:
    if not value:
        return ()
    cpus: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return tuple(sorted(cpus))


def _set_cpu_affinity(cpu_affinity: tuple[int, ...] | None) -> None:
    if cpu_affinity and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {int(cpu) for cpu in cpu_affinity})


def _timeout_worker(
    result_queue: Any,
    fn: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    cpu_affinity: tuple[int, ...] | None,
) -> None:
    try:
        _set_cpu_affinity(cpu_affinity)
        result_queue.put(("ok", fn(*args, **kwargs)))
    except BaseException as exc:  # noqa: BLE001 - benchmark failures must be serialized.
        result_queue.put(("error", type(exc).__name__, str(exc), traceback.format_exc(limit=30)))


def run_with_timeout(
    fn: Any,
    *args: Any,
    timeout_seconds: float,
    cpu_affinity: tuple[int, ...] | None = None,
    **kwargs: Any,
) -> Any:
    timeout_seconds = float(timeout_seconds)
    if timeout_seconds <= 0:
        _set_cpu_affinity(cpu_affinity)
        return fn(*args, **kwargs)
    context = mp.get_context("spawn")
    result_queue = context.Queue(maxsize=1)
    process = context.Process(target=_timeout_worker, args=(result_queue, fn, args, kwargs, cpu_affinity))
    _set_cpu_affinity(cpu_affinity)
    process.start()
    process.join(timeout_seconds)
    if process.is_alive():
        process.kill()
        process.join(10)
        if process.is_alive():
            process.terminate()
            process.join(10)
        raise BenchmarkTimeoutError(f"run exceeded {timeout_seconds:.3f} seconds")
    try:
        status = result_queue.get_nowait()
    except queue.Empty as exc:
        raise BenchmarkChildError(f"worker exited with code {process.exitcode} without a result") from exc
    if status[0] == "ok":
        return status[1]
    _, error_type, message, stack = status
    raise BenchmarkChildError(f"{error_type}: {message}\n{stack}")


def sanitize(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._=-" else "_" for ch in value)


def infer_num_subquantizers(dim: int) -> int:
    from clostera.api import _infer_num_subquantizers

    return int(_infer_num_subquantizers(int(dim)))


def clostera_default_train_rows(
    *,
    rows: int,
    dim: int,
    num_subquantizers: int,
    codebook_size: int,
    opq_iterations: int,
) -> int:
    from clostera.api import _adaptive_training_sample_rows

    return int(
        _adaptive_training_sample_rows(
            row_count=int(rows),
            dim=int(dim),
            num_subquantizers=int(num_subquantizers),
            codebook_size=int(codebook_size),
            opq_iterations=int(opq_iterations),
        )
    )


def faiss_default_train_rows(*, rows: int, codebook_size: int) -> int:
    # FAISS ClusteringParameters default max_points_per_centroid is 256.
    return min(int(rows), int(codebook_size) * 256)


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    np.maximum(norms, 1e-12, out=norms)
    return np.ascontiguousarray(matrix / norms, dtype=np.float32)


def open_vector_memmap(dataset: SyntheticDataset, shard: SyntheticShard) -> np.memmap:
    return np.memmap(
        Path(dataset.root) / shard.vectors_path,
        mode="r",
        dtype=np.float32,
        shape=(int(shard.n_points), int(dataset.dim)),
    )


def open_label_memmap(dataset: SyntheticDataset, shard: SyntheticShard) -> np.memmap:
    return np.memmap(
        Path(dataset.root) / shard.labels_path,
        mode="r",
        dtype=np.int32,
        shape=(int(shard.n_points),),
    )


def iter_vector_batches(
    dataset: SyntheticDataset,
    *,
    batch_rows: int,
    metric: str | None = None,
) -> Iterator[tuple[int, int, np.ndarray]]:
    for shard in dataset.shards:
        vectors = open_vector_memmap(dataset, shard)
        for local_start in range(0, int(shard.n_points), int(batch_rows)):
            local_end = min(local_start + int(batch_rows), int(shard.n_points))
            batch = np.ascontiguousarray(vectors[local_start:local_end], dtype=np.float32)
            if metric == "cosine":
                batch = normalize_rows(batch)
            global_start = int(shard.offset) + local_start
            yield global_start, global_start + (local_end - local_start), batch
        del vectors


def read_dataset(dataset_dir: Path, *, mode: str) -> SyntheticDataset:
    metadata_path = dataset_dir / "metadata.json"
    manifest_path = dataset_dir / "manifest.json"
    if not metadata_path.exists() or not manifest_path.exists():
        raise FileNotFoundError(f"{dataset_dir} does not contain metadata.json and manifest.json")
    metadata = json.loads(metadata_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    family = metadata.get("family", {})
    true_k = int(family.get("n_components") or metadata.get("true_k") or 0)
    if true_k <= 0:
        raise ValueError(f"{dataset_dir}: metadata does not expose family.n_components")
    rows = int(manifest["n_total"])
    dim = int(manifest["dim"])
    family_name = str(family.get("name") or dataset_dir.name)
    name = f"{dataset_dir.parent.name}/{dataset_dir.name}"
    shards: list[SyntheticShard] = []
    if mode == "smoke":
        sample_vectors = dataset_dir / "sample" / "vectors.f32"
        sample_labels = dataset_dir / "sample" / "labels.i32"
        if not sample_vectors.exists() or not sample_labels.exists():
            raise FileNotFoundError(f"{dataset_dir}: smoke mode requires sample/vectors.f32 and sample/labels.i32")
        sample_rows = sample_vectors.stat().st_size // (dim * np.dtype(np.float32).itemsize)
        rows = int(sample_rows)
        shards.append(
            SyntheticShard(
                vectors_path=str(sample_vectors.relative_to(dataset_dir)),
                labels_path=str(sample_labels.relative_to(dataset_dir)),
                offset=0,
                n_points=rows,
                shard_id=0,
            )
        )
        name = f"{name}:sample-smoke"
    else:
        for shard in manifest["shards"]:
            shards.append(
                SyntheticShard(
                    vectors_path=str(shard["vectors"]),
                    labels_path=str(shard["labels"]),
                    offset=int(shard["offset"]),
                    n_points=int(shard["n_points"]),
                    shard_id=int(shard.get("shard_id", len(shards))),
                )
            )
    return SyntheticDataset(
        name=name,
        family_name=family_name,
        root=str(dataset_dir),
        rows=rows,
        dim=dim,
        true_k=true_k,
        vectors_dtype=str(metadata.get("vectors_dtype", "float32")),
        labels_dtype=str(metadata.get("labels_dtype", "int32")),
        shards=tuple(shards),
        metadata=metadata,
        manifest=manifest,
        mode=mode,
    )


def discover_datasets(args: argparse.Namespace) -> list[SyntheticDataset]:
    if args.dataset_dir:
        dirs = args.dataset_dir
    else:
        dirs = sorted(path.parent for path in args.synthetic_root.glob("*/*/metadata.json"))
    mode = "smoke" if args.mode == "smoke" else "full"
    datasets = [read_dataset(path, mode=mode) for path in dirs]
    if args.mode == "smoke":
        datasets = datasets[: max(1, int(args.smoke_max_datasets))]
    return datasets


def k_grid(dataset: SyntheticDataset, args: argparse.Namespace) -> list[int]:
    values = {int(k) for k in args.k if int(k) > 1}
    if values:
        return sorted(value for value in values if value <= int(dataset.rows) and value <= int(args.max_k))
    values = {max(2, int(round(dataset.true_k * float(multiplier)))) for multiplier in args.k_multipliers}
    values.add(int(dataset.true_k))
    values = {value for value in values if value <= int(dataset.rows) and value <= int(args.max_k)}
    return sorted(values)


def global_sample_indices(row_count: int, count: int, *, seed: int) -> np.ndarray:
    count = min(int(count), int(row_count))
    if count <= 0:
        raise ValueError("sample count must be positive")
    if count == int(row_count):
        return np.arange(int(row_count), dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(int(row_count), size=count, replace=False)).astype(np.int64, copy=False)


def gather_rows(dataset: SyntheticDataset, indices: np.ndarray, *, metric: str | None = None) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    out = np.empty((len(indices), int(dataset.dim)), dtype=np.float32)
    cursor = 0
    for shard in dataset.shards:
        start = int(shard.offset)
        stop = start + int(shard.n_points)
        left = int(np.searchsorted(indices, start, side="left"))
        right = int(np.searchsorted(indices, stop, side="left"))
        if left == right:
            continue
        local = indices[left:right] - start
        vectors = open_vector_memmap(dataset, shard)
        rows = np.ascontiguousarray(vectors[local], dtype=np.float32)
        if metric == "cosine":
            rows = normalize_rows(rows)
        out[cursor : cursor + len(rows)] = rows
        cursor += len(rows)
        del vectors
    if cursor != len(indices):
        raise ValueError(f"only gathered {cursor} of {len(indices)} requested rows")
    return out


def training_sample_cache_dir(
    base: Path,
    dataset: SyntheticDataset,
    *,
    owner: str,
    scope: str,
    metric: str,
    sample_metric: str,
    seed: int,
    train_rows: int,
) -> Path:
    key = "|".join(
        [
            str(owner),
            str(scope),
            str(metric),
            str(sample_metric),
            f"seed={int(seed)}",
            f"rows={int(train_rows)}",
            f"dim={int(dataset.dim)}",
        ]
    )
    return base / sanitize(dataset.name) / sanitize(key)


def training_sample_cache_is_valid(metadata_path: Path) -> bool:
    if not metadata_path.exists():
        return False
    try:
        metadata = json.loads(metadata_path.read_text())
    except Exception:
        return False
    sample_path = Path(str(metadata.get("sample_path", "")))
    if not sample_path.exists():
        return False
    shape = metadata.get("sample_shape")
    if not isinstance(shape, list) or len(shape) != 2:
        return False
    expected = int(shape[0]) * int(shape[1]) * np.dtype(np.float32).itemsize
    return sample_path.stat().st_size == expected


def open_training_sample(cache: dict[str, Any]) -> np.memmap:
    return np.memmap(
        Path(cache["sample_path"]),
        mode="r",
        dtype=np.float32,
        shape=tuple(int(value) for value in cache["sample_shape"]),
    )


def build_training_sample_cache(
    *,
    dataset: SyntheticDataset,
    owner: str,
    scope: str,
    metric: str,
    sample_metric: str | None,
    train_rows: int,
    seed: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    effective_sample_metric = "raw" if sample_metric is None else str(sample_metric)
    cache_dir = training_sample_cache_dir(
        args.scratch_dir / "training-sample-cache",
        dataset,
        owner=owner,
        scope=scope,
        metric=metric,
        sample_metric=effective_sample_metric,
        seed=int(seed),
        train_rows=int(train_rows),
    )
    metadata_path = cache_dir / "metadata.json"
    sample_path = cache_dir / "sample.f32"
    if args.reuse_codec_cache and training_sample_cache_is_valid(metadata_path):
        metadata = json.loads(metadata_path.read_text())
        metadata["cache_reused_from_disk"] = True
        return metadata

    cache_dir.mkdir(parents=True, exist_ok=True)
    indices = global_sample_indices(dataset.rows, int(train_rows), seed=int(seed))

    def gather_and_store() -> None:
        sample = gather_rows(dataset, indices, metric=sample_metric)
        memmap = np.memmap(sample_path, mode="w+", dtype=np.float32, shape=sample.shape)
        memmap[:] = sample
        memmap.flush()
        del memmap
        del sample

    _, sample_gather_seconds, peak_rss = timed_call(gather_and_store)
    metadata = {
        "cache_schema_version": 2,
        "backend": str(owner),
        "scope": str(scope),
        "dataset": dataset.name,
        "metric": str(metric),
        "sample_metric": effective_sample_metric,
        "seed": int(seed),
        "train_rows": int(train_rows),
        "sample_path": str(sample_path),
        "sample_shape": [int(train_rows), int(dataset.dim)],
        "sample_gather_seconds": float(sample_gather_seconds),
        "reusable_seconds": float(sample_gather_seconds),
        "peak_rss_bytes": int(peak_rss),
        "cache_reused_from_disk": False,
    }
    write_json(metadata_path, metadata)
    return metadata


def variant_settings(name: str, *, opq_iterations: int) -> dict[str, Any]:
    if name == "clostera-default":
        return {
            "opq_iterations": int(opq_iterations),
            "quality_mode": "auto",
            "top_l": 4,
            "nredo": 1,
            "training_sample": "random",
        }
    if name == "clostera-auto-default":
        raise ValueError("clostera-auto-default is disabled because auto-K is disabled")
    if name == "clostera-auto-pq4-fastscan":
        raise ValueError("clostera-auto-pq4-fastscan is disabled because auto-K is disabled")
    config = dict(variant_config(name))
    if config.get("opq_iterations") is None:
        config["opq_iterations"] = int(opq_iterations)
    config.setdefault("top_l", 1)
    config.setdefault("nredo", 1)
    config.setdefault("training_sample", "random")
    return config


def variant_codec_settings(
    config: dict[str, Any],
    *,
    dim: int,
    base_num_subquantizers: int,
    base_codebook_size: int,
) -> tuple[int, int]:
    codebook_size = int(config.get("codebook_size", base_codebook_size))
    factor = int(config.get("num_subquantizers_factor", 1))
    requested = int(base_num_subquantizers) * max(1, factor)
    if int(dim) % requested == 0:
        return requested, codebook_size
    return int(base_num_subquantizers), codebook_size


def clostera_codec_key(
    *,
    variant: str,
    metric: str,
    dim: int,
    base_num_subquantizers: int,
    base_codebook_size: int,
    opq_iterations: int,
) -> tuple[Any, ...]:
    config = variant_settings(variant, opq_iterations=opq_iterations)
    resolved_m, resolved_codebook = variant_codec_settings(
        config,
        dim=dim,
        base_num_subquantizers=base_num_subquantizers,
        base_codebook_size=base_codebook_size,
    )
    return (
        "clostera",
        metric,
        int(resolved_m),
        int(resolved_codebook),
        int(config.get("opq_iterations", 0)),
        str(config.get("training_sample", "random")),
        bool(config.get("pq4_fastscan", False)),
        str(config.get("pq4_lut_calibration", "global")),
    )


def clostera_codec_train_rows(*, dataset: SyntheticDataset, codec_key: tuple[Any, ...]) -> int:
    _, _, resolved_m, resolved_codebook, resolved_opq, *_rest = codec_key
    return clostera_default_train_rows(
        rows=dataset.rows,
        dim=dataset.dim,
        num_subquantizers=int(resolved_m),
        codebook_size=int(resolved_codebook),
        opq_iterations=int(resolved_opq),
    )


def faiss_method_settings(method: str, *, dim: int, base_num_subquantizers: int) -> tuple[int, int, bool]:
    bits = 4 if method.endswith("pq4") else 8
    codebook_size = 1 << bits
    requested_m = int(base_num_subquantizers)
    if bits == 4 and dim % (requested_m * 2) == 0:
        requested_m *= 2
    return requested_m, codebook_size, bool(method.startswith("faiss-opq"))


def faiss_codec_key(method: str, *, metric: str, dim: int, base_num_subquantizers: int) -> tuple[Any, ...]:
    resolved_m, codebook_size, opq = faiss_method_settings(method, dim=dim, base_num_subquantizers=base_num_subquantizers)
    return ("faiss", method, metric, int(resolved_m), int(codebook_size), bool(opq))


def faiss_codec_train_rows(*, dataset: SyntheticDataset, codec_key: tuple[Any, ...]) -> int:
    _, _, _, _resolved_m, resolved_codebook, _opq = codec_key
    return faiss_default_train_rows(rows=dataset.rows, codebook_size=int(resolved_codebook))


@contextlib.contextmanager
def clostera_environment(config: dict[str, Any]) -> Iterator[None]:
    previous = {key: os.environ.get(key) for key in ENV_KEYS}
    try:
        if config.get("pq4_fastscan"):
            os.environ["CLOSTERA_PQ4_FASTSCAN"] = "1"
        else:
            os.environ.pop("CLOSTERA_PQ4_FASTSCAN", None)
        os.environ["CLOSTERA_PQ4_LUT_CALIBRATION"] = str(config.get("pq4_lut_calibration", "global"))
        for env_key, config_key in (
            ("CLOSTERA_FLASH_EXACT", "flash_exact"),
            ("CLOSTERA_PDX_EXACT", "pdx_exact"),
            ("CLOSTERA_PDX_PRUNE", "pdx_prune"),
            ("CLOSTERA_DENSE_EARLY_ABANDON", "dense_early_abandon"),
            ("CLOSTERA_DENSE_ASSIGN", "dense_assign"),
            ("CLOSTERA_DENSE_UPDATE", "dense_update"),
        ):
            if config.get(config_key):
                if env_key.startswith("CLOSTERA_DENSE_"):
                    os.environ[env_key] = str(config[config_key])
                else:
                    os.environ[env_key] = "1"
            else:
                os.environ.pop(env_key, None)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def codec_cache_dir(base: Path, dataset: SyntheticDataset, metric: str, codec_key: tuple[Any, ...]) -> Path:
    return base / sanitize(dataset.name) / sanitize(metric) / sanitize("|".join(str(part) for part in codec_key))


def open_code_memmap(cache: dict[str, Any], *, mode: str = "r") -> np.memmap:
    return np.memmap(
        Path(cache["codes_path"]),
        mode=mode,
        dtype=np.uint8,
        shape=tuple(int(value) for value in cache["codes_shape"]),
    )


def cache_is_valid(metadata_path: Path) -> bool:
    if not metadata_path.exists():
        return False
    try:
        metadata = json.loads(metadata_path.read_text())
    except Exception:
        return False
    if "sample_gather_seconds" not in metadata or "fit_encode_core_seconds" not in metadata:
        return False
    codes_path = Path(metadata["codes_path"])
    if not codes_path.exists():
        return False
    expected = int(np.prod(metadata["codes_shape"])) * np.dtype(np.uint8).itemsize
    return codes_path.stat().st_size == expected


def build_clostera_codec_cache(
    *,
    dataset: SyntheticDataset,
    metric: str,
    codec_key: tuple[Any, ...],
    config: dict[str, Any],
    sample_cache: dict[str, Any],
    args: argparse.Namespace,
    base_num_subquantizers: int,
) -> dict[str, Any]:
    cache_dir = codec_cache_dir(args.scratch_dir / "codec-cache", dataset, metric, codec_key)
    metadata_path = cache_dir / "metadata.json"
    encoder_path = cache_dir / "encoder.pkl"
    if args.reuse_codec_cache and cache_is_valid(metadata_path) and encoder_path.exists():
        metadata = json.loads(metadata_path.read_text())
        metadata["cache_reused_from_disk"] = True
        metadata["sample_gather_seconds"] = float(sample_cache.get("sample_gather_seconds", sample_cache.get("reusable_seconds", 0.0)))
        metadata["training_sample_cache_reused"] = bool(sample_cache.get("cache_reused_from_disk", False))
        metadata["training_sample_cache_id"] = str(sample_cache.get("scope", "pq-codec"))
        metadata["training_sample_path"] = str(sample_cache.get("sample_path", ""))
        metadata["fit_encode_seconds"] = float(metadata["sample_gather_seconds"]) + float(metadata["fit_encode_core_seconds"])
        metadata["reusable_seconds"] = float(metadata["fit_encode_seconds"])
        metadata["peak_rss_bytes"] = int(max(int(metadata.get("peak_rss_bytes", 0)), int(sample_cache.get("peak_rss_bytes", 0))))
        return metadata

    cache_dir.mkdir(parents=True, exist_ok=True)
    _, _, resolved_m, resolved_codebook, resolved_opq, training_sample, _, _ = codec_key
    train_rows = int(sample_cache["train_rows"])
    train = open_training_sample(sample_cache)
    sample_gather_seconds = float(sample_cache.get("sample_gather_seconds", sample_cache.get("reusable_seconds", 0.0)))
    sample_gather_peak = int(sample_cache.get("peak_rss_bytes", 0))
    codes_path = cache_dir / "codes.uint8"

    def fit_encode() -> tuple[clostera.PQEncoder, np.memmap]:
        with clostera_environment(config):
            encoder = clostera.PQEncoder(
                num_subquantizers=int(resolved_m),
                codebook_size=int(resolved_codebook),
                iterations=int(args.pq_iterations),
                seed=int(args.seed),
                opq_iterations=int(resolved_opq),
                metric=metric,
                training_sample=str(training_sample),
            )
            encoder.fit(train)
            codes = np.memmap(codes_path, mode="w+", dtype=np.uint8, shape=(dataset.rows, int(resolved_m)))
            for start, end, batch in iter_vector_batches(dataset, batch_rows=args.batch_rows, metric=None):
                codes[start:end] = encoder.transform(batch, batch_size=min(args.batch_rows, len(batch)))
                if end % (args.batch_rows * 8) == 0:
                    codes.flush()
            codes.flush()
            return encoder, codes

    (encoder, codes), fit_encode_core_seconds, peak_rss = timed_call(fit_encode)
    total_seconds = float(sample_gather_seconds + fit_encode_core_seconds)
    with encoder_path.open("wb") as handle:
        pickle.dump(encoder, handle, protocol=pickle.HIGHEST_PROTOCOL)
    metadata = {
        "cache_schema_version": 2,
        "backend": "clostera",
        "dataset": dataset.name,
        "metric": metric,
        "codec_key": list(codec_key),
        "codes_path": str(codes_path),
        "codes_shape": [int(dataset.rows), int(resolved_m)],
        "encoder_path": str(encoder_path),
        "num_subquantizers": int(resolved_m),
        "codebook_size": int(resolved_codebook),
        "opq_iterations": int(resolved_opq),
        "training_sample": str(training_sample),
        "train_rows": int(train_rows),
        "sample_gather_seconds": float(sample_gather_seconds),
        "training_sample_cache_reused": bool(sample_cache.get("cache_reused_from_disk", False)),
        "training_sample_cache_id": str(sample_cache.get("scope", "pq-codec")),
        "training_sample_path": str(sample_cache.get("sample_path", "")),
        "fit_encode_core_seconds": float(fit_encode_core_seconds),
        "fit_encode_seconds": float(total_seconds),
        "reusable_seconds": float(total_seconds),
        "peak_rss_bytes": int(max(int(sample_gather_peak), int(peak_rss))),
        "pq_iterations": int(args.pq_iterations),
        "cache_reused_from_disk": False,
    }
    del codes
    del train
    gc.collect()
    write_json(metadata_path, metadata)
    return metadata


def faiss_module(threads: int):
    import faiss

    faiss.omp_set_num_threads(int(threads))
    return faiss


def build_faiss_codec(faiss: Any, *, method: str, dim: int, num_subquantizers: int, codebook_size: int) -> Any:
    bits = int(round(math.log2(int(codebook_size))))
    if method.startswith("faiss-opq"):
        opq = faiss.OPQMatrix(int(dim), int(num_subquantizers))
        return faiss.IndexPreTransform(opq, faiss.IndexPQ(int(dim), int(num_subquantizers), bits))
    return faiss.IndexPQ(int(dim), int(num_subquantizers), bits)


def build_faiss_codec_cache(
    *,
    dataset: SyntheticDataset,
    metric: str,
    method: str,
    codec_key: tuple[Any, ...],
    sample_cache: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    cache_dir = codec_cache_dir(args.scratch_dir / "codec-cache", dataset, metric, codec_key)
    metadata_path = cache_dir / "metadata.json"
    codec_path = cache_dir / "codec.faiss"
    if args.reuse_codec_cache and cache_is_valid(metadata_path) and codec_path.exists():
        metadata = json.loads(metadata_path.read_text())
        metadata["cache_reused_from_disk"] = True
        metadata["sample_gather_seconds"] = float(sample_cache.get("sample_gather_seconds", sample_cache.get("reusable_seconds", 0.0)))
        metadata["training_sample_cache_reused"] = bool(sample_cache.get("cache_reused_from_disk", False))
        metadata["training_sample_cache_id"] = str(sample_cache.get("scope", "pq-codec"))
        metadata["training_sample_path"] = str(sample_cache.get("sample_path", ""))
        metadata["fit_encode_seconds"] = float(metadata["sample_gather_seconds"]) + float(metadata["fit_encode_core_seconds"])
        metadata["reusable_seconds"] = float(metadata["fit_encode_seconds"])
        metadata["peak_rss_bytes"] = int(max(int(metadata.get("peak_rss_bytes", 0)), int(sample_cache.get("peak_rss_bytes", 0))))
        return metadata

    cache_dir.mkdir(parents=True, exist_ok=True)
    _, _, _, resolved_m, resolved_codebook, _ = codec_key
    train_rows = int(sample_cache["train_rows"])
    train = open_training_sample(sample_cache)
    sample_gather_seconds = float(sample_cache.get("sample_gather_seconds", sample_cache.get("reusable_seconds", 0.0)))
    sample_gather_peak = int(sample_cache.get("peak_rss_bytes", 0))
    codes_path = cache_dir / "codes.uint8"

    def fit_encode() -> tuple[Any, np.memmap, str]:
        faiss = faiss_module(args.threads)
        codec = build_faiss_codec(
            faiss,
            method=method,
            dim=dataset.dim,
            num_subquantizers=int(resolved_m),
            codebook_size=int(resolved_codebook),
        )
        codec.train(np.ascontiguousarray(train, dtype=np.float32))
        faiss.write_index(codec, str(codec_path))
        code_size = int(codec.sa_code_size())
        codes = np.memmap(codes_path, mode="w+", dtype=np.uint8, shape=(dataset.rows, code_size))
        for start, end, batch in iter_vector_batches(dataset, batch_rows=args.batch_rows, metric=metric):
            codes[start:end] = codec.sa_encode(batch)
            if end % (args.batch_rows * 8) == 0:
                codes.flush()
        codes.flush()
        return codec, codes, faiss.get_compile_options()

    (codec, codes, compile_options), fit_encode_core_seconds, peak_rss = timed_call(fit_encode)
    total_seconds = float(sample_gather_seconds + fit_encode_core_seconds)
    metadata = {
        "cache_schema_version": 2,
        "backend": "faiss",
        "method": method,
        "dataset": dataset.name,
        "metric": metric,
        "codec_key": list(codec_key),
        "codes_path": str(codes_path),
        "codes_shape": [int(dataset.rows), int(codes.shape[1])],
        "codec_path": str(codec_path),
        "num_subquantizers": int(resolved_m),
        "codebook_size": int(resolved_codebook),
        "pq_bits": int(round(math.log2(int(resolved_codebook)))),
        "opq": bool(method.startswith("faiss-opq")),
        "train_rows": int(train_rows),
        "sample_gather_seconds": float(sample_gather_seconds),
        "training_sample_cache_reused": bool(sample_cache.get("cache_reused_from_disk", False)),
        "training_sample_cache_id": str(sample_cache.get("scope", "pq-codec")),
        "training_sample_path": str(sample_cache.get("sample_path", "")),
        "fit_encode_core_seconds": float(fit_encode_core_seconds),
        "fit_encode_seconds": float(total_seconds),
        "reusable_seconds": float(total_seconds),
        "peak_rss_bytes": int(max(int(sample_gather_peak), int(peak_rss))),
        "faiss_compile_options": compile_options,
        "cache_reused_from_disk": False,
    }
    del codec
    del codes
    del train
    gc.collect()
    write_json(metadata_path, metadata)
    return metadata


def comb2(values: np.ndarray | float | int) -> np.ndarray | float:
    values = np.asarray(values, dtype=np.float64)
    return values * (values - 1.0) / 2.0


def entropy_from_counts(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=np.float64)
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    nonzero = counts[counts > 0]
    probs = nonzero / total
    return float(-np.sum(probs * np.log(probs)))


def clustering_scores_from_contingency(contingency: np.ndarray) -> dict[str, float]:
    contingency = np.asarray(contingency, dtype=np.float64)
    total = float(contingency.sum())
    if total <= 0:
        return {
            "adjusted_rand_index": 0.0,
            "normalized_mutual_info": 0.0,
            "v_measure": 0.0,
            "homogeneity": 0.0,
            "completeness": 0.0,
            "purity": 0.0,
        }
    true_counts = contingency.sum(axis=1)
    pred_counts = contingency.sum(axis=0)
    nz_i, nz_j = np.nonzero(contingency)
    nz = contingency[nz_i, nz_j]
    mi = float(np.sum((nz / total) * np.log((nz * total) / (true_counts[nz_i] * pred_counts[nz_j]))))
    h_true = entropy_from_counts(true_counts)
    h_pred = entropy_from_counts(pred_counts)
    homogeneity = 1.0 if h_true == 0.0 else mi / h_true
    completeness = 1.0 if h_pred == 0.0 else mi / h_pred
    if homogeneity + completeness == 0.0:
        v_measure = 0.0
    else:
        v_measure = 2.0 * homogeneity * completeness / (homogeneity + completeness)
    nmi = 1.0 if h_true == 0.0 and h_pred == 0.0 else mi / ((h_true + h_pred) / 2.0)
    sum_comb = float(comb2(contingency).sum())
    sum_comb_true = float(comb2(true_counts).sum())
    sum_comb_pred = float(comb2(pred_counts).sum())
    comb_total = float(total * (total - 1.0) / 2.0)
    if comb_total == 0.0:
        ari = 1.0
    else:
        expected = sum_comb_true * sum_comb_pred / comb_total
        max_index = 0.5 * (sum_comb_true + sum_comb_pred)
        denom = max_index - expected
        ari = 0.0 if denom == 0.0 else (sum_comb - expected) / denom
    purity = float(contingency.max(axis=0).sum() / total)
    return {
        "adjusted_rand_index": float(ari),
        "normalized_mutual_info": float(nmi),
        "v_measure": float(v_measure),
        "homogeneity": float(homogeneity),
        "completeness": float(completeness),
        "purity": float(purity),
    }


@dataclass
class FullMetricAccumulator:
    metric: str
    centers: np.ndarray
    true_k: int
    pred_k: int

    def __post_init__(self) -> None:
        centers = np.ascontiguousarray(self.centers, dtype=np.float32)
        if self.metric == "cosine":
            centers = normalize_rows(centers)
        self.centers = centers
        self.rows = 0
        self.objective_sum = 0.0
        self.cosine_sum = 0.0
        self.contamination_rows = 0
        self.cluster_counts = np.zeros(int(self.pred_k), dtype=np.int64)
        self.contingency = np.zeros((int(self.true_k), int(self.pred_k)), dtype=np.int64)

    def update(self, vectors: np.ndarray, truth: np.ndarray, predicted: np.ndarray) -> None:
        predicted = np.asarray(predicted, dtype=np.int64)
        self.rows += int(len(predicted))
        self.cluster_counts += np.bincount(predicted, minlength=int(self.pred_k))[: int(self.pred_k)]
        assigned = self.centers[predicted]
        if self.metric == "cosine":
            batch = normalize_rows(vectors)
            sims = np.einsum("ij,ij->i", batch, assigned, optimize=True)
            self.cosine_sum += float(np.sum(sims))
            self.objective_sum += float(np.sum(1.0 - sims))
        else:
            batch = np.ascontiguousarray(vectors, dtype=np.float32)
            diff = batch - assigned
            self.objective_sum += float(np.sum(diff * diff))
        truth = np.asarray(truth, dtype=np.int64)
        mask = truth >= 0
        self.contamination_rows += int((~mask).sum())
        if np.any(mask):
            valid_truth = truth[mask]
            valid_pred = predicted[mask]
            valid = (valid_truth < int(self.true_k)) & (valid_pred < int(self.pred_k))
            if np.any(valid):
                combined = valid_truth[valid] * int(self.pred_k) + valid_pred[valid]
                self.contingency += np.bincount(
                    combined,
                    minlength=int(self.true_k) * int(self.pred_k),
                ).reshape(int(self.true_k), int(self.pred_k))

    def finalize(self, *, dim: int) -> dict[str, Any]:
        nonzero = self.cluster_counts[self.cluster_counts > 0]
        payload: dict[str, Any] = {
            "evaluated_rows": int(self.rows),
            "contamination_rows": int(self.contamination_rows),
            "final_cluster_count": int(nonzero.size),
            "min_cluster_size": int(nonzero.min()) if nonzero.size else 0,
            "max_cluster_size": int(nonzero.max()) if nonzero.size else 0,
        }
        if self.metric == "cosine":
            payload["cosine_loss_full"] = float(self.objective_sum)
            payload["mean_cosine_similarity_full"] = float(self.cosine_sum / max(1, self.rows))
        else:
            payload["exact_inertia_full"] = float(self.objective_sum)
            payload["cluster_mse_full"] = float(self.objective_sum / max(1, self.rows * int(dim)))
        payload.update(clustering_scores_from_contingency(self.contingency))
        return payload


def evaluate_labels_full(
    *,
    dataset: SyntheticDataset,
    metric: str,
    labels: np.ndarray,
    centers: np.ndarray,
    eval_batch_rows: int,
) -> dict[str, Any]:
    pred_k = int(centers.shape[0])
    acc = FullMetricAccumulator(metric=metric, centers=centers, true_k=dataset.true_k, pred_k=pred_k)
    for shard in dataset.shards:
        vectors = open_vector_memmap(dataset, shard)
        truth = open_label_memmap(dataset, shard)
        for local_start in range(0, int(shard.n_points), int(eval_batch_rows)):
            local_end = min(local_start + int(eval_batch_rows), int(shard.n_points))
            global_start = int(shard.offset) + local_start
            global_end = global_start + (local_end - local_start)
            acc.update(
                np.ascontiguousarray(vectors[local_start:local_end], dtype=np.float32),
                np.asarray(truth[local_start:local_end], dtype=np.int32),
                np.asarray(labels[global_start:global_end], dtype=np.int64),
            )
        del vectors
        del truth
    return acc.finalize(dim=dataset.dim)


def evaluate_reconstruction_clostera(
    *,
    dataset: SyntheticDataset,
    metric: str,
    encoder: clostera.PQEncoder,
    codes: np.ndarray,
    eval_batch_rows: int,
) -> dict[str, float]:
    total = 0.0
    rows = 0
    for shard in dataset.shards:
        vectors = open_vector_memmap(dataset, shard)
        for local_start in range(0, int(shard.n_points), int(eval_batch_rows)):
            local_end = min(local_start + int(eval_batch_rows), int(shard.n_points))
            global_start = int(shard.offset) + local_start
            global_end = global_start + (local_end - local_start)
            batch = np.ascontiguousarray(vectors[local_start:local_end], dtype=np.float32)
            if metric == "cosine":
                batch = normalize_rows(batch)
            reconstructed = np.asarray(encoder.inverse_transform(np.asarray(codes[global_start:global_end], dtype=np.uint8)), dtype=np.float32)
            diff = batch - reconstructed
            total += float(np.sum(diff * diff))
            rows += int(len(batch))
        del vectors
    return {"reconstruction_mse_full": float(total / max(1, rows * int(dataset.dim)))}


def evaluate_reconstruction_faiss(
    *,
    dataset: SyntheticDataset,
    metric: str,
    codec: Any,
    codes: np.ndarray,
    eval_batch_rows: int,
) -> dict[str, float]:
    total = 0.0
    rows = 0
    for shard in dataset.shards:
        vectors = open_vector_memmap(dataset, shard)
        for local_start in range(0, int(shard.n_points), int(eval_batch_rows)):
            local_end = min(local_start + int(eval_batch_rows), int(shard.n_points))
            global_start = int(shard.offset) + local_start
            global_end = global_start + (local_end - local_start)
            batch = np.ascontiguousarray(vectors[local_start:local_end], dtype=np.float32)
            if metric == "cosine":
                batch = normalize_rows(batch)
            reconstructed = np.asarray(codec.sa_decode(np.asarray(codes[global_start:global_end], dtype=np.uint8)), dtype=np.float32)
            diff = batch - reconstructed
            total += float(np.sum(diff * diff))
            rows += int(len(batch))
        del vectors
    return {"reconstruction_mse_full": float(total / max(1, rows * int(dataset.dim)))}


def load_clostera_encoder(cache: dict[str, Any]) -> clostera.PQEncoder:
    with Path(cache["encoder_path"]).open("rb") as handle:
        return pickle.load(handle)


def run_clostera_cached_row(
    *,
    dataset: SyntheticDataset,
    cache: dict[str, Any],
    variant: str,
    metric: str,
    k: int | None,
    candidate_ks: list[int] | None,
    args_payload: dict[str, Any],
) -> dict[str, Any]:
    os.environ["CLOSTERA_SIMD"] = str(args_payload["simd_mode"])
    set_thread_environment(int(args_payload["threads"]))
    config = variant_settings(variant, opq_iterations=int(args_payload["opq_iterations"]))
    encoder = load_clostera_encoder(cache)
    codes = open_code_memmap(cache, mode="r")
    if k is None:
        raise ValueError("auto-K synthetic variants are disabled; every Clostera row must supply K")
    selected_k = int(k)
    with clostera_environment(config):
        clusterer = clostera.PQKMeans(
            encoder=encoder,
            k=selected_k,
            iterations=int(args_payload["cluster_iterations"]),
            seed=int(args_payload["seed"]),
            quality_mode=str(config["quality_mode"]),
            refine_exact_top_l=int(config.get("top_l", 4)),
            init=str(config.get("init", "farthest_first")),
            nredo=int(config.get("nredo", 1)),
            early_stopping=bool(config.get("early_stopping", False)),
            metric=metric,
        )
        labels, cluster_seconds, cluster_peak = timed_call(clusterer.fit_predict, codes)
    labels = np.asarray(labels, dtype=np.int64)
    dense_centers = np.asarray(clusterer.dense_centers_, dtype=np.float32)
    eval_payload = evaluate_labels_full(
        dataset=dataset,
        metric=metric,
        labels=labels,
        centers=dense_centers,
        eval_batch_rows=int(args_payload["eval_batch_rows"]),
    )
    if args_payload["reconstruction_eval"] == "full":
        eval_payload.update(
            evaluate_reconstruction_clostera(
                dataset=dataset,
                metric=metric,
                encoder=encoder,
                codes=codes,
                eval_batch_rows=int(args_payload["eval_batch_rows"]),
            )
        )
    payload: dict[str, Any] = {
        "method": "clostera",
        "variant": variant,
        "metric": metric,
        "k": int(clusterer.selected_k_ or clusterer.k or selected_k or 0),
        "requested_k": None if k is None else int(k),
        "auto_k": k is None,
        "k_selection": clusterer.k_selection_,
        "quality_mode": str(config["quality_mode"]),
        "fitted_quality_mode": clusterer.fitted_quality_mode_,
        "refine_exact_top_l": int(config.get("top_l", 4)),
        "nredo": int(config.get("nredo", 1)),
        "num_subquantizers": int(cache["num_subquantizers"]),
        "codebook_size": int(cache["codebook_size"]),
        "pq_bits": int(round(math.log2(int(cache["codebook_size"])))),
        "opq_iterations": int(cache.get("opq_iterations", 0)),
        "training_sample": str(cache.get("training_sample", "random")),
        "train_rows": int(cache.get("train_rows", 0)),
        "sample_gather_seconds": float(cache.get("sample_gather_seconds", 0.0)),
        "fit_encode_core_seconds": float(cache.get("fit_encode_core_seconds", cache["fit_encode_seconds"])),
        "training_sample_cache_reused": bool(cache.get("training_sample_cache_reused", False)),
        "training_sample_cache_id": str(cache.get("training_sample_cache_id", "pq-codec")),
        "fit_encode_seconds": float(cache["fit_encode_seconds"]),
        "cluster_seconds": float(cluster_seconds),
        "end_to_end_seconds": float(cache["fit_encode_seconds"] + cluster_seconds),
        "algorithm_end_to_end_seconds": float(cache["fit_encode_seconds"] + cluster_seconds),
        "peak_rss_bytes": int(max(int(cache["peak_rss_bytes"]), int(cluster_peak))),
        "codec_cache_reused": bool(cache.get("cache_reused_from_disk", False)),
        "codec_group_id": "|".join(str(part) for part in cache["codec_key"]),
        "simd_runtime": clostera.simd_runtime(),
    }
    payload.update(eval_payload)
    return payload


def run_clostera_dense_kmeans_row(
    *,
    dataset: SyntheticDataset,
    variant: str,
    metric: str,
    k: int,
    sample_cache: dict[str, Any],
    args_payload: dict[str, Any],
) -> dict[str, Any]:
    os.environ["CLOSTERA_SIMD"] = str(args_payload["simd_mode"])
    set_thread_environment(int(args_payload["threads"]))
    config = variant_settings(variant, opq_iterations=int(args_payload["opq_iterations"]))
    train_rows = int(sample_cache["train_rows"])
    sample_gather_seconds = float(sample_cache.get("sample_gather_seconds", sample_cache.get("reusable_seconds", 0.0)))
    sample_gather_peak = int(sample_cache.get("peak_rss_bytes", 0))
    train = open_training_sample(sample_cache)

    def fit_sampled() -> clostera.DenseKMeans:
        with clostera_environment(config):
            clusterer = clostera.DenseKMeans(
                k=int(k),
                iterations=int(args_payload["cluster_iterations"]),
                seed=int(args_payload["seed"]),
                metric=metric,
                nredo=int(config.get("nredo", 1)),
                init=str(config.get("dense_init", "kmeans++")),
            )
            clusterer.fit(np.ascontiguousarray(train, dtype=np.float32))
            return clusterer

    clusterer, cluster_seconds, peak_rss = timed_call(fit_sampled)
    del train
    dense_centers = np.asarray(clusterer.dense_centers_, dtype=np.float32)
    acc = FullMetricAccumulator(metric=metric, centers=dense_centers, true_k=dataset.true_k, pred_k=int(k))
    assign_start = time.perf_counter()
    with clostera_environment(config):
        for shard in dataset.shards:
            truth = open_label_memmap(dataset, shard)
            vectors = open_vector_memmap(dataset, shard)
            for local_start in range(0, int(shard.n_points), int(args_payload["eval_batch_rows"])):
                local_end = min(local_start + int(args_payload["eval_batch_rows"]), int(shard.n_points))
                batch_raw = np.ascontiguousarray(vectors[local_start:local_end], dtype=np.float32)
                predicted = np.asarray(clusterer.predict(batch_raw), dtype=np.int64)
                acc.update(batch_raw, np.asarray(truth[local_start:local_end], dtype=np.int32), predicted)
            del truth
            del vectors
    assign_seconds = time.perf_counter() - assign_start
    payload: dict[str, Any] = {
        "method": "clostera",
        "variant": variant,
        "metric": metric,
        "k": int(k),
        "requested_k": int(k),
        "auto_k": False,
        "k_selection": None,
        "quality_mode": "dense",
        "fitted_quality_mode": clusterer.fitted_quality_mode_,
        "refine_exact_top_l": 0,
        "nredo": int(config.get("nredo", 1)),
        "num_subquantizers": 0,
        "codebook_size": 0,
        "pq_bits": 0,
        "opq_iterations": 0,
        "dense_early_abandon": str(config.get("dense_early_abandon", "off")),
        "dense_assign": str(config.get("dense_assign", "auto")),
        "dense_update": str(config.get("dense_update", "auto")),
        "dense_init": str(config.get("dense_init", "kmeans++")),
        "training_sample": "random",
        "train_rows": int(train_rows),
        "default_training_rows": int(train_rows),
        "sample_gather_seconds": float(sample_gather_seconds),
        "training_sample_cache_reused": bool(sample_cache.get("cache_reused_from_disk", False)),
        "training_sample_cache_id": str(sample_cache.get("scope", "dense")),
        "fit_encode_seconds": 0.0,
        "cluster_seconds": float(cluster_seconds),
        "assign_seconds": float(assign_seconds),
        "end_to_end_seconds": float(sample_gather_seconds + cluster_seconds + assign_seconds),
        "algorithm_end_to_end_seconds": float(sample_gather_seconds + cluster_seconds + assign_seconds),
        "peak_rss_bytes": int(max(int(sample_gather_peak), int(peak_rss))),
        "codec_cache_reused": False,
        "codec_group_id": "dense-sampled",
        "simd_runtime": clostera.simd_runtime(),
    }
    payload.update(acc.finalize(dim=dataset.dim))
    return payload


def faiss_flat_index(faiss: Any, dim: int, metric: str) -> Any:
    return faiss.IndexFlatIP(int(dim)) if metric == "cosine" else faiss.IndexFlatL2(int(dim))


def run_faiss_cached_row(
    *,
    dataset: SyntheticDataset,
    cache: dict[str, Any],
    method: str,
    metric: str,
    k: int,
    args_payload: dict[str, Any],
) -> dict[str, Any]:
    faiss = faiss_module(int(args_payload["threads"]))
    codec = faiss.read_index(str(cache["codec_path"]))
    codes = open_code_memmap(cache, mode="r")

    def cluster_codes() -> np.ndarray:
        clustering = faiss.Clustering(int(dataset.dim), int(k))
        clustering.seed = int(args_payload["seed"])
        if metric == "cosine":
            clustering.spherical = True
        assign_index = faiss_flat_index(faiss, dataset.dim, metric)
        clustering.train_encoded(codes, codec, assign_index)
        return np.ascontiguousarray(faiss.vector_to_array(clustering.centroids).reshape(int(k), int(dataset.dim)), dtype=np.float32)

    centroids, cluster_seconds, cluster_peak = timed_call(cluster_codes)
    centroids_for_assign = normalize_rows(centroids) if metric == "cosine" else np.ascontiguousarray(centroids, dtype=np.float32)
    assign_index = faiss_flat_index(faiss, dataset.dim, metric)
    assign_index.add(centroids_for_assign)
    acc = FullMetricAccumulator(metric=metric, centers=centroids, true_k=dataset.true_k, pred_k=int(k))
    assign_start = time.perf_counter()
    for shard in dataset.shards:
        truth = open_label_memmap(dataset, shard)
        vectors = open_vector_memmap(dataset, shard)
        for local_start in range(0, int(shard.n_points), int(args_payload["eval_batch_rows"])):
            local_end = min(local_start + int(args_payload["eval_batch_rows"]), int(shard.n_points))
            batch_raw = np.ascontiguousarray(vectors[local_start:local_end], dtype=np.float32)
            batch_query = normalize_rows(batch_raw) if metric == "cosine" else batch_raw
            _distances, indices = assign_index.search(batch_query, 1)
            acc.update(batch_raw, np.asarray(truth[local_start:local_end], dtype=np.int32), np.asarray(indices[:, 0], dtype=np.int64))
        del truth
        del vectors
    assign_seconds = time.perf_counter() - assign_start
    eval_payload = acc.finalize(dim=dataset.dim)
    if args_payload["reconstruction_eval"] == "full":
        eval_payload.update(
            evaluate_reconstruction_faiss(
                dataset=dataset,
                metric=metric,
                codec=codec,
                codes=codes,
                eval_batch_rows=int(args_payload["eval_batch_rows"]),
            )
        )
    payload: dict[str, Any] = {
        "method": method,
        "metric": metric,
        "k": int(k),
        "num_subquantizers": int(cache["num_subquantizers"]),
        "codebook_size": int(cache["codebook_size"]),
        "pq_bits": int(cache["pq_bits"]),
        "opq": bool(cache.get("opq", False)),
        "train_rows": int(cache.get("train_rows", 0)),
        "sample_gather_seconds": float(cache.get("sample_gather_seconds", 0.0)),
        "fit_encode_core_seconds": float(cache.get("fit_encode_core_seconds", cache["fit_encode_seconds"])),
        "training_sample_cache_reused": bool(cache.get("training_sample_cache_reused", False)),
        "training_sample_cache_id": str(cache.get("training_sample_cache_id", "pq-codec")),
        "fit_encode_seconds": float(cache["fit_encode_seconds"]),
        "cluster_seconds": float(cluster_seconds),
        "assign_seconds": float(assign_seconds),
        "end_to_end_seconds": float(cache["fit_encode_seconds"] + cluster_seconds + assign_seconds),
        "algorithm_end_to_end_seconds": float(cache["fit_encode_seconds"] + cluster_seconds + assign_seconds),
        "peak_rss_bytes": int(max(int(cache["peak_rss_bytes"]), int(cluster_peak))),
        "codec_cache_reused": bool(cache.get("cache_reused_from_disk", False)),
        "codec_group_id": "|".join(str(part) for part in cache["codec_key"]),
        "faiss_compile_options": cache.get("faiss_compile_options"),
    }
    payload.update(eval_payload)
    return payload


def run_faiss_dense_kmeans_row(
    *,
    dataset: SyntheticDataset,
    metric: str,
    k: int,
    sample_cache: dict[str, Any],
    args_payload: dict[str, Any],
) -> dict[str, Any]:
    faiss = faiss_module(int(args_payload["threads"]))
    train_rows = int(sample_cache["train_rows"])
    sample_gather_seconds = float(sample_cache.get("sample_gather_seconds", sample_cache.get("reusable_seconds", 0.0)))
    sample_gather_peak = int(sample_cache.get("peak_rss_bytes", 0))
    train = open_training_sample(sample_cache)

    def train_sampled() -> np.ndarray:
        clustering = faiss.Clustering(int(dataset.dim), int(k))
        clustering.seed = int(args_payload["seed"])
        if metric == "cosine":
            clustering.spherical = True
        index = faiss_flat_index(faiss, dataset.dim, metric)
        clustering.train(np.ascontiguousarray(train, dtype=np.float32), index)
        return np.ascontiguousarray(faiss.vector_to_array(clustering.centroids).reshape(int(k), int(dataset.dim)), dtype=np.float32)

    centroids, cluster_seconds, peak_rss = timed_call(train_sampled)
    del train
    centroids_for_assign = normalize_rows(centroids) if metric == "cosine" else np.ascontiguousarray(centroids, dtype=np.float32)
    assign_index = faiss_flat_index(faiss, dataset.dim, metric)
    assign_index.add(centroids_for_assign)
    acc = FullMetricAccumulator(metric=metric, centers=centroids, true_k=dataset.true_k, pred_k=int(k))
    assign_start = time.perf_counter()
    for shard in dataset.shards:
        truth = open_label_memmap(dataset, shard)
        vectors = open_vector_memmap(dataset, shard)
        for local_start in range(0, int(shard.n_points), int(args_payload["eval_batch_rows"])):
            local_end = min(local_start + int(args_payload["eval_batch_rows"]), int(shard.n_points))
            batch_raw = np.ascontiguousarray(vectors[local_start:local_end], dtype=np.float32)
            batch_query = normalize_rows(batch_raw) if metric == "cosine" else batch_raw
            _distances, indices = assign_index.search(batch_query, 1)
            acc.update(batch_raw, np.asarray(truth[local_start:local_end], dtype=np.int32), np.asarray(indices[:, 0], dtype=np.int64))
        del truth
        del vectors
    assign_seconds = time.perf_counter() - assign_start
    payload: dict[str, Any] = {
        "method": "faiss-kmeans",
        "metric": metric,
        "k": int(k),
        "fit_encode_seconds": 0.0,
        "sample_gather_seconds": float(sample_gather_seconds),
        "training_sample_cache_reused": bool(sample_cache.get("cache_reused_from_disk", False)),
        "training_sample_cache_id": str(sample_cache.get("scope", "dense")),
        "cluster_seconds": float(cluster_seconds),
        "assign_seconds": float(assign_seconds),
        "end_to_end_seconds": float(sample_gather_seconds + cluster_seconds + assign_seconds),
        "algorithm_end_to_end_seconds": float(sample_gather_seconds + cluster_seconds + assign_seconds),
        "peak_rss_bytes": int(max(int(sample_gather_peak), int(peak_rss))),
        "faiss_compile_options": faiss.get_compile_options(),
        "train_rows": int(train_rows),
        "default_training_rows": int(train_rows),
    }
    payload.update(acc.finalize(dim=dataset.dim))
    return payload


def failure_payload(
    *,
    method: str,
    metric: str,
    k: int | None,
    error: str,
    failure_type: str,
    variant: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "method": method,
        "metric": metric,
        "k": None if k is None else int(k),
        "failed": True,
        "failure_type": failure_type,
        "error": error[:4000],
    }
    if variant is not None:
        payload["variant"] = variant
    return payload


def skipped_payload(
    *,
    method: str,
    metric: str,
    k: int | None,
    reason: str,
    variant: str | None = None,
    source_key: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "method": method,
        "metric": metric,
        "k": None if k is None else int(k),
        "skipped": True,
        "failure_type": "skipped",
        "skip_reason": reason,
    }
    if variant is not None:
        payload["variant"] = variant
    if source_key is not None:
        payload["skip_source_key"] = source_key
    return payload


def is_timeout_failure(payload: dict[str, Any]) -> bool:
    return str(payload.get("failure_type", "")) == "timeout"


def is_timeout_like_failure(payload: dict[str, Any]) -> bool:
    return "timeout" in str(payload.get("failure_type", ""))


def row_total_seconds(payload: dict[str, Any]) -> float | None:
    for key in ("row_wall_seconds", "end_to_end_seconds", "algorithm_end_to_end_seconds"):
        value = payload.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)) and float(value) > 0.0:
            return float(value)
    return None


def dense_timeout_family(variant: str, *, cross_variant: bool) -> str:
    if not cross_variant:
        return str(variant)
    if variant == "clostera-dense-exact-row":
        return variant
    if variant.startswith("clostera-dense-exact"):
        return "clostera-dense-exact-reference-family"
    return variant


def dense_reference_duplicate_source(
    target: dict[str, dict[str, Any]],
    *,
    variant: str,
    k: int,
    setting_key: Any,
) -> tuple[str, str] | None:
    family = setting_key(variant)
    if family != "clostera-dense-exact-reference-family":
        return None
    for key, row in target.items():
        if row.get("failed") or row.get("failure_type"):
            continue
        if int(row.get("k") or -1) != int(k):
            continue
        row_variant = row.get("variant")
        if row_variant is None or row_variant == variant:
            continue
        if setting_key(str(row_variant)) == family:
            return str(key), str(row_variant)
    return None


def record_timeout_floor(timeout_by_setting: dict[str, int], setting: str, k: int | None) -> None:
    if k is None:
        return
    current = timeout_by_setting.get(setting)
    timeout_by_setting[setting] = int(k) if current is None else min(int(current), int(k))


def timeout_floor_from_existing(
    target: dict[str, dict[str, Any]],
    jobs: list[tuple[str, int | None, str, Any]],
    *,
    setting_key: Any | None = None,
    timeout_like: bool = False,
) -> dict[str, int]:
    timeout_by_setting: dict[str, int] = {}
    key_fn = (lambda value: str(value)) if setting_key is None else setting_key
    for setting, current_k, key, _candidate_ks in jobs:
        row = target.get(key)
        if row is None:
            continue
        timed_out = is_timeout_like_failure(row) if timeout_like else is_timeout_failure(row)
        if timed_out:
            record_timeout_floor(timeout_by_setting, key_fn(setting), current_k)
    return timeout_by_setting


def pruned_timeout_payload(
    *,
    method: str,
    metric: str,
    k: int,
    timeout_source_k: int,
    variant: str | None = None,
) -> dict[str, Any]:
    payload = failure_payload(
        method=method,
        variant=variant,
        metric=metric,
        k=k,
        failure_type="timeout",
        error=(
            f"pruned without execution: same or equivalent setting timed out at K={timeout_source_k}; "
            f"K={k} is at or above that floor and expected to exceed the row budget"
        ),
    )
    payload["pruned_after_timeout"] = True
    payload["timeout_source_k"] = int(timeout_source_k)
    return payload


def predicted_timeout_payload(
    *,
    method: str,
    metric: str,
    k: int,
    timeout_source_k: int,
    predicted_seconds: float,
    row_timeout_seconds: float,
    variant: str | None = None,
) -> dict[str, Any]:
    payload = failure_payload(
        method=method,
        variant=variant,
        metric=metric,
        k=k,
        failure_type="timeout",
        error=(
            f"pruned without execution: K={timeout_source_k} finished, but conservative "
            f"linear K-scaling predicts {predicted_seconds:.3f}s for K={k}, above the "
            f"{row_timeout_seconds:.3f}s row budget with the configured safety margin"
        ),
    )
    payload["pruned_after_timeout"] = True
    payload["pruned_by_prediction"] = True
    payload["timeout_source_k"] = int(timeout_source_k)
    payload["predicted_timeout_seconds"] = float(predicted_seconds)
    return payload


def merge_timeout_floors(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
    merged = dict(left)
    for setting, k in right.items():
        record_timeout_floor(merged, setting, k)
    return merged


def cross_metric_timeout_floor(
    dataset_entry: dict[str, Any],
    *,
    current_metric: str,
    group: str,
    jobs: list[tuple[str, int | None, str, Any]],
    setting_key: Any | None = None,
) -> dict[str, int]:
    if current_metric != "cosine":
        return {}
    timeout_by_setting: dict[str, int] = {}
    for metric_name, metric_entry in (dataset_entry.get("metrics") or {}).items():
        if metric_name == current_metric:
            continue
        if metric_name != "sqeuclidean":
            continue
        target = (metric_entry or {}).get(group) or {}
        timeout_by_setting = merge_timeout_floors(
            timeout_by_setting,
            timeout_floor_from_existing(
                target,
                jobs,
                setting_key=setting_key,
                timeout_like=True,
            ),
        )
    return timeout_by_setting


def predictive_timeout_source(
    target: dict[str, dict[str, Any]],
    *,
    setting: str,
    current_k: int,
    row_timeout_seconds: float,
    safety_factor: float,
    setting_key: Any | None = None,
) -> tuple[int, float] | None:
    key_fn = (lambda value: str(value)) if setting_key is None else setting_key
    current_setting = key_fn(setting)
    nearest: tuple[int, float] | None = None
    for row in target.values():
        if row.get("failed") or row.get("failure_type"):
            continue
        row_setting = row.get("variant") or row.get("method")
        if row_setting is None or key_fn(str(row_setting)) != current_setting:
            continue
        source_k = row.get("k")
        if source_k is None:
            continue
        source_k = int(source_k)
        if source_k <= 0 or source_k >= int(current_k):
            continue
        seconds = row_total_seconds(row)
        if seconds is None:
            continue
        predicted = float(seconds) * (float(current_k) / float(source_k))
        if nearest is None or source_k > nearest[0]:
            nearest = (source_k, predicted)
    if nearest is None:
        return None
    if nearest[1] < float(row_timeout_seconds) * float(safety_factor):
        return None
    return nearest


def run_row_or_failure(
    fn: Any,
    *,
    codec_cache: dict[str, Any] | None,
    args: argparse.Namespace,
    display_method: str,
    failure_metric: str,
    failure_k: int | None,
    failure_variant: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    reusable_seconds = float(codec_cache.get("reusable_seconds", 0.0)) if codec_cache is not None else 0.0
    remaining = float(args.row_timeout_seconds) - reusable_seconds
    if remaining <= 0:
        return failure_payload(
            method=display_method,
            metric=failure_metric,
            k=failure_k,
            variant=failure_variant,
            failure_type="timeout",
            error=f"reusable codec phase exceeded row timeout: {reusable_seconds:.3f}s > {args.row_timeout_seconds:.3f}s",
        )
    try:
        start = time.perf_counter()
        payload = run_with_timeout(
            fn,
            timeout_seconds=remaining,
            cpu_affinity=tuple(getattr(args, "cpu_affinity", ())),
            **kwargs,
        )
        distinct = time.perf_counter() - start
        payload["reusable_seconds"] = float(reusable_seconds)
        payload["distinct_wall_seconds"] = float(distinct)
        payload["row_wall_seconds"] = float(reusable_seconds + distinct)
        payload["row_timeout_seconds"] = float(args.row_timeout_seconds)
        payload["end_to_end_seconds"] = float(reusable_seconds + distinct)
        return payload
    except BenchmarkTimeoutError as exc:
        return failure_payload(method=display_method, metric=failure_metric, k=failure_k, variant=failure_variant, failure_type="timeout", error=str(exc))
    except BenchmarkChildError as exc:
        return failure_payload(method=display_method, metric=failure_metric, k=failure_k, variant=failure_variant, failure_type="exception", error=str(exc))


def args_payload(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "threads": int(args.threads),
        "seed": int(args.seed),
        "cluster_iterations": int(args.cluster_iterations),
        "opq_iterations": int(args.opq_iterations),
        "auto_k_sample_rows": int(args.auto_k_sample_rows),
        "eval_batch_rows": int(args.eval_batch_rows),
        "reconstruction_eval": str(args.reconstruction_eval),
        "simd_mode": str(args.simd_mode),
    }


def effective_row_timeout_seconds(args: argparse.Namespace, dataset: SyntheticDataset) -> int:
    billion_timeout = int(getattr(args, "billion_row_timeout_seconds", 0) or 0)
    if int(dataset.rows) >= 1_000_000_000 and billion_timeout > 0:
        return billion_timeout
    return int(args.base_row_timeout_seconds)


def ensure_dataset_entry(results: dict[str, Any], dataset: SyntheticDataset, grid: list[int]) -> dict[str, Any]:
    entry = results.setdefault("datasets", {}).setdefault(
        dataset.name,
        {
            "dataset": dataset.name,
            "family": dataset.family_name,
            "source": dataset.root,
            "mode": dataset.mode,
            "rows": int(dataset.rows),
            "dim": int(dataset.dim),
            "true_k": int(dataset.true_k),
            "shards": len(dataset.shards),
            "k_grid": [int(value) for value in grid],
            "metadata": dataset.metadata,
            "metrics": {},
        },
    )
    entry["k_grid"] = sorted({int(value) for value in entry.get("k_grid", [])} | {int(value) for value in grid})
    return entry


def run_metric(
    *,
    args: argparse.Namespace,
    results: dict[str, Any],
    dataset: SyntheticDataset,
    metric: str,
    grid: list[int],
    variants: list[str],
    faiss_methods: list[str],
    auto_codecs: list[str],
) -> None:
    base_m = int(args.num_subquantizers or infer_num_subquantizers(dataset.dim))
    dataset_entry = ensure_dataset_entry(results, dataset, grid)
    metric_entry = dataset_entry["metrics"].setdefault(
        metric,
        {
            "metric": metric,
            "rows": int(dataset.rows),
            "dim": int(dataset.dim),
            "true_k": int(dataset.true_k),
            "num_subquantizers": int(base_m),
            "k_grid": [int(value) for value in grid],
            "clostera": {},
            "faiss": {},
            "auto_k": {},
        },
    )
    payload_args = args_payload(args)
    write_json(args.output_json, results)

    dense_jobs: list[tuple[str, int | None, str, None]] = []
    clostera_groups: dict[tuple[Any, ...], list[tuple[str, int | None, str, list[int] | None]]] = defaultdict(list)
    for variant in variants:
        for current_k in grid:
            key = f"{variant}:k={current_k}"
            if key in metric_entry["clostera"]:
                continue
            config = variant_settings(variant, opq_iterations=args.opq_iterations)
            if config.get("dense_exact", False):
                dense_jobs.append((variant, int(current_k), key, None))
                continue
            codec_key = clostera_codec_key(
                variant=variant,
                metric=metric,
                dim=dataset.dim,
                base_num_subquantizers=base_m,
                base_codebook_size=args.codebook_size,
                opq_iterations=args.opq_iterations,
            )
            clostera_groups[codec_key].append((variant, int(current_k), key, None))
    for auto_variant in auto_codecs:
        key = f"{auto_variant}:auto"
        if key in metric_entry["auto_k"]:
            continue
        codec_key = clostera_codec_key(
            variant=auto_variant,
            metric=metric,
            dim=dataset.dim,
            base_num_subquantizers=base_m,
            base_codebook_size=args.codebook_size,
            opq_iterations=args.opq_iterations,
        )
        clostera_groups[codec_key].append((auto_variant, None, key, grid))

    dense_setting_key = lambda value: dense_timeout_family(  # noqa: E731 - compact strategy callback.
        str(value),
        cross_variant=bool(args.cross_variant_timeout_pruning),
    )
    timeout_by_dense_variant = timeout_floor_from_existing(
        metric_entry["clostera"],
        dense_jobs,
        setting_key=dense_setting_key,
    )
    if args.cross_metric_timeout_pruning:
        timeout_by_dense_variant = merge_timeout_floors(
            timeout_by_dense_variant,
            cross_metric_timeout_floor(
                dataset_entry,
                current_metric=metric,
                group="clostera",
                jobs=dense_jobs,
                setting_key=dense_setting_key,
            ),
        )
    for variant, current_k, key, _candidate_ks in dense_jobs:
        if current_k is None or key in metric_entry["clostera"]:
            continue
        timeout_key = dense_setting_key(variant)
        timeout_source_k = timeout_by_dense_variant.get(timeout_key)
        if timeout_source_k is not None and int(current_k) >= int(timeout_source_k):
            metric_entry["clostera"][key] = pruned_timeout_payload(
                method="clostera",
                variant=variant,
                metric=metric,
                k=int(current_k),
                timeout_source_k=int(timeout_source_k),
            )
            log_event(
                dataset=dataset.name,
                metric=metric,
                variant=variant,
                k=current_k,
                timeout_source_k=timeout_source_k,
                stage="row-pruned-after-timeout",
            )
            write_json(args.output_json, results)
            continue
        if args.predictive_timeout_pruning:
            predicted = predictive_timeout_source(
                metric_entry["clostera"],
                setting=variant,
                current_k=int(current_k),
                row_timeout_seconds=float(args.row_timeout_seconds),
                safety_factor=float(args.timeout_prune_safety_factor),
                setting_key=dense_setting_key,
            )
            if predicted is not None:
                source_k, predicted_seconds = predicted
                metric_entry["clostera"][key] = predicted_timeout_payload(
                    method="clostera",
                    variant=variant,
                    metric=metric,
                    k=int(current_k),
                    timeout_source_k=int(source_k),
                    predicted_seconds=float(predicted_seconds),
                    row_timeout_seconds=float(args.row_timeout_seconds),
                )
                log_event(
                    dataset=dataset.name,
                    metric=metric,
                    variant=variant,
                    k=current_k,
                    timeout_source_k=source_k,
                    predicted_seconds=predicted_seconds,
                    stage="row-pruned-by-timeout-prediction",
                )
                write_json(args.output_json, results)
                continue
        if args.dedupe_dense_reference_family:
            duplicate = dense_reference_duplicate_source(
                metric_entry["clostera"],
                variant=variant,
                k=int(current_k),
                setting_key=dense_setting_key,
            )
            if duplicate is not None:
                source_key, source_variant = duplicate
                metric_entry["clostera"][key] = skipped_payload(
                    method="clostera",
                    variant=variant,
                    metric=metric,
                    k=int(current_k),
                    source_key=source_key,
                    reason=(
                        f"skipped duplicate dense reference-family run; {source_variant} "
                        f"already completed for K={int(current_k)} on this metric"
                    ),
                )
                log_event(
                    dataset=dataset.name,
                    metric=metric,
                    variant=variant,
                    k=current_k,
                    source_variant=source_variant,
                    source_key=source_key,
                    stage="row-skipped-duplicate-dense-family",
                )
                write_json(args.output_json, results)
                continue
        log_event(dataset=dataset.name, metric=metric, variant=variant, k=current_k, stage="row-start")
        train_rows = min(int(dataset.rows), int(current_k) * 256)
        try:
            sample_cache = run_with_timeout(
                build_training_sample_cache,
                dataset=dataset,
                owner="clostera",
                scope="dense",
                metric=metric,
                sample_metric=metric,
                train_rows=int(train_rows),
                seed=int(args.seed),
                args=args,
                timeout_seconds=float(args.row_timeout_seconds),
                cpu_affinity=tuple(getattr(args, "cpu_affinity", ())),
            )
        except BenchmarkTimeoutError as exc:
            metric_entry["clostera"][key] = failure_payload(
                method="clostera",
                variant=variant,
                metric=metric,
                k=int(current_k),
                failure_type="timeout",
                error=f"training sample cache exceeded row timeout: {exc}",
            )
            metric_entry["clostera"][key]["failure_phase"] = "training-sample-cache"
            record_timeout_floor(timeout_by_dense_variant, timeout_key, int(current_k))
            log_event(dataset=dataset.name, metric=metric, variant=variant, k=current_k, stage="row-done")
            write_json(args.output_json, results)
            continue
        except Exception as exc:  # noqa: BLE001
            metric_entry["clostera"][key] = failure_payload(
                method="clostera",
                variant=variant,
                metric=metric,
                k=int(current_k),
                failure_type="exception",
                error=f"training sample cache failed: {exc}",
            )
            metric_entry["clostera"][key]["failure_phase"] = "training-sample-cache"
            log_event(dataset=dataset.name, metric=metric, variant=variant, k=current_k, stage="row-done")
            write_json(args.output_json, results)
            continue
        metric_entry["clostera"][key] = run_row_or_failure(
            run_clostera_dense_kmeans_row,
            codec_cache=sample_cache,
            args=args,
            display_method="clostera",
            failure_variant=variant,
            failure_metric=metric,
            failure_k=int(current_k),
            dataset=dataset,
            variant=variant,
            metric=metric,
            k=int(current_k),
            sample_cache=sample_cache,
            args_payload=payload_args,
        )
        if is_timeout_failure(metric_entry["clostera"][key]):
            record_timeout_floor(timeout_by_dense_variant, timeout_key, int(current_k))
        log_event(dataset=dataset.name, metric=metric, variant=variant, k=current_k, stage="row-done")
        write_json(args.output_json, results)

    for codec_key, jobs in clostera_groups.items():
        representative = variant_settings(jobs[0][0], opq_iterations=args.opq_iterations)
        log_event(dataset=dataset.name, metric=metric, backend="clostera", codec_key=list(codec_key), stage="fit-encode-start", jobs=len(jobs))
        try:
            train_rows = clostera_codec_train_rows(dataset=dataset, codec_key=codec_key)
            sample_cache = run_with_timeout(
                build_training_sample_cache,
                dataset=dataset,
                owner="clostera",
                scope="pq-codec",
                metric=metric,
                sample_metric=None,
                train_rows=int(train_rows),
                seed=int(args.seed),
                args=args,
                timeout_seconds=float(args.row_timeout_seconds),
                cpu_affinity=tuple(getattr(args, "cpu_affinity", ())),
            )
            remaining = float(args.row_timeout_seconds) - float(sample_cache.get("reusable_seconds", 0.0))
            if remaining <= 0:
                raise BenchmarkTimeoutError(
                    f"training sample cache exceeded row timeout: "
                    f"{float(sample_cache.get('reusable_seconds', 0.0)):.3f}s > {float(args.row_timeout_seconds):.3f}s"
                )
            cache = run_with_timeout(
                build_clostera_codec_cache,
                dataset=dataset,
                metric=metric,
                codec_key=codec_key,
                config=representative,
                sample_cache=sample_cache,
                args=args,
                base_num_subquantizers=base_m,
                timeout_seconds=remaining,
                cpu_affinity=tuple(getattr(args, "cpu_affinity", ())),
            )
        except BenchmarkTimeoutError as exc:
            for variant, current_k, key, _candidate_ks in jobs:
                target = metric_entry["auto_k"] if current_k is None else metric_entry["clostera"]
                target[key] = failure_payload(
                    method="clostera",
                    variant=variant,
                    metric=metric,
                    k=current_k,
                    failure_type="codec-fit-encode-timeout",
                    error=str(exc),
                )
            write_json(args.output_json, results)
            continue
        except Exception as exc:  # noqa: BLE001
            for variant, current_k, key, _candidate_ks in jobs:
                target = metric_entry["auto_k"] if current_k is None else metric_entry["clostera"]
                target[key] = failure_payload(
                    method="clostera",
                    variant=variant,
                    metric=metric,
                    k=current_k,
                    failure_type="codec-fit-encode-exception",
                    error=str(exc),
                )
            write_json(args.output_json, results)
            continue
        log_event(dataset=dataset.name, metric=metric, backend="clostera", codec_key=list(codec_key), stage="fit-encode-done", reusable_seconds=cache["reusable_seconds"])
        timeout_by_variant = timeout_floor_from_existing(metric_entry["clostera"], jobs)
        if args.cross_metric_timeout_pruning:
            timeout_by_variant = merge_timeout_floors(
                timeout_by_variant,
                cross_metric_timeout_floor(
                    dataset_entry,
                    current_metric=metric,
                    group="clostera",
                    jobs=jobs,
                ),
            )
        for variant, current_k, key, candidate_ks in jobs:
            target = metric_entry["auto_k"] if current_k is None else metric_entry["clostera"]
            if key in target:
                continue
            timeout_source_k = timeout_by_variant.get(variant)
            if current_k is not None and timeout_source_k is not None and int(current_k) >= int(timeout_source_k):
                target[key] = pruned_timeout_payload(
                    method="clostera",
                    variant=variant,
                    metric=metric,
                    k=int(current_k),
                    timeout_source_k=int(timeout_source_k),
                )
                log_event(
                    dataset=dataset.name,
                    metric=metric,
                    variant=variant,
                    k=current_k,
                    timeout_source_k=timeout_source_k,
                    stage="row-pruned-after-timeout",
                )
                write_json(args.output_json, results)
                continue
            if current_k is not None and args.predictive_timeout_pruning:
                predicted = predictive_timeout_source(
                    metric_entry["clostera"],
                    setting=variant,
                    current_k=int(current_k),
                    row_timeout_seconds=float(args.row_timeout_seconds),
                    safety_factor=float(args.timeout_prune_safety_factor),
                )
                if predicted is not None:
                    source_k, predicted_seconds = predicted
                    target[key] = predicted_timeout_payload(
                        method="clostera",
                        variant=variant,
                        metric=metric,
                        k=int(current_k),
                        timeout_source_k=int(source_k),
                        predicted_seconds=float(predicted_seconds),
                        row_timeout_seconds=float(args.row_timeout_seconds),
                    )
                    log_event(
                        dataset=dataset.name,
                        metric=metric,
                        variant=variant,
                        k=current_k,
                        timeout_source_k=source_k,
                        predicted_seconds=predicted_seconds,
                        stage="row-pruned-by-timeout-prediction",
                    )
                    write_json(args.output_json, results)
                    continue
            log_event(dataset=dataset.name, metric=metric, variant=variant, k=current_k, stage="row-start")
            target[key] = run_row_or_failure(
                run_clostera_cached_row,
                codec_cache=cache,
                args=args,
                display_method="clostera",
                failure_variant=variant,
                failure_metric=metric,
                failure_k=current_k,
                dataset=dataset,
                cache=cache,
                variant=variant,
                metric=metric,
                k=current_k,
                candidate_ks=candidate_ks,
                args_payload=payload_args,
            )
            if current_k is not None and is_timeout_failure(target[key]):
                record_timeout_floor(timeout_by_variant, variant, int(current_k))
            log_event(dataset=dataset.name, metric=metric, variant=variant, k=current_k, stage="row-done")
            write_json(args.output_json, results)
        gc.collect()

    faiss_kmeans_jobs = [("faiss-kmeans", int(current_k), f"faiss-kmeans:k={current_k}", None) for current_k in grid]
    faiss_kmeans_timeout = timeout_floor_from_existing(metric_entry["faiss"], faiss_kmeans_jobs).get("faiss-kmeans")
    if args.cross_metric_timeout_pruning:
        cross_metric_faiss_kmeans = cross_metric_timeout_floor(
            dataset_entry,
            current_metric=metric,
            group="faiss",
            jobs=faiss_kmeans_jobs,
        ).get("faiss-kmeans")
        if cross_metric_faiss_kmeans is not None:
            faiss_kmeans_timeout = (
                int(cross_metric_faiss_kmeans)
                if faiss_kmeans_timeout is None
                else min(int(faiss_kmeans_timeout), int(cross_metric_faiss_kmeans))
            )
    for current_k in grid:
        if "faiss-kmeans" not in faiss_methods:
            continue
        key = f"faiss-kmeans:k={current_k}"
        if key in metric_entry["faiss"]:
            continue
        if faiss_kmeans_timeout is not None and int(current_k) >= int(faiss_kmeans_timeout):
            metric_entry["faiss"][key] = pruned_timeout_payload(
                method="faiss-kmeans",
                metric=metric,
                k=int(current_k),
                timeout_source_k=int(faiss_kmeans_timeout),
            )
            log_event(
                dataset=dataset.name,
                metric=metric,
                method="faiss-kmeans",
                k=current_k,
                timeout_source_k=faiss_kmeans_timeout,
                stage="row-pruned-after-timeout",
            )
            write_json(args.output_json, results)
            continue
        if args.predictive_timeout_pruning:
            predicted = predictive_timeout_source(
                metric_entry["faiss"],
                setting="faiss-kmeans",
                current_k=int(current_k),
                row_timeout_seconds=float(args.row_timeout_seconds),
                safety_factor=float(args.timeout_prune_safety_factor),
            )
            if predicted is not None:
                source_k, predicted_seconds = predicted
                metric_entry["faiss"][key] = predicted_timeout_payload(
                    method="faiss-kmeans",
                    metric=metric,
                    k=int(current_k),
                    timeout_source_k=int(source_k),
                    predicted_seconds=float(predicted_seconds),
                    row_timeout_seconds=float(args.row_timeout_seconds),
                )
                log_event(
                    dataset=dataset.name,
                    metric=metric,
                    method="faiss-kmeans",
                    k=current_k,
                    timeout_source_k=source_k,
                    predicted_seconds=predicted_seconds,
                    stage="row-pruned-by-timeout-prediction",
                )
                write_json(args.output_json, results)
                continue
        log_event(dataset=dataset.name, metric=metric, method="faiss-kmeans", k=current_k, stage="row-start")
        train_rows = min(int(dataset.rows), int(current_k) * 256)
        try:
            sample_cache = run_with_timeout(
                build_training_sample_cache,
                dataset=dataset,
                owner="faiss",
                scope="dense",
                metric=metric,
                sample_metric=metric,
                train_rows=int(train_rows),
                seed=int(args.seed),
                args=args,
                timeout_seconds=float(args.row_timeout_seconds),
                cpu_affinity=tuple(getattr(args, "cpu_affinity", ())),
            )
        except BenchmarkTimeoutError as exc:
            metric_entry["faiss"][key] = failure_payload(
                method="faiss-kmeans",
                metric=metric,
                k=int(current_k),
                failure_type="timeout",
                error=f"training sample cache exceeded row timeout: {exc}",
            )
            metric_entry["faiss"][key]["failure_phase"] = "training-sample-cache"
            faiss_kmeans_timeout = int(current_k) if faiss_kmeans_timeout is None else min(int(faiss_kmeans_timeout), int(current_k))
            log_event(dataset=dataset.name, metric=metric, method="faiss-kmeans", k=current_k, stage="row-done")
            write_json(args.output_json, results)
            continue
        except Exception as exc:  # noqa: BLE001
            metric_entry["faiss"][key] = failure_payload(
                method="faiss-kmeans",
                metric=metric,
                k=int(current_k),
                failure_type="exception",
                error=f"training sample cache failed: {exc}",
            )
            metric_entry["faiss"][key]["failure_phase"] = "training-sample-cache"
            log_event(dataset=dataset.name, metric=metric, method="faiss-kmeans", k=current_k, stage="row-done")
            write_json(args.output_json, results)
            continue
        metric_entry["faiss"][key] = run_row_or_failure(
            run_faiss_dense_kmeans_row,
            codec_cache=sample_cache,
            args=args,
            display_method="faiss-kmeans",
            failure_metric=metric,
            failure_k=current_k,
            dataset=dataset,
            metric=metric,
            k=int(current_k),
            sample_cache=sample_cache,
            args_payload=payload_args,
        )
        if is_timeout_failure(metric_entry["faiss"][key]):
            faiss_kmeans_timeout = int(current_k) if faiss_kmeans_timeout is None else min(int(faiss_kmeans_timeout), int(current_k))
        log_event(dataset=dataset.name, metric=metric, method="faiss-kmeans", k=current_k, stage="row-done")
        write_json(args.output_json, results)

    faiss_groups: dict[tuple[Any, ...], list[tuple[str, int, str]]] = defaultdict(list)
    for method in faiss_methods:
        if method == "faiss-kmeans":
            continue
        for current_k in grid:
            key = f"{method}:k={current_k}"
            if key in metric_entry["faiss"]:
                continue
            codec_key = faiss_codec_key(method, metric=metric, dim=dataset.dim, base_num_subquantizers=base_m)
            faiss_groups[codec_key].append((method, int(current_k), key))

    for codec_key, jobs in faiss_groups.items():
        method = str(codec_key[1])
        log_event(dataset=dataset.name, metric=metric, backend="faiss", codec_key=list(codec_key), stage="fit-encode-start", jobs=len(jobs))
        try:
            train_rows = faiss_codec_train_rows(dataset=dataset, codec_key=codec_key)
            sample_cache = run_with_timeout(
                build_training_sample_cache,
                dataset=dataset,
                owner="faiss",
                scope="pq-codec",
                metric=metric,
                sample_metric=metric,
                train_rows=int(train_rows),
                seed=int(args.seed),
                args=args,
                timeout_seconds=float(args.row_timeout_seconds),
                cpu_affinity=tuple(getattr(args, "cpu_affinity", ())),
            )
            remaining = float(args.row_timeout_seconds) - float(sample_cache.get("reusable_seconds", 0.0))
            if remaining <= 0:
                raise BenchmarkTimeoutError(
                    f"training sample cache exceeded row timeout: "
                    f"{float(sample_cache.get('reusable_seconds', 0.0)):.3f}s > {float(args.row_timeout_seconds):.3f}s"
                )
            cache = run_with_timeout(
                build_faiss_codec_cache,
                dataset=dataset,
                metric=metric,
                method=method,
                codec_key=codec_key,
                sample_cache=sample_cache,
                args=args,
                timeout_seconds=remaining,
                cpu_affinity=tuple(getattr(args, "cpu_affinity", ())),
            )
        except BenchmarkTimeoutError as exc:
            for method_name, current_k, key in jobs:
                metric_entry["faiss"][key] = failure_payload(
                    method=method_name,
                    metric=metric,
                    k=current_k,
                    failure_type="codec-fit-encode-timeout",
                    error=str(exc),
                )
            write_json(args.output_json, results)
            continue
        except Exception as exc:  # noqa: BLE001
            for method_name, current_k, key in jobs:
                metric_entry["faiss"][key] = failure_payload(
                    method=method_name,
                    metric=metric,
                    k=current_k,
                    failure_type="codec-fit-encode-exception",
                    error=str(exc),
                )
            write_json(args.output_json, results)
            continue
        log_event(dataset=dataset.name, metric=metric, backend="faiss", codec_key=list(codec_key), stage="fit-encode-done", reusable_seconds=cache["reusable_seconds"])
        faiss_group_jobs = [(method_name, current_k, key, None) for method_name, current_k, key in jobs]
        timeout_by_method = timeout_floor_from_existing(metric_entry["faiss"], faiss_group_jobs)
        if args.cross_metric_timeout_pruning:
            timeout_by_method = merge_timeout_floors(
                timeout_by_method,
                cross_metric_timeout_floor(
                    dataset_entry,
                    current_metric=metric,
                    group="faiss",
                    jobs=faiss_group_jobs,
                ),
            )
        for method_name, current_k, key in jobs:
            if key in metric_entry["faiss"]:
                continue
            timeout_source_k = timeout_by_method.get(method_name)
            if timeout_source_k is not None and int(current_k) >= int(timeout_source_k):
                metric_entry["faiss"][key] = pruned_timeout_payload(
                    method=method_name,
                    metric=metric,
                    k=int(current_k),
                    timeout_source_k=int(timeout_source_k),
                )
                log_event(
                    dataset=dataset.name,
                    metric=metric,
                    method=method_name,
                    k=current_k,
                    timeout_source_k=timeout_source_k,
                    stage="row-pruned-after-timeout",
                )
                write_json(args.output_json, results)
                continue
            if args.predictive_timeout_pruning:
                predicted = predictive_timeout_source(
                    metric_entry["faiss"],
                    setting=method_name,
                    current_k=int(current_k),
                    row_timeout_seconds=float(args.row_timeout_seconds),
                    safety_factor=float(args.timeout_prune_safety_factor),
                )
                if predicted is not None:
                    source_k, predicted_seconds = predicted
                    metric_entry["faiss"][key] = predicted_timeout_payload(
                        method=method_name,
                        metric=metric,
                        k=int(current_k),
                        timeout_source_k=int(source_k),
                        predicted_seconds=float(predicted_seconds),
                        row_timeout_seconds=float(args.row_timeout_seconds),
                    )
                    log_event(
                        dataset=dataset.name,
                        metric=metric,
                        method=method_name,
                        k=current_k,
                        timeout_source_k=source_k,
                        predicted_seconds=predicted_seconds,
                        stage="row-pruned-by-timeout-prediction",
                    )
                    write_json(args.output_json, results)
                    continue
            log_event(dataset=dataset.name, metric=metric, method=method_name, k=current_k, stage="row-start")
            metric_entry["faiss"][key] = run_row_or_failure(
                run_faiss_cached_row,
                codec_cache=cache,
                args=args,
                display_method=method_name,
                failure_metric=metric,
                failure_k=current_k,
                dataset=dataset,
                cache=cache,
                method=method_name,
                metric=metric,
                k=int(current_k),
                args_payload=payload_args,
            )
            if is_timeout_failure(metric_entry["faiss"][key]):
                record_timeout_floor(timeout_by_method, method_name, int(current_k))
            log_event(dataset=dataset.name, metric=metric, method=method_name, k=current_k, stage="row-done")
            write_json(args.output_json, results)
        gc.collect()


def initialize_results(args: argparse.Namespace, datasets: list[SyntheticDataset], threads: dict[str, int]) -> dict[str, Any]:
    if args.output_json.exists():
        payload = json.loads(args.output_json.read_text())
        payload.setdefault("resume_events", []).append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mode": args.mode})
        return payload
    hardware = collect_hardware_profile(threads=threads, storage_path=args.output_json.parent)
    if args.hardware_profile is not None:
        write_json(args.hardware_profile, hardware)
    return {
        "benchmark": "synthetic-large-scale-full-shard-pareto",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": args.mode,
        "threads": threads,
        "thread_budget": int(args.threads),
        "simd_mode": args.simd_mode,
        "simd_runtime": clostera.simd_runtime(),
        "seed": int(args.seed),
        "row_timeout_seconds": int(args.row_timeout_seconds),
        "base_row_timeout_seconds": int(getattr(args, "base_row_timeout_seconds", args.row_timeout_seconds)),
        "billion_row_timeout_seconds": int(args.billion_row_timeout_seconds),
        "predictive_timeout_pruning": bool(args.predictive_timeout_pruning),
        "cross_metric_timeout_pruning": bool(args.cross_metric_timeout_pruning),
        "cross_variant_timeout_pruning": bool(args.cross_variant_timeout_pruning),
        "dedupe_dense_reference_family": bool(args.dedupe_dense_reference_family),
        "timeout_prune_safety_factor": float(args.timeout_prune_safety_factor),
        "reconstruction_eval": args.reconstruction_eval,
        "versions": library_versions(),
        "hardware": hardware,
        "synthetic_root": str(args.synthetic_root),
        "dataset_count": len(datasets),
        "clostera_variants": split_csv(args.variants),
        "faiss_methods": split_csv(args.faiss_methods),
        "auto_codecs": split_csv(args.auto_codecs),
        "datasets": {},
    }


def main() -> None:
    args = parse_args()
    args.base_row_timeout_seconds = int(args.row_timeout_seconds)
    args.cpu_affinity = _parse_cpu_affinity(os.environ.get("CLOSTERA_CPU_AFFINITY"))
    if not args.cpu_affinity and hasattr(os, "sched_getaffinity"):
        args.cpu_affinity = tuple(sorted(os.sched_getaffinity(0)))
    os.environ["CLOSTERA_SIMD"] = args.simd_mode
    threads = set_thread_environment(args.threads)
    _set_cpu_affinity(args.cpu_affinity)
    datasets = discover_datasets(args)
    metrics = split_csv(args.metrics)
    variants = split_csv(args.variants)
    faiss_methods = split_csv(args.faiss_methods)
    auto_codecs = split_csv(args.auto_codecs)

    if args.mode == "list" or args.dry_run:
        inventory = [
            {
                "dataset": dataset.name,
                "family": dataset.family_name,
                "rows": int(dataset.rows),
                "dim": int(dataset.dim),
                "true_k": int(dataset.true_k),
                "shards": len(dataset.shards),
                "k_grid": k_grid(dataset, args),
                "mode": dataset.mode,
            }
            for dataset in datasets
        ]
        print(json.dumps({"synthetic_root": str(args.synthetic_root), "datasets": inventory}, indent=2, sort_keys=True))
        if args.mode == "list":
            return
    if args.dry_run:
        return

    results = initialize_results(args, datasets, threads)
    results["cpu_affinity_requested"] = list(args.cpu_affinity)
    results["base_row_timeout_seconds"] = int(args.base_row_timeout_seconds)
    results["billion_row_timeout_seconds"] = int(args.billion_row_timeout_seconds)
    write_json(args.output_json, results)

    for dataset in datasets:
        grid = k_grid(dataset, args)
        ensure_dataset_entry(results, dataset, grid)
        write_json(args.output_json, results)
        for metric in metrics:
            if metric not in {"sqeuclidean", "cosine"}:
                raise ValueError("metrics must contain only sqeuclidean and/or cosine")
            args.row_timeout_seconds = effective_row_timeout_seconds(args, dataset)
            log_event(
                dataset=dataset.name,
                metric=metric,
                stage="metric-start",
                rows=dataset.rows,
                dim=dataset.dim,
                true_k=dataset.true_k,
                k_grid=grid,
                row_timeout_seconds=int(args.row_timeout_seconds),
            )
            try:
                run_metric(
                    args=args,
                    results=results,
                    dataset=dataset,
                    metric=metric,
                    grid=grid,
                    variants=variants,
                    faiss_methods=faiss_methods,
                    auto_codecs=auto_codecs,
                )
            finally:
                args.row_timeout_seconds = int(args.base_row_timeout_seconds)
            log_event(dataset=dataset.name, metric=metric, stage="metric-done")
    results["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json(args.output_json, results)


if __name__ == "__main__":
    main()
