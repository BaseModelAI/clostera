from __future__ import annotations

import contextlib
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import psutil
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    normalized_mutual_info_score,
    v_measure_score,
)
from sklearn.metrics.cluster import contingency_matrix


def evenly_spaced_indices(length: int, count: int) -> np.ndarray:
    count = min(int(count), int(length))
    if count <= 0:
        raise ValueError("count must be positive")
    return np.linspace(0, length - 1, num=count, dtype=np.int64)


def evenly_spaced_rows(matrix: np.ndarray, count: int) -> np.ndarray:
    return np.ascontiguousarray(matrix[evenly_spaced_indices(len(matrix), count)], dtype=np.float32)


def chunk_ranges(length: int, chunk_size: int) -> Iterator[tuple[int, int]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    for start in range(0, length, chunk_size):
        yield start, min(start + chunk_size, length)


def purity_score(truth: np.ndarray, predicted: np.ndarray) -> float:
    counts = contingency_matrix(truth, predicted, sparse=False)
    return float(counts.max(axis=0).sum() / counts.sum())


def clustering_quality(truth: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "adjusted_rand_index": float(adjusted_rand_score(truth, predicted)),
        "normalized_mutual_info": float(normalized_mutual_info_score(truth, predicted)),
        "v_measure": float(v_measure_score(truth, predicted)),
        "homogeneity": float(homogeneity_score(truth, predicted)),
        "completeness": float(completeness_score(truth, predicted)),
        "purity": float(purity_score(truth, predicted)),
    }


def mean_squared_error(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)
    return float(np.mean(diff * diff))


def inertia_from_assignments(vectors: np.ndarray, centroids: np.ndarray, labels: np.ndarray) -> float:
    assigned = np.asarray(centroids[np.asarray(labels, dtype=np.int64)], dtype=np.float32)
    diff = np.asarray(vectors, dtype=np.float32) - assigned
    return float(np.sum(diff * diff))


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def load_json_or_yaml(path: Path) -> dict[str, Any]:
    # We store YAML-compatible JSON in machine.yaml, so json is sufficient here.
    return json.loads(path.read_text())


def package_version(name: str) -> str | None:
    with contextlib.suppress(importlib.metadata.PackageNotFoundError):
        return importlib.metadata.version(name)
    return None


def library_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {
        "python": platform.python_version(),
        "numpy": package_version("numpy"),
        "pyarrow": package_version("pyarrow"),
        "psutil": package_version("psutil"),
        "scikit_learn": package_version("scikit-learn"),
        "sentence_transformers": package_version("sentence-transformers"),
        "datasets": package_version("datasets"),
        "open_clip_torch": package_version("open-clip-torch"),
        "clostera": package_version("clostera"),
        "pqkmeans": package_version("pqkmeans"),
        "faiss_cpu": package_version("faiss-cpu"),
    }
    try:
        import faiss

        versions["faiss_compile_options"] = faiss.get_compile_options()
    except Exception as exc:  # pragma: no cover - best effort metadata
        versions["faiss_compile_options"] = f"unavailable: {exc}"
    return versions


THREAD_ENV_VARS = (
    "OPENBLAS_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OMP_THREAD_LIMIT",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "RAYON_NUM_THREADS",
)


def set_thread_environment(threads: int, *, faiss_module: Any | None = None) -> dict[str, int]:
    text = str(int(threads))
    for key in THREAD_ENV_VARS:
        os.environ[key] = text
    os.environ["OMP_DYNAMIC"] = "FALSE"
    os.environ["OMP_PROC_BIND"] = "spread"
    os.environ["OMP_PLACES"] = "cores"
    os.environ["MKL_DYNAMIC"] = "FALSE"
    if faiss_module is not None:
        faiss_module.omp_set_num_threads(int(threads))
    return {
        "blas": int(threads),
        "openblas": int(threads),
        "omp": int(threads),
        "mkl": int(threads),
        "blis": int(threads),
        "numexpr": int(threads),
        "veclib": int(threads),
        "rayon": int(threads),
    }


def read_lscpu_field(field: str) -> str | None:
    try:
        output = subprocess.check_output(["lscpu"], text=True)
    except Exception:
        return None
    prefix = f"{field}:"
    for line in output.splitlines():
        if line.startswith(prefix):
            return line.split(":", 1)[1].strip()
    return None


def read_cpu_flags() -> list[str]:
    flags = read_lscpu_field("Flags") or read_lscpu_field("Features") or ""
    return sorted({flag.strip().lower() for flag in flags.split() if flag.strip()})


def summarize_cpu_features(flags: list[str]) -> dict[str, bool]:
    flag_set = set(flags)
    return {
        "sse": "sse" in flag_set,
        "sse2": "sse2" in flag_set,
        "avx": "avx" in flag_set,
        "avx2": "avx2" in flag_set,
        "avx512f": "avx512f" in flag_set,
        "avx512bw": "avx512bw" in flag_set,
        "avx512vbmi": "avx512vbmi" in flag_set,
        "avx512_vnni": "avx512_vnni" in flag_set or "avx512vnni" in flag_set,
        "avx_vnni": "avx_vnni" in flag_set,
        "avx512_vpopcntdq": "avx512_vpopcntdq" in flag_set or "avx512vpopcntdq" in flag_set,
        "neon": "neon" in flag_set or "asimd" in flag_set,
        "sve": "sve" in flag_set,
        "sve2": "sve2" in flag_set,
    }


def read_memory_speed() -> str:
    commands = [
        ["sudo", "dmidecode", "-t", "memory"],
        ["dmidecode", "-t", "memory"],
    ]
    for command in commands:
        try:
            output = subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL)
        except Exception:
            continue
        values: list[str] = []
        for line in output.splitlines():
            stripped = line.strip()
            if stripped.startswith("Configured Memory Speed:") or stripped.startswith("Speed:"):
                value = stripped.split(":", 1)[1].strip()
                if value and value.lower() != "unknown":
                    values.append(value)
        if values:
            counts: dict[str, int] = {}
            for value in values:
                counts[value] = counts.get(value, 0) + 1
            return max(counts, key=counts.get)
    return "unknown"


def collect_hardware_profile(*, threads: dict[str, int], storage_path: Path) -> dict[str, Any]:
    cpu_model = read_lscpu_field("Model name") or platform.processor() or "unknown"
    cpu_flags = read_cpu_flags()
    physical_cores = psutil.cpu_count(logical=False) or 0
    logical_cores = psutil.cpu_count(logical=True) or 0
    ram_gb = round(psutil.virtual_memory().total / (1 << 30))
    storage_desc = "unknown"
    with contextlib.suppress(Exception):
        storage_desc = subprocess.check_output(["df", "-h", str(storage_path)], text=True).splitlines()[-1].strip()
    return {
        "cpu_model": cpu_model,
        "cpu_features": summarize_cpu_features(cpu_flags),
        "cpu_flags": cpu_flags,
        "physical_cores": int(physical_cores),
        "logical_cores": int(logical_cores),
        "ram_gb": int(ram_gb),
        "ram_speed": read_memory_speed(),
        "storage": storage_desc,
        "os": f"{platform.system()} {platform.release()}",
        "blas_backend": os.environ.get("CLOSTERA_BLAS_BACKEND", "OpenBLAS"),
        "threads": threads,
        "cpu_governor": read_cpu_governor(),
        "turbo_boost": read_turbo_boost_status(),
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def read_cpu_governor() -> str:
    governors = sorted({Path(path).read_text().strip() for path in Path("/sys/devices/system/cpu").glob("cpu*/cpufreq/scaling_governor") if Path(path).exists()})
    if not governors:
        return "unknown"
    return ",".join(governors)


def read_turbo_boost_status() -> str:
    intel = Path("/sys/devices/system/cpu/intel_pstate/no_turbo")
    amd = Path("/sys/devices/system/cpu/cpufreq/boost")
    if intel.exists():
        return "disabled" if intel.read_text().strip() == "1" else "enabled"
    if amd.exists():
        return "enabled" if amd.read_text().strip() == "1" else "disabled"
    return "unknown"


@dataclass
class PeakMemoryMonitor:
    interval_seconds: float = 0.1

    def __post_init__(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._peak_bytes = 0
        self._process = psutil.Process()

    def _sample_once(self) -> int:
        total = 0
        with contextlib.suppress(psutil.Error):
            total += self._process.memory_info().rss
        with contextlib.suppress(psutil.Error):
            for child in self._process.children(recursive=True):
                with contextlib.suppress(psutil.Error):
                    total += child.memory_info().rss
        self._peak_bytes = max(self._peak_bytes, total)
        return total

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample_once()

    def start(self) -> None:
        self._sample_once()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> int:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._sample_once()
        return self._peak_bytes


def timed_call(func: Callable[..., Any], /, *args, **kwargs) -> tuple[Any, float, int]:
    monitor = PeakMemoryMonitor()
    monitor.start()
    start = time.perf_counter()
    try:
        result = func(*args, **kwargs)
    finally:
        elapsed = time.perf_counter() - start
        peak_bytes = monitor.stop()
    return result, elapsed, peak_bytes


def summarize_numeric_runs(raw_runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not raw_runs:
        raise ValueError("raw_runs must not be empty")
    summary: dict[str, Any] = {"raw_runs": raw_runs}
    keys = raw_runs[0].keys()
    for key in keys:
        values = [run[key] for run in raw_runs]
        if isinstance(values[0], (int, float)):
            series = [float(value) for value in values]
            summary[key] = {
                "median": statistics.median(series),
                "min": min(series),
                "max": max(series),
                "std": statistics.stdev(series) if len(series) >= 2 else 0.0,
            }
        else:
            summary[key] = values[0]
    return summary


def run_with_warmup(
    runner: Callable[[], dict[str, Any]],
    *,
    warmup_runs: int = 1,
    timed_runs: int = 3,
) -> dict[str, Any]:
    for _ in range(warmup_runs):
        runner()
    raw_runs = [runner() for _ in range(timed_runs)]
    return summarize_numeric_runs(raw_runs)


def format_stage_metrics(summary: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key in keys:
        output[key] = summary[key]
    return output


def open_bigann_bvecs(path: Path, rows: int | None = None) -> np.ndarray:
    mm = np.memmap(path, mode="r", dtype=np.uint8)
    dim = int(np.frombuffer(mm[:4], dtype=np.int32)[0])
    stride = dim + 4
    total_rows = len(mm) // stride
    if rows is None:
        rows = total_rows
    rows = min(int(rows), int(total_rows))
    shaped = mm[: rows * stride].reshape(rows, stride)
    return np.ascontiguousarray(shaped[:, 4:], dtype=np.float32)


def bigann_bvecs_metadata(path: Path) -> tuple[int, int, int]:
    mm = np.memmap(path, mode="r", dtype=np.uint8)
    dim = int(np.frombuffer(mm[:4], dtype=np.int32)[0])
    stride = dim + 4
    total_rows = len(mm) // stride
    return total_rows, dim, stride


def sample_bigann_rows(path: Path, count: int, *, rows: int | None = None) -> np.ndarray:
    total_rows, dim, stride = bigann_bvecs_metadata(path)
    if rows is None:
        rows = total_rows
    rows = min(int(rows), int(total_rows))
    indices = evenly_spaced_indices(rows, count)
    mm = np.memmap(path, mode="r", dtype=np.uint8)
    sampled = np.empty((len(indices), dim), dtype=np.float32)
    for out_idx, row_idx in enumerate(indices):
        start = int(row_idx) * stride + 4
        sampled[out_idx] = np.asarray(mm[start : start + dim], dtype=np.float32)
    return sampled


def iter_bigann_chunks(path: Path, *, rows: int | None = None, chunk_rows: int = 1_000_000) -> Iterator[np.ndarray]:
    total_rows, dim, stride = bigann_bvecs_metadata(path)
    if rows is None:
        rows = total_rows
    rows = min(int(rows), int(total_rows))
    mm = np.memmap(path, mode="r", dtype=np.uint8)
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        block = mm[start * stride : end * stride].reshape(end - start, stride)
        yield np.ascontiguousarray(block[:, 4:], dtype=np.float32)


def build_bigann_float32_cache(bvecs_path: Path, output_path: Path, *, rows: int | None = None, chunk_rows: int = 1_000_000) -> tuple[Path, int, int]:
    total_rows, dim, stride = bigann_bvecs_metadata(bvecs_path)
    if rows is None:
        rows = total_rows
    rows = min(int(rows), int(total_rows))
    mm = np.memmap(bvecs_path, mode="r", dtype=np.uint8)
    ensure_parent(output_path)
    vectors = np.memmap(output_path, mode="w+", dtype=np.float32, shape=(rows, dim))
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        block = mm[start * stride : end * stride].reshape(end - start, stride)
        vectors[start:end] = block[:, 4:].astype(np.float32, copy=False)
        vectors.flush()
    return output_path, rows, dim


def sample_assignments_from_centroids(vectors: np.ndarray, centroids: np.ndarray, *, faiss_module: Any, batch_rows: int = 262_144) -> np.ndarray:
    index = faiss_module.IndexFlatL2(centroids.shape[1])
    index.add(np.ascontiguousarray(centroids, dtype=np.float32))
    labels = np.empty(len(vectors), dtype=np.int64)
    for start, end in chunk_ranges(len(vectors), batch_rows):
        batch = np.ascontiguousarray(vectors[start:end], dtype=np.float32)
        _d, I = index.search(batch, 1)
        labels[start:end] = I[:, 0]
    return labels


def load_fixed_size_list_parquet(vectors_path: Path, *, vector_column: str = "vector") -> np.ndarray:
    import pyarrow.parquet as pq

    table = pq.read_table(vectors_path)
    column = table[vector_column]
    if not hasattr(column.type, "list_size"):
        raise ValueError(f"{vectors_path} column {vector_column!r} is not fixed-size-list")
    dim = int(column.type.list_size)
    combined = column.combine_chunks()
    values = np.asarray(combined.flatten().to_numpy(zero_copy_only=False), dtype=np.float32)
    return np.ascontiguousarray(values.reshape(len(table), dim), dtype=np.float32)


def load_labels_parquet(labels_path: Path, *, label_column: str = "label") -> np.ndarray:
    import pyarrow.parquet as pq

    table = pq.read_table(labels_path, columns=[label_column])
    return np.asarray(table[label_column], dtype=np.int64)
