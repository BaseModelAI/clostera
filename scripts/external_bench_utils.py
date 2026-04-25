from __future__ import annotations

import contextlib
import json
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import psutil


ANN_DATASET_URL = "https://ann-benchmarks.com/{name}.hdf5"


def evenly_spaced_indices(length: int, count: int) -> np.ndarray:
    count = min(int(count), int(length))
    if count <= 0:
        raise ValueError("count must be positive")
    return np.linspace(0, length - 1, num=count, dtype=np.int64)


def evenly_spaced_rows(matrix: np.ndarray, count: int) -> np.ndarray:
    indices = evenly_spaced_indices(len(matrix), count)
    return np.ascontiguousarray(matrix[indices], dtype=np.float32)


def chunk_ranges(length: int, chunk_size: int) -> Iterator[tuple[int, int]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    for start in range(0, length, chunk_size):
        yield start, min(start + chunk_size, length)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def download_file(url: str, path: Path) -> None:
    ensure_parent(path)
    request = urllib.request.Request(url, headers={"User-Agent": "clostera-bench/1.0"})
    with urllib.request.urlopen(request) as response, path.open("wb") as output:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            output.write(chunk)


@dataclass(slots=True)
class AnnDataset:
    name: str
    metric: str
    train: np.ndarray
    test: np.ndarray
    neighbors: np.ndarray
    distances: np.ndarray | None


def load_ann_dataset(path: Path) -> AnnDataset:
    import h5py

    with h5py.File(path, "r") as handle:
        train = np.asarray(handle["train"], dtype=np.float32)
        test = np.asarray(handle["test"], dtype=np.float32)
        neighbors = np.asarray(handle["neighbors"], dtype=np.int64)
        distances = np.asarray(handle["distances"], dtype=np.float32) if "distances" in handle else None
        metric = str(handle.attrs.get("distance", "unknown"))
    return AnnDataset(
        name=path.stem,
        metric=metric,
        train=train,
        test=test,
        neighbors=neighbors,
        distances=distances,
    )


def normalize_if_angular(matrix: np.ndarray, metric: str) -> np.ndarray:
    if "angular" not in metric:
        return np.ascontiguousarray(matrix, dtype=np.float32)
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return matrix / norms


def memmap_f32(path: Path, rows: int, dim: int, *, mode: str = "r") -> np.memmap:
    return np.memmap(path, mode=mode, dtype=np.float32, shape=(rows, dim))


def read_synthetic_metadata(dataset_dir: Path) -> dict[str, Any]:
    return json.loads((dataset_dir / "metadata.json").read_text())


def open_synthetic_vectors(dataset_dir: Path) -> tuple[np.memmap, np.memmap | None, dict[str, Any]]:
    metadata = read_synthetic_metadata(dataset_dir)
    vectors = memmap_f32(dataset_dir / metadata["vectors_path"], metadata["rows"], metadata["dim"])
    labels: np.memmap | None = None
    if "labels_path" in metadata:
        labels = np.memmap(
            dataset_dir / metadata["labels_path"],
            mode="r",
            dtype=np.int32,
            shape=(metadata["rows"],),
        )
    return vectors, labels, metadata


@dataclass
class PeakMemoryMonitor:
    interval_seconds: float = 0.05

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


@contextlib.contextmanager
def measure_peak_rss(interval_seconds: float = 0.05) -> Iterator[PeakMemoryMonitor]:
    monitor = PeakMemoryMonitor(interval_seconds=interval_seconds)
    monitor.start()
    try:
        yield monitor
    finally:
        monitor.stop()


def timed_call(func, /, *args, **kwargs) -> tuple[Any, float, int]:
    monitor = PeakMemoryMonitor()
    monitor.start()
    start = time.perf_counter()
    try:
        result = func(*args, **kwargs)
    finally:
        elapsed = time.perf_counter() - start
        peak_bytes = monitor.stop()
    return result, elapsed, peak_bytes


def recall_at_k(found: np.ndarray, truth: np.ndarray, k: int) -> float:
    truth_topk = truth[:, :k]
    total = 0.0
    for row_found, row_truth in zip(found[:, :k], truth_topk, strict=False):
        truth_set = set(int(value) for value in row_truth)
        hits = sum(int(value) in truth_set for value in row_found)
        total += hits / k
    return total / len(found)


def mean_squared_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)) ** 2))
