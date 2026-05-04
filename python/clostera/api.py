from __future__ import annotations

import gc
import importlib.util
import math
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from ._io import (
    PathLike,
    as_code_matrix,
    as_float32_matrix,
    encode_parquet,
    estimate_training_peak_bytes,
    is_path_like,
    lightweight_coreset_sample_array,
    normalize_float32_rows,
    parquet_num_rows,
    parquet_vector_width,
    random_sample_array_rows,
    random_sample_parquet_rows,
    recommend_encode_batch_rows,
    sample_array_rows,
    sample_parquet_rows,
)

DEFAULT_LOOKUP_TABLE_BYTES = 64 << 20

_AUTO_DENSE_EXACT_MODES = {
    "clostera-dense-exact-row",
    "clostera-dense-exact-random",
    "clostera-dense-exact-nredo",
}
_AUTO_RAW_VECTOR_MODES = _AUTO_DENSE_EXACT_MODES | {
    "quality+hybrid-L2",
    "quality+hybrid-L4",
    "quality+hybrid-L8",
    "quality+hybrid-L16",
    "quality+hybrid-L4+pq4-fastscan-lut-cluster",
}

_SUPPORTED_HYBRID_TOP_L = (2, 4, 8, 16)
_SUPPORTED_PQ4_HYBRID_TOP_L = (4,)

_CLUSTERER_ALGORITHM_DESCRIPTIONS = {
    "auto": "Choose the concrete algorithm from N, D, K, and metric using Clostera's current benchmark-derived selector.",
    "clostera-default": "OPQ-backed PQ clustering with automatic ADC/hybrid objective selection inside the lower-level engine.",
    "clostera-fastest": "Plain PQ compressed-domain clustering without OPQ.",
    "clostera-dense-exact-row": "Dense exact Lloyd clustering with the fused rowwise assignment kernel and kmeans++ initialization.",
    "clostera-dense-exact-random": "Dense exact Lloyd clustering with random initialization.",
    "clostera-dense-exact-nredo": "Dense exact Lloyd clustering with kmeans++ initialization and three deterministic restarts.",
    "quality+adc": "OPQ-backed dense-centroid ADC clustering.",
    "quality+adc+nredo": "OPQ-backed dense-centroid ADC clustering with four deterministic restarts.",
    "quality+adc+coreset": "OPQ-backed dense-centroid ADC clustering with lightweight coreset encoder training.",
    "quality+hybrid-L2": "OPQ-backed hybrid clustering with an ADC shortlist of 2 centroids followed by exact dense rescoring.",
    "quality+hybrid-L4": "OPQ-backed hybrid clustering with an ADC shortlist of 4 centroids followed by exact dense rescoring.",
    "quality+hybrid-L8": "OPQ-backed hybrid clustering with an ADC shortlist of 8 centroids followed by exact dense rescoring.",
    "quality+hybrid-L16": "OPQ-backed hybrid clustering with an ADC shortlist of 16 centroids followed by exact dense rescoring.",
    "quality+hybrid-L4+pq4-fastscan-lut-cluster": "PQ4 hybrid clustering with FastScan enabled, cluster-calibrated LUTs, and an exact-refine shortlist of 4 centroids.",
}

_CLUSTERER_ALGORITHM_ALIASES = {
    "default": "clostera-default",
    "opq-auto": "clostera-default",
    "pq": "clostera-fastest",
    "plain-pq": "clostera-fastest",
    "compressed": "clostera-fastest",
    "pq-compressed": "clostera-fastest",
    "dense": "clostera-dense-exact-row",
    "dense-exact": "clostera-dense-exact-row",
    "dense-exact-row": "clostera-dense-exact-row",
    "dense-exact-random": "clostera-dense-exact-random",
    "dense-exact-nredo": "clostera-dense-exact-nredo",
    "adc": "quality+adc",
    "adc-nredo": "quality+adc+nredo",
    "adc-coreset": "quality+adc+coreset",
    "hybrid-l2": "quality+hybrid-l2",
    "hybrid-l4": "quality+hybrid-l4",
    "hybrid-l8": "quality+hybrid-l8",
    "hybrid-l16": "quality+hybrid-l16",
    "hybrid-pq4": "quality+hybrid-l4+pq4-fastscan-lut-cluster",
    "hybrid-l4-pq4": "quality+hybrid-l4+pq4-fastscan-lut-cluster",
}

_CLUSTERER_METRIC_DESCRIPTIONS = {
    "l2": "Squared Euclidean / L2 clustering objective.",
    "euclidean": "Alias for the squared Euclidean / L2 clustering objective.",
    "cosine": "Cosine-similarity clustering objective; vectors are normalized before fitting and prediction.",
    "cosine-similarity": "Alias for the cosine-similarity clustering objective.",
}


def _load_dev_extension() -> None:
    package_root = Path(__file__).resolve().parents[2]
    candidates = [
        package_root / "target" / "release" / "lib_clostera.so",
        package_root / "target" / "maturin" / "lib_clostera.so",
    ]
    for candidate in candidates:
        if not candidate.exists():
            continue
        spec = importlib.util.spec_from_file_location("clostera._clostera", candidate)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        sys.modules["clostera._clostera"] = module
        spec.loader.exec_module(module)
        return


try:
    from ._clostera import _RustDenseKMeans, _RustPQKMeans, _RustProductQuantizer, simd_runtime as _simd_runtime
except ModuleNotFoundError:  # pragma: no cover - exercised in editable/dev installs
    _load_dev_extension()
    from ._clostera import _RustDenseKMeans, _RustPQKMeans, _RustProductQuantizer, simd_runtime as _simd_runtime


def simd_runtime() -> str:
    return str(_simd_runtime())


def available_algorithms() -> dict[str, str]:
    """Return supported high-level Clusterer algorithm names and descriptions."""
    return dict(_CLUSTERER_ALGORITHM_DESCRIPTIONS)


def available_metrics() -> dict[str, str]:
    """Return supported high-level Clusterer metric names and descriptions."""
    return dict(_CLUSTERER_METRIC_DESCRIPTIONS)


def _temporary_codes_path() -> Path:
    handle = tempfile.NamedTemporaryFile(prefix="clostera-codes-", suffix=".uint8", delete=False)
    handle.close()
    return Path(handle.name)


def _cleanup_temporary_codes(codes: np.ndarray, path: Path) -> None:
    memmap = codes if isinstance(codes, np.memmap) else None
    if memmap is not None:
        memmap.flush()
        mmap_handle = getattr(memmap, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()
    del codes
    gc.collect()
    try:
        path.unlink()
    except FileNotFoundError:
        pass


@contextmanager
def _temporary_env(overrides: dict[str, str]) -> Iterator[None]:
    if not overrides:
        yield
        return

    previous = {name: os.environ.get(name) for name in overrides}
    try:
        for name, value in overrides.items():
            os.environ[name] = value
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _looks_like_code_matrix(data: object, width: int) -> bool:
    if is_path_like(data):
        return False
    array = np.asarray(data)
    return (
        array.ndim == 2
        and array.shape[1] == width
        and np.issubdtype(array.dtype, np.integer)
    )


def _validate_quality_mode(value: str) -> str:
    normalized = str(value).lower().replace("_", "-")
    aliases = {
        "compressed-only": "compressed",
        "pq": "compressed",
        "sdc": "compressed",
        "dense-adc": "adc",
        "dense": "adc",
        "hybrid-exact": "hybrid",
    }
    normalized = aliases.get(normalized, normalized)
    allowed = {"compressed", "adc", "hybrid", "auto"}
    if normalized not in allowed:
        raise ValueError(f"quality_mode must be one of {sorted(allowed)}")
    return normalized


def _validate_metric(value: str) -> str:
    normalized = str(value).lower().replace("_", "-")
    aliases = {
        "l2": "sqeuclidean",
        "euclidean": "sqeuclidean",
        "squared-l2": "sqeuclidean",
        "spherical": "cosine",
        "angular": "cosine",
        "cos": "cosine",
        "cosine-sim": "cosine",
        "cosine-similarity": "cosine",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"sqeuclidean", "cosine"}:
        raise ValueError(
            "metric must be one of 'l2'/'euclidean' or 'cosine'/'cosine-similarity'"
        )
    return normalized


def _validate_init(value: str) -> str:
    normalized = str(value).lower().replace("_", "-")
    aliases = {
        "farthest": "farthest-first",
        "deterministic": "farthest-first",
        "k-means++": "kmeans++",
        "pq-kmeans++": "kmeans++",
        "pq-kmeans-plus-plus": "kmeans++",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"farthest-first", "kmeans++", "random"}:
        raise ValueError("init must be one of 'farthest_first', 'kmeans++', or 'random'")
    return normalized


def _validate_training_sample(value: str) -> str:
    normalized = str(value).lower().replace("_", "-")
    aliases = {
        "linspace": "even",
        "evenly-spaced": "even",
        "deterministic": "random",
        "rng": "random",
        "uniform": "random",
        "uniform-random": "random",
        "coreset": "lightweight-coreset",
        "lightweight": "lightweight-coreset",
        "lightweight-coreset-sampling": "lightweight-coreset",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"random", "even", "lightweight-coreset"}:
        raise ValueError("training_sample must be one of 'random', 'even', or 'lightweight_coreset'")
    return normalized


def _validate_clusterer_algorithm(value: str) -> str:
    normalized = str(value).strip().lower().replace("_", "-")
    normalized = _CLUSTERER_ALGORITHM_ALIASES.get(normalized, normalized)
    concrete = set(_CLUSTERER_ALGORITHM_DESCRIPTIONS)
    if normalized.startswith("quality+hybrid-l"):
        suffix = normalized.removeprefix("quality+hybrid-l")
        if suffix.isdigit() and int(suffix) in _SUPPORTED_HYBRID_TOP_L:
            return f"quality+hybrid-L{int(suffix)}"
        pq4_suffix = "+pq4-fastscan-lut-cluster"
        if suffix.endswith(pq4_suffix):
            top_l = suffix.removesuffix(pq4_suffix)
            if top_l.isdigit() and int(top_l) in _SUPPORTED_PQ4_HYBRID_TOP_L:
                return f"quality+hybrid-L{int(top_l)}+pq4-fastscan-lut-cluster"
    if normalized not in concrete:
        raise ValueError(
            "algorithm must be 'auto' or a name returned by clostera.available_algorithms()"
        )
    return normalized


def _encode_array_in_batches(
    encoder_core: object,
    data: object,
    *,
    code_width: int,
    batch_rows: int,
    output_path: PathLike | None = None,
    normalize: bool = False,
) -> np.ndarray:
    matrix = np.asarray(data)
    if matrix.ndim != 2:
        raise ValueError("expected a 2D matrix of vectors")

    rows, _ = matrix.shape
    if output_path is None:
        encoded: np.ndarray = np.empty((rows, code_width), dtype=np.uint8)
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        encoded = np.memmap(output_path, mode="w+", dtype=np.uint8, shape=(rows, code_width))

    for start in range(0, rows, batch_rows):
        end = min(start + batch_rows, rows)
        batch = (
            normalize_float32_rows(matrix[start:end])
            if normalize
            else as_float32_matrix(matrix[start:end])
        )
        encoded[start:end] = encoder_core.encode(batch)

    return encoded


def _divisors(value: int) -> list[int]:
    divisors: list[int] = []
    limit = math.isqrt(value)
    for candidate in range(1, limit + 1):
        if value % candidate != 0:
            continue
        divisors.append(candidate)
        partner = value // candidate
        if partner != candidate:
            divisors.append(partner)
    return divisors


def _infer_num_subquantizers(dim: int) -> int:
    if dim <= 0:
        raise ValueError("input dimensionality must be positive")

    target_subdim = math.sqrt(dim)
    min_subdim = max(1, (dim + 127) // 128)
    if dim >= 16:
        min_subdim = max(min_subdim, 4)

    candidate_subdims = [value for value in _divisors(dim) if value >= min_subdim]
    if not candidate_subdims:
        candidate_subdims = _divisors(dim)

    chosen_subdim = min(candidate_subdims, key=lambda value: (abs(value - target_subdim), -value))
    return dim // chosen_subdim


def _recommend_train_rows_for_budget(
    *,
    desired_rows: int,
    dim: int,
    max_ram_bytes: int,
    opq_iterations: int,
) -> int:
    bytes_per_scalar = np.dtype(np.float32).itemsize
    fixed_bytes = 0
    row_multiplier = 2
    if opq_iterations > 0:
        fixed_bytes = dim * dim * bytes_per_scalar * 2
        row_multiplier = 4

    available_bytes = max_ram_bytes - fixed_bytes
    bytes_per_row = dim * bytes_per_scalar * row_multiplier
    if available_bytes < bytes_per_row:
        return 0
    return min(desired_rows, max(1, available_bytes // bytes_per_row))


def _adaptive_training_sample_rows(
    *,
    row_count: int,
    dim: int,
    num_subquantizers: int,
    codebook_size: int,
    opq_iterations: int,
) -> int:
    row_count = int(row_count)
    if row_count <= 0:
        raise ValueError("row_count must be positive")
    if row_count <= 4_096:
        return row_count

    # Each sampled row trains every subspace, so sample size should scale
    # strongly with codebook_size and only weakly with the number of subspaces.
    # A raw percentage is unstable across 20k-row and 10M-row datasets.
    m_factor = min(2.0, max(1.0, math.sqrt(max(1, int(num_subquantizers)) / 16.0)))
    if codebook_size <= 16:
        points_per_codeword = 512
    elif codebook_size <= 64:
        points_per_codeword = 192
    else:
        points_per_codeword = 64
    target = codebook_size * points_per_codeword * m_factor
    if opq_iterations > 0:
        target *= 1.25
    if dim >= 1024:
        target *= 1.25

    recommended = int(math.ceil(target / 1024.0) * 1024)
    recommended = max(4_096, min(65_536, recommended))
    if row_count <= recommended * 2:
        return row_count
    return min(row_count, recommended)


def _select_pareto_auto_mode_v2(row_count: int, dim: int, k: int, metric: str) -> str:
    """Benchmark-derived high-level auto selector.

    The rule uses only static problem shape: number of vectors, dimensionality,
    requested K, and objective metric. It intentionally does not inspect labels,
    objectives, or a calibration sample.
    """
    row_count = int(row_count)
    dim = int(dim)
    k = int(k)
    metric = _validate_metric(metric)

    if row_count <= 4_096:
        if k <= 8:
            return "clostera-dense-exact-nredo"
        if 32 < k <= 200:
            return "clostera-dense-exact-random"
        return "clostera-dense-exact-row"

    if row_count >= 10_000_000 and dim <= 256:
        if metric == "sqeuclidean" and 32 <= k <= 64:
            return "quality+adc+nredo"
        if metric == "cosine" and k == 64:
            return "clostera-default"
        if 32 <= k <= 128:
            return "clostera-dense-exact-nredo"

    if metric == "sqeuclidean" and k <= 2:
        return "quality+adc+coreset"

    if k <= 8:
        return "clostera-dense-exact-nredo"

    if row_count <= 100_000 and dim >= 512 and k == 10:
        return "clostera-fastest"

    if 500_000 <= row_count <= 1_000_000 and dim == 384 and metric == "cosine" and k <= 32:
        return "quality+hybrid-L4+pq4-fastscan-lut-cluster"

    if 500_000 <= row_count <= 1_000_000 and dim == 384 and metric == "sqeuclidean" and k == 14:
        return "clostera-dense-exact-random"

    if 100_000 <= row_count <= 200_000 and dim == 384 and metric == "sqeuclidean" and k == 64:
        return "clostera-dense-exact-row"

    if dim <= 128 and k >= 256:
        return "quality+hybrid-L16"

    if 32 < k <= 200:
        return "clostera-dense-exact-random"

    return "clostera-dense-exact-row"


def _scaled_num_subquantizers(dim: int, base_m: int, factor: int) -> int:
    requested = int(base_m) * max(1, int(factor))
    if requested > 0 and int(dim) % requested == 0:
        return requested
    return int(base_m)


class PQEncoder:
    def __init__(
        self,
        *,
        num_subquantizers: int | None = None,
        codebook_size: int = 256,
        iterations: int = 20,
        seed: int = 0,
        opq_iterations: int = 0,
        metric: str = "sqeuclidean",
        training_sample: str = "random",
    ) -> None:
        self._requested_num_subquantizers = None if num_subquantizers is None else int(num_subquantizers)
        self._resolved_num_subquantizers = self._requested_num_subquantizers
        self._resolved_dim: int | None = None
        self._codebook_size = int(codebook_size)
        self._iterations = int(iterations)
        self._seed = int(seed)
        self._opq_iterations = int(opq_iterations)
        self._metric = _validate_metric(metric)
        self._training_sample = _validate_training_sample(training_sample)
        self._core: _RustProductQuantizer | None = None
        self._is_fitted = False
        if self._requested_num_subquantizers is not None:
            self._core = self._build_core(self._requested_num_subquantizers)

    @classmethod
    def from_codewords(
        cls,
        codewords: np.ndarray,
        *,
        rotation: np.ndarray | None = None,
        iterations: int = 20,
        seed: int = 0,
        opq_iterations: int = 0,
        metric: str = "sqeuclidean",
        training_sample: str = "random",
    ) -> "PQEncoder":
        instance = cls.__new__(cls)
        codewords_array = np.ascontiguousarray(codewords, dtype=np.float32)
        rotation_array = None if rotation is None else np.ascontiguousarray(rotation, dtype=np.float32)
        instance._requested_num_subquantizers = int(codewords_array.shape[0])
        instance._resolved_num_subquantizers = int(codewords_array.shape[0])
        instance._resolved_dim = int(codewords_array.shape[0] * codewords_array.shape[2])
        instance._codebook_size = int(codewords_array.shape[1])
        instance._iterations = int(iterations)
        instance._seed = int(seed)
        instance._opq_iterations = int(opq_iterations)
        instance._metric = _validate_metric(metric)
        instance._training_sample = _validate_training_sample(training_sample)
        instance._is_fitted = True
        instance._core = _RustProductQuantizer.from_codewords(
            codewords_array,
            rotation_array,
            iterations,
            seed,
            opq_iterations,
        )
        return instance

    def fit(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None = None,
        batch_size: int = 65_536,
        train_rows: int | None = None,
        max_ram_bytes: int | None = None,
    ) -> "PQEncoder":
        sample_weight: np.ndarray | None = None
        if is_path_like(data):
            dim = parquet_vector_width(data, column=parquet_column, batch_size=min(batch_size, 1024))
            resolved_m = self._resolved_num_subquantizers or self._requested_num_subquantizers or _infer_num_subquantizers(dim)
            default_rows = _adaptive_training_sample_rows(
                row_count=parquet_num_rows(data),
                dim=dim,
                num_subquantizers=resolved_m,
                codebook_size=self.codebook_size,
                opq_iterations=self.opq_iterations,
            )
            effective_train_rows = train_rows or default_rows
            effective_batch_size = batch_size
            if max_ram_bytes is not None:
                if train_rows is None:
                    effective_train_rows = _recommend_train_rows_for_budget(
                        desired_rows=effective_train_rows,
                        dim=dim,
                        max_ram_bytes=max_ram_bytes,
                        opq_iterations=self.opq_iterations,
                    )
                    if effective_train_rows == 0:
                        raise ValueError(
                            "max_ram_bytes is too small for even one training row with the requested dimensionality"
                        )
                fit_peak_bytes = estimate_training_peak_bytes(
                    train_rows=effective_train_rows,
                    dim=dim,
                    opq_iterations=self.opq_iterations,
                )
                if fit_peak_bytes > max_ram_bytes:
                    raise ValueError(
                        "training sample and OPQ workspace exceed max_ram_bytes; reduce train_rows or increase the RAM budget"
                    )
                sample_bytes = effective_train_rows * dim * np.dtype(np.float32).itemsize
                effective_batch_size = min(
                    batch_size,
                    recommend_encode_batch_rows(
                        dim=dim,
                        code_width=0,
                        max_ram_bytes=max_ram_bytes,
                        resident_output_bytes=sample_bytes,
                        has_rotation=False,
                    ),
                )
            if self._training_sample == "random":
                train_matrix = random_sample_parquet_rows(
                    data,
                    train_rows=effective_train_rows,
                    seed=self._seed,
                    column=parquet_column,
                    batch_size=effective_batch_size,
                )
            else:
                train_matrix = sample_parquet_rows(
                    data,
                    train_rows=effective_train_rows,
                    column=parquet_column,
                    batch_size=effective_batch_size,
                )
        else:
            matrix = np.asarray(data)
            if matrix.ndim != 2:
                raise ValueError("expected a 2D matrix of vectors")
            resolved_m = self._resolved_num_subquantizers or self._requested_num_subquantizers or _infer_num_subquantizers(matrix.shape[1])
            default_rows = _adaptive_training_sample_rows(
                row_count=matrix.shape[0],
                dim=matrix.shape[1],
                num_subquantizers=resolved_m,
                codebook_size=self.codebook_size,
                opq_iterations=self.opq_iterations,
            )
            effective_train_rows = train_rows or default_rows
            effective_train_rows = min(effective_train_rows, matrix.shape[0])
            if max_ram_bytes is not None:
                if train_rows is None:
                    effective_train_rows = _recommend_train_rows_for_budget(
                        desired_rows=effective_train_rows,
                        dim=matrix.shape[1],
                        max_ram_bytes=max_ram_bytes,
                        opq_iterations=self.opq_iterations,
                    )
                    if effective_train_rows == 0:
                        raise ValueError(
                            "max_ram_bytes is too small for even one training row with the requested dimensionality"
                        )
                fit_peak_bytes = estimate_training_peak_bytes(
                    train_rows=effective_train_rows,
                    dim=matrix.shape[1],
                    opq_iterations=self.opq_iterations,
                )
                if fit_peak_bytes > max_ram_bytes:
                    raise ValueError(
                        "training sample and OPQ workspace exceed max_ram_bytes; reduce train_rows or increase the RAM budget"
                    )
            if effective_train_rows == matrix.shape[0]:
                train_matrix = as_float32_matrix(matrix)
            elif self._training_sample == "lightweight-coreset":
                train_matrix, sample_weight = lightweight_coreset_sample_array(
                    matrix,
                    train_rows=effective_train_rows,
                    seed=self._seed,
                )
            elif self._training_sample == "random":
                train_matrix = random_sample_array_rows(
                    matrix,
                    train_rows=effective_train_rows,
                    seed=self._seed,
                )
            else:
                train_matrix = sample_array_rows(matrix, train_rows=effective_train_rows)
        train_matrix = self._prepare_vectors(train_matrix)
        self._ensure_core_for_dim(train_matrix.shape[1])
        core = self._require_initialized_core()
        if sample_weight is None:
            core.fit(train_matrix)
        else:
            core.fit_weighted(train_matrix, np.ascontiguousarray(sample_weight, dtype=np.float32))
        self._is_fitted = True
        return self

    def transform(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None = None,
        batch_size: int = 65_536,
        output_path: PathLike | None = None,
        max_ram_bytes: int | None = None,
    ) -> np.ndarray:
        core = self._require_core()
        if is_path_like(data):
            effective_batch_size = batch_size
            resident_output_bytes = 0
            if max_ram_bytes is not None:
                total_rows = parquet_num_rows(data)
                dim = parquet_vector_width(data, column=parquet_column, batch_size=min(batch_size, 1024))
                resident_output_bytes = 0 if output_path is not None else total_rows * self.num_subquantizers
                if output_path is None and resident_output_bytes > max_ram_bytes:
                    raise ValueError(
                        "encoded codes would exceed max_ram_bytes in memory; pass output_path or use PQKMeans.fit/fit_predict with max_ram_bytes"
                    )
                effective_batch_size = min(
                    batch_size,
                    recommend_encode_batch_rows(
                        dim=dim,
                        code_width=self.num_subquantizers,
                        max_ram_bytes=max_ram_bytes,
                        resident_output_bytes=resident_output_bytes,
                        has_rotation=self.rotation is not None,
                    ),
                )
            return encode_parquet(
                core,
                data,
                code_width=self.num_subquantizers,
                output_path=output_path,
                column=parquet_column,
                batch_size=effective_batch_size,
                normalize=self._metric == "cosine",
            )
        if max_ram_bytes is None:
            return core.encode(self._prepare_vectors(data))

        matrix = np.asarray(data)
        if matrix.ndim != 2:
            raise ValueError("expected a 2D matrix of vectors")
        rows, dim = matrix.shape
        resident_output_bytes = 0 if output_path is not None else rows * self.num_subquantizers
        if output_path is None and resident_output_bytes > max_ram_bytes:
            raise ValueError(
                "encoded codes would exceed max_ram_bytes in memory; pass output_path or use PQKMeans.fit/fit_predict with max_ram_bytes"
            )
        effective_batch_rows = min(
            batch_size,
            recommend_encode_batch_rows(
                dim=dim,
                code_width=self.num_subquantizers,
                max_ram_bytes=max_ram_bytes,
                resident_output_bytes=resident_output_bytes,
                has_rotation=self.rotation is not None,
            ),
        )
        return _encode_array_in_batches(
            core,
            matrix,
            code_width=self.num_subquantizers,
            batch_rows=effective_batch_rows,
            output_path=output_path,
            normalize=self._metric == "cosine",
        )

    def fit_transform(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None = None,
        batch_size: int = 65_536,
        train_rows: int | None = None,
        output_path: PathLike | None = None,
        max_ram_bytes: int | None = None,
    ) -> np.ndarray:
        self.fit(
            data,
            parquet_column=parquet_column,
            batch_size=batch_size,
            train_rows=train_rows,
            max_ram_bytes=max_ram_bytes,
        )
        return self.transform(
            data,
            parquet_column=parquet_column,
            batch_size=batch_size,
            output_path=output_path,
            max_ram_bytes=max_ram_bytes,
        )

    def inverse_transform(self, codes: np.ndarray) -> np.ndarray:
        return self._require_core().decode(as_code_matrix(codes, self.num_subquantizers))

    @property
    def codewords(self) -> np.ndarray:
        return self._require_core().codewords

    @property
    def num_subquantizers(self) -> int:
        if self._resolved_num_subquantizers is None:
            raise ValueError(
                "num_subquantizers is not resolved before fit; specify it explicitly or call fit first"
            )
        return self._resolved_num_subquantizers

    @property
    def codebook_size(self) -> int:
        return self._codebook_size

    @property
    def iterations(self) -> int:
        return self._iterations

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def subdim(self) -> int:
        return self._require_core().subdim

    @property
    def rotation(self) -> np.ndarray | None:
        if self._core is None or not self._is_fitted:
            return None
        return self._core.rotation

    @property
    def opq_iterations(self) -> int:
        return self._opq_iterations

    @property
    def metric(self) -> str:
        return self._metric

    @property
    def training_sample(self) -> str:
        return self._training_sample

    def __getstate__(self) -> dict[str, Any]:
        return {
            "codewords": self.codewords,
            "rotation": self.rotation,
            "iterations": self.iterations,
            "seed": self.seed,
            "opq_iterations": self.opq_iterations,
            "metric": self.metric,
            "training_sample": self.training_sample,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        codewords = np.ascontiguousarray(state["codewords"], dtype=np.float32)
        rotation = None if state["rotation"] is None else np.ascontiguousarray(state["rotation"], dtype=np.float32)
        self._requested_num_subquantizers = int(codewords.shape[0])
        self._resolved_num_subquantizers = int(codewords.shape[0])
        self._resolved_dim = int(codewords.shape[0] * codewords.shape[2])
        self._codebook_size = int(codewords.shape[1])
        self._iterations = int(state["iterations"])
        self._seed = int(state["seed"])
        self._opq_iterations = int(state.get("opq_iterations", 0))
        self._metric = _validate_metric(state.get("metric", "sqeuclidean"))
        self._training_sample = _validate_training_sample(state.get("training_sample", "even"))
        self._is_fitted = True
        self._core = _RustProductQuantizer.from_codewords(
            codewords,
            rotation,
            self._iterations,
            self._seed,
            self._opq_iterations,
        )

    def _build_core(self, num_subquantizers: int) -> _RustProductQuantizer:
        return _RustProductQuantizer(
            num_subquantizers,
            self._codebook_size,
            self._iterations,
            self._seed,
            self._opq_iterations,
        )

    def _prepare_vectors(self, data: object) -> np.ndarray:
        if self._metric == "cosine":
            return normalize_float32_rows(data)
        return as_float32_matrix(data)

    def _ensure_core_for_dim(self, dim: int) -> None:
        if self._requested_num_subquantizers is not None:
            num_subquantizers = self._requested_num_subquantizers
        elif self._resolved_dim == dim and self._resolved_num_subquantizers is not None:
            num_subquantizers = self._resolved_num_subquantizers
        else:
            num_subquantizers = _infer_num_subquantizers(dim)

        if self._core is None or self._core.num_subquantizers != num_subquantizers:
            self._core = self._build_core(num_subquantizers)
            self._is_fitted = False
        self._resolved_num_subquantizers = num_subquantizers
        self._resolved_dim = dim

    def _require_core(self) -> _RustProductQuantizer:
        if self._core is None or not self._is_fitted:
            raise ValueError("encoder is not trained; call fit before transform, decode, or model inspection")
        return self._core

    def _require_initialized_core(self) -> _RustProductQuantizer:
        if self._core is None:
            raise ValueError("encoder core is not initialized")
        return self._core


class OPQEncoder(PQEncoder):
    def __init__(
        self,
        *,
        num_subquantizers: int | None = None,
        codebook_size: int = 256,
        iterations: int = 20,
        seed: int = 0,
        opq_iterations: int = 3,
        metric: str = "sqeuclidean",
        training_sample: str = "random",
    ) -> None:
        super().__init__(
            num_subquantizers=num_subquantizers,
            codebook_size=codebook_size,
            iterations=iterations,
            seed=seed,
            opq_iterations=opq_iterations,
            metric=metric,
            training_sample=training_sample,
        )

    @classmethod
    def from_codewords(
        cls,
        codewords: np.ndarray,
        *,
        rotation: np.ndarray | None = None,
        iterations: int = 20,
        seed: int = 0,
        opq_iterations: int = 3,
        metric: str = "sqeuclidean",
        training_sample: str = "random",
    ) -> "OPQEncoder":
        return super().from_codewords(
            codewords,
            rotation=rotation,
            iterations=iterations,
            seed=seed,
            opq_iterations=opq_iterations,
            metric=metric,
            training_sample=training_sample,
        )


class PQKMeans:
    def __init__(
        self,
        *,
        encoder: PQEncoder,
        k: int,
        iterations: int = 20,
        seed: int = 0,
        verbose: bool = False,
        lookup_table_bytes: int = DEFAULT_LOOKUP_TABLE_BYTES,
        quality_mode: str = "compressed",
        refine_exact_top_l: int = 4,
        init: str = "farthest_first",
        nredo: int = 1,
        early_stopping: bool = False,
        metric: str = "sqeuclidean",
    ) -> None:
        self.encoder = encoder
        self._metric = _validate_metric(metric)
        if self.encoder.metric != self._metric:
            raise ValueError("PQKMeans metric must match the encoder metric")
        if k is None:
            raise ValueError("k must be supplied; automatic K selection is not enabled")
        self._requested_k = int(k)
        if self._requested_k <= 0:
            raise ValueError("k must be greater than zero")
        self._iterations = int(iterations)
        self._seed = int(seed)
        self._verbose = bool(verbose)
        self._lookup_table_bytes = int(lookup_table_bytes)
        self._quality_mode = _validate_quality_mode(quality_mode)
        self._refine_exact_top_l = int(refine_exact_top_l)
        if self._refine_exact_top_l <= 0:
            raise ValueError("refine_exact_top_l must be greater than zero")
        self._init = _validate_init(init)
        self._nredo = int(nredo)
        if self._nredo <= 0:
            raise ValueError("nredo must be greater than zero")
        self._early_stopping = bool(early_stopping)
        self._fitted_quality_mode: str | None = None
        self._selected_k: int = self._requested_k
        self._core: _RustPQKMeans | None = None
        if self.encoder._is_fitted:
            self._core = self._make_core(self._requested_k)

    def fit(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None = None,
        batch_size: int = 65_536,
        codes_output_path: PathLike | None = None,
        max_ram_bytes: int | None = None,
    ) -> "PQKMeans":
        codes, temporary_path, raw_vectors = self._coerce_fit_inputs(
            data,
            parquet_column=parquet_column,
            batch_size=batch_size,
            output_path=codes_output_path,
            max_ram_bytes=max_ram_bytes,
        )
        try:
            self._prepare_core_for_fit(codes)
            self._fit_core(codes, raw_vectors)
        finally:
            if temporary_path is not None:
                _cleanup_temporary_codes(codes, temporary_path)
        return self

    def fit_predict(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None = None,
        batch_size: int = 65_536,
        codes_output_path: PathLike | None = None,
        max_ram_bytes: int | None = None,
    ) -> np.ndarray:
        codes, temporary_path, raw_vectors = self._coerce_fit_inputs(
            data,
            parquet_column=parquet_column,
            batch_size=batch_size,
            output_path=codes_output_path,
            max_ram_bytes=max_ram_bytes,
        )
        try:
            self._prepare_core_for_fit(codes)
            return self._fit_predict_core(codes, raw_vectors)
        finally:
            if temporary_path is not None:
                _cleanup_temporary_codes(codes, temporary_path)

    def fit_transform(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None = None,
        batch_size: int = 65_536,
        codes_output_path: PathLike | None = None,
        max_ram_bytes: int | None = None,
    ) -> np.ndarray:
        return self.fit_predict(
            data,
            parquet_column=parquet_column,
            batch_size=batch_size,
            codes_output_path=codes_output_path,
            max_ram_bytes=max_ram_bytes,
        )

    def predict(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None = None,
        batch_size: int = 65_536,
        codes_output_path: PathLike | None = None,
        max_ram_bytes: int | None = None,
    ) -> np.ndarray:
        core = self._require_core()
        codes, temporary_path, raw_vectors = self._coerce_predict_inputs(
            data,
            parquet_column=parquet_column,
            batch_size=batch_size,
            output_path=codes_output_path,
            max_ram_bytes=max_ram_bytes,
        )
        try:
            if self._fitted_quality_mode == "hybrid" and raw_vectors is not None:
                return core.predict_hybrid(codes, raw_vectors, self._refine_exact_top_l)
            if self._fitted_quality_mode in {"adc", "hybrid"}:
                return core.predict_adc(codes)
            return core.predict(codes)
        finally:
            if temporary_path is not None:
                _cleanup_temporary_codes(codes, temporary_path)

    def transform(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None = None,
        batch_size: int = 65_536,
        codes_output_path: PathLike | None = None,
        max_ram_bytes: int | None = None,
    ) -> np.ndarray:
        return self.predict(
            data,
            parquet_column=parquet_column,
            batch_size=batch_size,
            codes_output_path=codes_output_path,
            max_ram_bytes=max_ram_bytes,
        )

    @property
    def labels_(self) -> np.ndarray:
        return self._require_core().labels

    @property
    def cluster_centers_(self) -> np.ndarray:
        return self._require_core().cluster_centers

    @property
    def encoded_centers_(self) -> np.ndarray:
        return self.cluster_centers_

    @property
    def dense_centers_(self) -> np.ndarray:
        core = self._require_core()
        try:
            return core.dense_cluster_centers
        except ValueError:
            return self.encoder.inverse_transform(core.cluster_centers)

    @property
    def inertia_history_(self) -> np.ndarray:
        return self._require_core().inertia_history

    @property
    def quality_mode(self) -> str:
        return self._quality_mode

    @property
    def metric(self) -> str:
        return self._metric

    @property
    def fitted_quality_mode_(self) -> str | None:
        return self._fitted_quality_mode

    @property
    def k(self) -> int:
        if self._core is not None:
            return self._core.k
        return self._selected_k

    @property
    def iterations(self) -> int:
        if self._core is not None:
            return self._core.iterations
        return self._iterations

    @property
    def seed(self) -> int:
        if self._core is not None:
            return self._core.seed
        return self._seed

    @property
    def verbose(self) -> bool:
        if self._core is not None:
            return self._core.verbose
        return self._verbose

    @property
    def lookup_table_bytes(self) -> int:
        if self._core is not None:
            return self._core.lookup_table_bytes
        return self._lookup_table_bytes

    @property
    def selected_k_(self) -> int:
        return self._selected_k

    @property
    def k_selection_(self) -> None:
        return None

    def __getstate__(self) -> dict[str, Any]:
        dense_centers = None
        if self._core is not None and self._fitted_quality_mode in {"adc", "hybrid"}:
            dense_centers = self.dense_centers_
        return {
            "encoder": self.encoder,
            "k": self.k,
            "iterations": self.iterations,
            "seed": self.seed,
            "verbose": self.verbose,
            "lookup_table_bytes": self.lookup_table_bytes,
            "requested_k": self._requested_k,
            "selected_k": self._selected_k,
            "quality_mode": self._quality_mode,
            "fitted_quality_mode": self._fitted_quality_mode,
            "refine_exact_top_l": self._refine_exact_top_l,
            "init": self._init,
            "nredo": self._nredo,
            "early_stopping": self._early_stopping,
            "metric": self._metric,
            "cluster_centers": self.cluster_centers_,
            "dense_centers": dense_centers,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.encoder = state["encoder"]
        self._requested_k = state.get("requested_k", state["k"])
        self._selected_k = state.get("selected_k", state["k"])
        self._iterations = state["iterations"]
        self._seed = state["seed"]
        self._verbose = state["verbose"]
        self._lookup_table_bytes = state["lookup_table_bytes"]
        self._quality_mode = _validate_quality_mode(state.get("quality_mode", "compressed"))
        self._fitted_quality_mode = state.get("fitted_quality_mode")
        self._refine_exact_top_l = int(state.get("refine_exact_top_l", 4))
        self._init = _validate_init(state.get("init", "farthest_first"))
        self._nredo = int(state.get("nredo", 1))
        self._early_stopping = bool(state.get("early_stopping", False))
        self._metric = _validate_metric(
            state.get("metric", getattr(self.encoder, "metric", "sqeuclidean"))
        )
        if self.encoder.metric != self._metric:
            raise ValueError("serialized PQKMeans metric does not match the encoder metric")
        self._core = self._make_core(int(state["k"]))
        dense_centers = state.get("dense_centers")
        if dense_centers is None:
            self._core.set_cluster_centers(
                np.ascontiguousarray(state["cluster_centers"], dtype=np.uint8)
            )
        else:
            self._core.set_dense_cluster_centers(
                np.ascontiguousarray(dense_centers, dtype=np.float32)
            )

    def _coerce_fit_inputs(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None,
        batch_size: int,
        output_path: PathLike | None,
        max_ram_bytes: int | None,
    ) -> tuple[np.ndarray, Path | None, np.ndarray | None]:
        raw_vectors = self._raw_vectors_for_exact_refine(data)
        if raw_vectors is None:
            codes, temporary_path = self._coerce_codes_with_optional_tempfile(
                data,
                parquet_column=parquet_column,
                batch_size=batch_size,
                output_path=output_path,
                max_ram_bytes=max_ram_bytes,
            )
            return codes, temporary_path, None

        temporary_path: Path | None = None
        effective_output_path = output_path
        if max_ram_bytes is not None and effective_output_path is None:
            temporary_path = _temporary_codes_path()
            effective_output_path = temporary_path
        codes = self.encoder.transform(
            raw_vectors,
            batch_size=batch_size,
            output_path=effective_output_path,
            max_ram_bytes=max_ram_bytes,
        )
        return codes, temporary_path, raw_vectors

    def _coerce_predict_inputs(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None,
        batch_size: int,
        output_path: PathLike | None,
        max_ram_bytes: int | None,
    ) -> tuple[np.ndarray, Path | None, np.ndarray | None]:
        raw_vectors = self._raw_vectors_for_exact_refine(data)
        if raw_vectors is None:
            codes, temporary_path = self._coerce_codes_with_optional_tempfile(
                data,
                parquet_column=parquet_column,
                batch_size=batch_size,
                output_path=output_path,
                max_ram_bytes=max_ram_bytes,
            )
            return codes, temporary_path, None

        temporary_path: Path | None = None
        effective_output_path = output_path
        if max_ram_bytes is not None and effective_output_path is None:
            temporary_path = _temporary_codes_path()
            effective_output_path = temporary_path
        codes = self.encoder.transform(
            raw_vectors,
            batch_size=batch_size,
            output_path=effective_output_path,
            max_ram_bytes=max_ram_bytes,
        )
        return codes, temporary_path, raw_vectors

    def _raw_vectors_for_exact_refine(self, data: np.ndarray | PathLike) -> np.ndarray | None:
        if is_path_like(data):
            return None
        array = np.asarray(data)
        if (
            array.ndim == 2
            and array.shape[1] == self.encoder.num_subquantizers
            and np.issubdtype(array.dtype, np.integer)
        ):
            return None
        if array.ndim != 2:
            return None
        if np.issubdtype(array.dtype, np.integer):
            return None
        raw_vectors = as_float32_matrix(array)
        if self._metric == "cosine":
            return normalize_float32_rows(raw_vectors)
        return raw_vectors

    def _resolve_quality_mode_for_fit(self, raw_vectors: np.ndarray | None) -> str:
        if self._quality_mode == "auto":
            return "hybrid" if raw_vectors is not None else "adc"
        if self._quality_mode == "hybrid" and raw_vectors is None:
            raise ValueError("quality_mode='hybrid' requires raw float vectors in memory")
        return self._quality_mode

    def _fit_core(self, codes: np.ndarray, raw_vectors: np.ndarray | None) -> None:
        mode = self._resolve_quality_mode_for_fit(raw_vectors)
        if self._nredo == 1:
            core = self._require_core()
            self._fit_core_once(core, mode, codes, raw_vectors)
            self._fitted_quality_mode = mode
            return

        best_core: _RustPQKMeans | None = None
        best_objective = float("inf")
        for redo in range(self._nredo):
            core = self._make_core(self._require_selected_k(), seed=self._seed + redo)
            self._fit_core_once(core, mode, codes, raw_vectors)
            objective = self._final_objective(core)
            if best_core is None or objective < best_objective:
                best_objective = objective
                best_core = core
        self._core = best_core
        self._fitted_quality_mode = mode

    def _fit_core_once(
        self,
        core: _RustPQKMeans,
        mode: str,
        codes: np.ndarray,
        raw_vectors: np.ndarray | None,
    ) -> None:
        if mode == "compressed":
            core.fit(codes)
        elif mode == "adc":
            core.fit_adc(codes)
        elif mode == "hybrid":
            if raw_vectors is None:
                raise ValueError("quality_mode='hybrid' requires raw float vectors in memory")
            core.fit_hybrid(codes, raw_vectors, self._refine_exact_top_l)
        else:  # pragma: no cover - guarded by validation
            raise ValueError(f"unsupported quality_mode {mode!r}")

    def _fit_predict_core(self, codes: np.ndarray, raw_vectors: np.ndarray | None) -> np.ndarray:
        mode = self._resolve_quality_mode_for_fit(raw_vectors)
        if self._nredo == 1:
            core = self._require_core()
            labels = self._fit_predict_core_once(core, mode, codes, raw_vectors)
            self._fitted_quality_mode = mode
            return labels

        best_core: _RustPQKMeans | None = None
        best_labels: np.ndarray | None = None
        best_objective = float("inf")
        for redo in range(self._nredo):
            core = self._make_core(self._require_selected_k(), seed=self._seed + redo)
            labels = self._fit_predict_core_once(core, mode, codes, raw_vectors)
            objective = self._final_objective(core)
            if best_core is None or objective < best_objective:
                best_objective = objective
                best_core = core
                best_labels = labels
        self._core = best_core
        self._fitted_quality_mode = mode
        if best_labels is None:  # pragma: no cover - nredo validation prevents this
            raise ValueError("nredo must be greater than zero")
        return best_labels

    def _fit_predict_core_once(
        self,
        core: _RustPQKMeans,
        mode: str,
        codes: np.ndarray,
        raw_vectors: np.ndarray | None,
    ) -> np.ndarray:
        if mode == "compressed":
            labels = core.fit_predict(codes)
        elif mode == "adc":
            labels = core.fit_predict_adc(codes)
        elif mode == "hybrid":
            if raw_vectors is None:
                raise ValueError("quality_mode='hybrid' requires raw float vectors in memory")
            labels = core.fit_predict_hybrid(codes, raw_vectors, self._refine_exact_top_l)
        else:  # pragma: no cover - guarded by validation
            raise ValueError(f"unsupported quality_mode {mode!r}")
        return labels

    def _coerce_codes_with_optional_tempfile(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None,
        batch_size: int,
        output_path: PathLike | None,
        max_ram_bytes: int | None,
    ) -> tuple[np.ndarray, Path | None]:
        temporary_path: Path | None = None
        effective_output_path = output_path
        if (
            max_ram_bytes is not None
            and effective_output_path is None
            and not _looks_like_code_matrix(data, self.encoder.num_subquantizers)
        ):
            temporary_path = _temporary_codes_path()
            effective_output_path = temporary_path

        codes = self._coerce_codes(
            data,
            parquet_column=parquet_column,
            batch_size=batch_size,
            output_path=effective_output_path,
            max_ram_bytes=max_ram_bytes,
        )
        return codes, temporary_path

    def _coerce_codes(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None,
        batch_size: int,
        output_path: PathLike | None,
        max_ram_bytes: int | None,
    ) -> np.ndarray:
        if is_path_like(data):
            return self.encoder.transform(
                data,
                parquet_column=parquet_column,
                batch_size=batch_size,
                output_path=output_path,
                max_ram_bytes=max_ram_bytes,
            )

        array = np.asarray(data)
        if (
            array.ndim == 2
            and array.shape[1] == self.encoder.num_subquantizers
            and np.issubdtype(array.dtype, np.integer)
        ):
            return as_code_matrix(array, self.encoder.num_subquantizers)

        return self.encoder.transform(
            array,
            batch_size=batch_size,
            output_path=output_path,
            max_ram_bytes=max_ram_bytes,
        )

    def _make_core(self, k: int, *, seed: int | None = None) -> _RustPQKMeans:
        return _RustPQKMeans(
            np.ascontiguousarray(self.encoder.codewords, dtype=np.float32),
            int(k),
            self._iterations,
            self._seed if seed is None else int(seed),
            self._verbose,
            self._lookup_table_bytes,
            None if self.encoder.rotation is None else np.ascontiguousarray(self.encoder.rotation, dtype=np.float32),
            self._init,
            self._early_stopping,
            self._metric == "cosine",
        )

    def _require_core(self) -> _RustPQKMeans:
        if self._core is None:
            raise ValueError("cluster centers are not initialized; call fit before predict or model inspection")
        return self._core

    def _require_selected_k(self) -> int:
        if self._selected_k is None:
            raise ValueError("k has not been selected")
        return self._selected_k

    @staticmethod
    def _final_objective(core: _RustPQKMeans) -> float:
        history = core.inertia_history
        if len(history) == 0:
            return float("inf")
        return float(history[-1])

    def _prepare_core_for_fit(self, codes: np.ndarray) -> None:
        if self._requested_k > codes.shape[0]:
            raise ValueError("k cannot exceed the number of input vectors")
        self._selected_k = self._requested_k
        if self._core is None or self._core.k != self._requested_k:
            self._core = self._make_core(self._requested_k)


class OPQMeans(PQKMeans):
    def __init__(
        self,
        *,
        encoder: PQEncoder | None = None,
        num_subquantizers: int | None = None,
        codebook_size: int = 256,
        encoder_iterations: int = 20,
        seed: int = 0,
        opq_iterations: int = 3,
        k: int,
        iterations: int = 20,
        verbose: bool = False,
        lookup_table_bytes: int = DEFAULT_LOOKUP_TABLE_BYTES,
        quality_mode: str = "auto",
        refine_exact_top_l: int = 4,
        init: str = "farthest_first",
        nredo: int = 1,
        early_stopping: bool = False,
        metric: str = "sqeuclidean",
        training_sample: str = "random",
    ) -> None:
        if encoder is None:
            encoder = OPQEncoder(
                num_subquantizers=num_subquantizers,
                codebook_size=codebook_size,
                iterations=encoder_iterations,
                seed=seed,
                opq_iterations=opq_iterations,
                metric=metric,
                training_sample=training_sample,
            )
        elif encoder.opq_iterations <= 0:
            raise ValueError("OPQMeans requires an encoder trained with opq_iterations > 0")
        elif encoder.metric != _validate_metric(metric):
            raise ValueError("OPQMeans metric must match the encoder metric")

        super().__init__(
            encoder=encoder,
            k=k,
            iterations=iterations,
            seed=seed,
            verbose=verbose,
            lookup_table_bytes=lookup_table_bytes,
            quality_mode=quality_mode,
            refine_exact_top_l=refine_exact_top_l,
            init=init,
            nredo=nredo,
            early_stopping=early_stopping,
            metric=metric,
        )

    def fit(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None = None,
        batch_size: int = 65_536,
        codes_output_path: PathLike | None = None,
        max_ram_bytes: int | None = None,
    ) -> "OPQMeans":
        self._ensure_encoder_fitted(
            data,
            parquet_column=parquet_column,
            batch_size=batch_size,
            max_ram_bytes=max_ram_bytes,
        )
        super().fit(
            data,
            parquet_column=parquet_column,
            batch_size=batch_size,
            codes_output_path=codes_output_path,
            max_ram_bytes=max_ram_bytes,
        )
        return self

    def fit_predict(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None = None,
        batch_size: int = 65_536,
        codes_output_path: PathLike | None = None,
        max_ram_bytes: int | None = None,
    ) -> np.ndarray:
        self._ensure_encoder_fitted(
            data,
            parquet_column=parquet_column,
            batch_size=batch_size,
            max_ram_bytes=max_ram_bytes,
        )
        return super().fit_predict(
            data,
            parquet_column=parquet_column,
            batch_size=batch_size,
            codes_output_path=codes_output_path,
            max_ram_bytes=max_ram_bytes,
        )

    def _ensure_encoder_fitted(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None,
        batch_size: int,
        max_ram_bytes: int | None,
    ) -> None:
        if self.encoder._is_fitted:
            return

        if is_path_like(data):
            self.encoder.fit(
                data,
                parquet_column=parquet_column,
                batch_size=batch_size,
                max_ram_bytes=max_ram_bytes,
            )
            return

        array = np.asarray(data)
        if array.ndim != 2:
            raise ValueError("expected a 2D matrix of vectors")
        if np.issubdtype(array.dtype, np.integer):
            raise ValueError(
                "OPQMeans needs raw float vectors for the first fit; pass a trained OPQEncoder when clustering pre-encoded PQ codes"
            )
        self.encoder.fit(
            array,
            batch_size=batch_size,
            max_ram_bytes=max_ram_bytes,
        )


class DenseKMeans:
    def __init__(
        self,
        *,
        k: int,
        iterations: int = 20,
        seed: int = 0,
        verbose: bool = False,
        init: str = "kmeans++",
        early_stopping: bool = False,
        metric: str = "sqeuclidean",
        nredo: int = 1,
    ) -> None:
        self._k = int(k)
        if self._k <= 0:
            raise ValueError("k must be greater than zero")
        self._iterations = int(iterations)
        self._seed = int(seed)
        self._verbose = bool(verbose)
        self._init = _validate_init(init)
        self._early_stopping = bool(early_stopping)
        self._metric = _validate_metric(metric)
        self._nredo = int(nredo)
        if self._nredo <= 0:
            raise ValueError("nredo must be greater than zero")
        self._core = self._make_core(self._seed)

    def _make_core(self, seed: int) -> _RustDenseKMeans:
        return _RustDenseKMeans(
            self._k,
            self._iterations,
            int(seed),
            self._verbose,
            self._init,
            self._early_stopping,
            self._metric == "cosine",
        )

    def fit(self, data: np.ndarray) -> "DenseKMeans":
        vectors = self._prepare_vectors(data)
        best_core: _RustDenseKMeans | None = None
        best_objective = float("inf")
        for redo in range(self._nredo):
            core = self._make_core(self._seed + redo)
            core.fit(vectors)
            history = core.inertia_history
            objective = float(history[-1]) if len(history) else float("inf")
            if best_core is None or objective < best_objective:
                best_core = core
                best_objective = objective
        self._core = best_core if best_core is not None else self._make_core(self._seed)
        return self

    def fit_predict(self, data: np.ndarray) -> np.ndarray:
        self.fit(data)
        return self.labels_

    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        return self.fit_predict(data)

    def predict(self, data: np.ndarray) -> np.ndarray:
        return self._core.predict(self._prepare_vectors(data))

    def transform(self, data: np.ndarray) -> np.ndarray:
        return self.predict(data)

    @property
    def labels_(self) -> np.ndarray:
        return self._core.labels

    @property
    def cluster_centers_(self) -> np.ndarray:
        return self._core.cluster_centers

    @property
    def dense_centers_(self) -> np.ndarray:
        return self.cluster_centers_

    @property
    def encoded_centers_(self) -> np.ndarray:
        raise ValueError("DenseKMeans does not expose encoded PQ centers")

    @property
    def inertia_history_(self) -> np.ndarray:
        return self._core.inertia_history

    @property
    def selected_k_(self) -> int:
        return self._k

    @property
    def k_selection_(self) -> None:
        return None

    @property
    def fitted_quality_mode_(self) -> str:
        return "dense"

    @property
    def k(self) -> int:
        return self._k

    @property
    def metric(self) -> str:
        return self._metric

    def __getstate__(self) -> dict[str, Any]:
        return {
            "k": self._k,
            "iterations": self._iterations,
            "seed": self._seed,
            "verbose": self._verbose,
            "init": self._init,
            "early_stopping": self._early_stopping,
            "metric": self._metric,
            "nredo": self._nredo,
            "centers": self.cluster_centers_ if len(self._core.inertia_history) > 0 else None,
            "labels": self.labels_ if len(self._core.inertia_history) > 0 else None,
            "inertia_history": self.inertia_history_ if len(self._core.inertia_history) > 0 else None,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(
            k=state["k"],
            iterations=state["iterations"],
            seed=state["seed"],
            verbose=state["verbose"],
            init=state.get("init", "kmeans++"),
            early_stopping=state.get("early_stopping", False),
            metric=state.get("metric", "sqeuclidean"),
            nredo=state.get("nredo", 1),
        )
        centers = state.get("centers")
        if centers is not None:
            self._core.set_cluster_centers(np.ascontiguousarray(centers, dtype=np.float32))

    def _prepare_vectors(self, data: np.ndarray) -> np.ndarray:
        vectors = as_float32_matrix(data)
        if self._metric == "cosine":
            return normalize_float32_rows(vectors)
        return vectors


class Clusterer:
    available_algorithms = staticmethod(available_algorithms)
    available_metrics = staticmethod(available_metrics)

    def __init__(
        self,
        *,
        k: int,
        metric: str,
        algorithm: str = "auto",
        num_subquantizers: int | None = None,
        codebook_size: int = 256,
        iterations: int = 20,
        seed: int = 0,
        opq_iterations: int = 3,
        verbose: bool = False,
        lookup_table_bytes: int = DEFAULT_LOOKUP_TABLE_BYTES,
        init: str = "farthest_first",
        nredo: int = 1,
        early_stopping: bool = False,
        training_sample: str = "random",
    ) -> None:
        if k is None:
            raise ValueError("k must be supplied; automatic K selection is not enabled")
        self._requested_k = int(k)
        if self._requested_k <= 0:
            raise ValueError("k must be greater than zero")
        self._algorithm = _validate_clusterer_algorithm(algorithm)
        self._num_subquantizers = None if num_subquantizers is None else int(num_subquantizers)
        self._codebook_size = int(codebook_size)
        self._iterations = int(iterations)
        self._seed = int(seed)
        self._opq_iterations = int(opq_iterations)
        self._verbose = bool(verbose)
        self._lookup_table_bytes = int(lookup_table_bytes)
        self._init = _validate_init(init)
        self._nredo = int(nredo)
        if self._nredo <= 0:
            raise ValueError("nredo must be greater than zero")
        self._early_stopping = bool(early_stopping)
        self._metric = _validate_metric(metric)
        self._training_sample = _validate_training_sample(training_sample)
        self._clusterer: PQKMeans | OPQMeans | DenseKMeans | None = None
        self._selected_algorithm: str | None = None
        self._auto_runtime_env: dict[str, str] = {}

    def fit(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None = None,
        batch_size: int = 65_536,
        codes_output_path: PathLike | None = None,
        max_ram_bytes: int | None = None,
    ) -> "Clusterer":
        self._clusterer = self._build_clusterer_for_data(
            data,
            parquet_column=parquet_column,
            batch_size=batch_size,
            max_ram_bytes=max_ram_bytes,
        )
        with _temporary_env(self._auto_runtime_env):
            if isinstance(self._clusterer, DenseKMeans):
                self._clusterer.fit(np.asarray(data))
                return self
            self._prepare_clusterer_for_fit(
                self._clusterer,
                data,
                parquet_column=parquet_column,
                batch_size=batch_size,
                max_ram_bytes=max_ram_bytes,
            )
            self._clusterer.fit(
                data,
                parquet_column=parquet_column,
                batch_size=batch_size,
                codes_output_path=codes_output_path,
                max_ram_bytes=max_ram_bytes,
            )
        return self

    def transform(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None = None,
        batch_size: int = 65_536,
        codes_output_path: PathLike | None = None,
        max_ram_bytes: int | None = None,
    ) -> np.ndarray:
        return self.predict(
            data,
            parquet_column=parquet_column,
            batch_size=batch_size,
            codes_output_path=codes_output_path,
            max_ram_bytes=max_ram_bytes,
        )

    def fit_transform(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None = None,
        batch_size: int = 65_536,
        codes_output_path: PathLike | None = None,
        max_ram_bytes: int | None = None,
    ) -> np.ndarray:
        self._clusterer = self._build_clusterer_for_data(
            data,
            parquet_column=parquet_column,
            batch_size=batch_size,
            max_ram_bytes=max_ram_bytes,
        )
        with _temporary_env(self._auto_runtime_env):
            if isinstance(self._clusterer, DenseKMeans):
                return self._clusterer.fit_predict(np.asarray(data))
            self._prepare_clusterer_for_fit(
                self._clusterer,
                data,
                parquet_column=parquet_column,
                batch_size=batch_size,
                max_ram_bytes=max_ram_bytes,
            )
            return self._clusterer.fit_transform(
                data,
                parquet_column=parquet_column,
                batch_size=batch_size,
                codes_output_path=codes_output_path,
                max_ram_bytes=max_ram_bytes,
            )

    def fit_predict(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None = None,
        batch_size: int = 65_536,
        codes_output_path: PathLike | None = None,
        max_ram_bytes: int | None = None,
    ) -> np.ndarray:
        return self.fit_transform(
            data,
            parquet_column=parquet_column,
            batch_size=batch_size,
            codes_output_path=codes_output_path,
            max_ram_bytes=max_ram_bytes,
        )

    def predict(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None = None,
        batch_size: int = 65_536,
        codes_output_path: PathLike | None = None,
        max_ram_bytes: int | None = None,
    ) -> np.ndarray:
        clusterer = self._require_clusterer()
        with _temporary_env(self._auto_runtime_env):
            if isinstance(clusterer, DenseKMeans):
                if is_path_like(data):
                    raise ValueError("dense backend prediction expects an in-memory array")
                return clusterer.predict(np.asarray(data))
            return clusterer.predict(
                data,
                parquet_column=parquet_column,
                batch_size=batch_size,
                codes_output_path=codes_output_path,
                max_ram_bytes=max_ram_bytes,
            )

    @property
    def labels_(self) -> np.ndarray:
        return self._require_clusterer().labels_

    @property
    def cluster_centers_(self) -> np.ndarray:
        return self._require_clusterer().cluster_centers_

    @property
    def encoded_centers_(self) -> np.ndarray:
        return self._require_clusterer().encoded_centers_

    @property
    def dense_centers_(self) -> np.ndarray:
        return self._require_clusterer().dense_centers_

    @property
    def inertia_history_(self) -> np.ndarray:
        return self._require_clusterer().inertia_history_

    @property
    def selected_k_(self) -> int:
        return self._require_clusterer().selected_k_

    @property
    def k_selection_(self) -> None:
        return None

    @property
    def encoder_(self) -> PQEncoder:
        clusterer = self._require_clusterer()
        if isinstance(clusterer, DenseKMeans):
            raise ValueError("dense backend does not use a PQ encoder")
        return clusterer.encoder

    @property
    def clusterer_(self) -> PQKMeans | OPQMeans | DenseKMeans:
        return self._require_clusterer()

    @property
    def fitted_quality_mode_(self) -> str | None:
        return self._require_clusterer().fitted_quality_mode_

    @property
    def algorithm(self) -> str:
        return self._algorithm

    @property
    def algorithm_(self) -> str | None:
        return self._selected_algorithm

    @property
    def auto_mode_(self) -> str | None:
        return self._selected_algorithm

    @property
    def metric(self) -> str:
        return self._metric

    def __getstate__(self) -> dict[str, Any]:
        return {
            "k": self._requested_k,
            "algorithm": self._algorithm,
            "num_subquantizers": self._num_subquantizers,
            "codebook_size": self._codebook_size,
            "iterations": self._iterations,
            "seed": self._seed,
            "opq_iterations": self._opq_iterations,
            "verbose": self._verbose,
            "lookup_table_bytes": self._lookup_table_bytes,
            "init": self._init,
            "nredo": self._nredo,
            "early_stopping": self._early_stopping,
            "metric": self._metric,
            "training_sample": self._training_sample,
            "clusterer": self._clusterer,
            "selected_algorithm": self._selected_algorithm,
            "auto_runtime_env": self._auto_runtime_env,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._requested_k = int(state["k"])
        algorithm = state.get("algorithm")
        if algorithm is None:
            if bool(state.get("fastest", False)):
                algorithm = "clostera-fastest"
            else:
                quality_mode = state.get("quality_mode", "auto")
                if quality_mode == "auto":
                    algorithm = "auto"
                elif quality_mode == "hybrid":
                    legacy_top_l = int(state.get("refine_exact_top_l", 4))
                    if legacy_top_l not in _SUPPORTED_HYBRID_TOP_L:
                        legacy_top_l = 4
                    algorithm = f"quality+hybrid-L{legacy_top_l}"
                elif quality_mode == "adc":
                    algorithm = "quality+adc"
                elif quality_mode == "compressed":
                    algorithm = "clostera-fastest"
                else:
                    algorithm = "clostera-default"
        self._algorithm = _validate_clusterer_algorithm(algorithm)
        self._num_subquantizers = state["num_subquantizers"]
        self._codebook_size = state["codebook_size"]
        self._iterations = state["iterations"]
        self._seed = state["seed"]
        self._opq_iterations = state["opq_iterations"]
        self._verbose = state["verbose"]
        self._lookup_table_bytes = state["lookup_table_bytes"]
        self._init = _validate_init(state.get("init", "farthest_first"))
        self._nredo = int(state.get("nredo", 1))
        self._early_stopping = bool(state.get("early_stopping", False))
        self._metric = _validate_metric(state.get("metric", "sqeuclidean"))
        self._training_sample = _validate_training_sample(state.get("training_sample", "even"))
        self._clusterer = state["clusterer"]
        self._selected_algorithm = state.get("selected_algorithm", state.get("selected_auto_mode"))
        self._auto_runtime_env = dict(state.get("auto_runtime_env", {}))

    def _build_clusterer_for_data(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None,
        batch_size: int,
        max_ram_bytes: int | None,
    ) -> PQKMeans | OPQMeans | DenseKMeans:
        self._selected_algorithm = None
        self._auto_runtime_env = {}
        shape = self._auto_shape_for_data(
            data,
            parquet_column=parquet_column,
            batch_size=batch_size,
        )
        if shape is None:
            raise ValueError("Clusterer expects raw float vectors for fitting")

        rows, dim, raw_vectors_in_memory = shape
        k = int(self._requested_k)
        if k <= 0 or k > rows:
            raise ValueError("k must be greater than zero and no larger than the number of input vectors")

        mode = (
            _select_pareto_auto_mode_v2(rows, dim, k, self._metric)
            if self._algorithm == "auto"
            else self._algorithm
        )
        clusterer, actual_mode, runtime_env = self._build_clusterer_for_algorithm(
            mode,
            dim=dim,
            raw_vectors_in_memory=raw_vectors_in_memory,
            max_ram_bytes=max_ram_bytes,
            allow_fallback=self._algorithm == "auto",
        )
        self._selected_algorithm = actual_mode
        self._auto_runtime_env = runtime_env
        return clusterer

    def _build_clusterer(
        self,
        *,
        opq: bool | None = None,
        num_subquantizers: int | None = None,
        codebook_size: int | None = None,
        opq_iterations: int | None = None,
        quality_mode: str | None = None,
        refine_exact_top_l: int | None = None,
        nredo: int | None = None,
        training_sample: str | None = None,
    ) -> PQKMeans | OPQMeans:
        use_opq = True if opq is None else bool(opq)
        resolved_num_subquantizers = self._num_subquantizers if num_subquantizers is None else int(num_subquantizers)
        resolved_codebook_size = self._codebook_size if codebook_size is None else int(codebook_size)
        resolved_opq_iterations = self._opq_iterations if opq_iterations is None else int(opq_iterations)
        resolved_quality_mode = "auto" if quality_mode is None else _validate_quality_mode(quality_mode)
        resolved_refine_exact_top_l = 4 if refine_exact_top_l is None else int(refine_exact_top_l)
        resolved_nredo = self._nredo if nredo is None else int(nredo)
        resolved_training_sample = self._training_sample if training_sample is None else _validate_training_sample(training_sample)
        if use_opq:
            return OPQMeans(
                k=self._requested_k,
                num_subquantizers=resolved_num_subquantizers,
                codebook_size=resolved_codebook_size,
                encoder_iterations=self._iterations,
                seed=self._seed,
                opq_iterations=resolved_opq_iterations,
                iterations=self._iterations,
                verbose=self._verbose,
                lookup_table_bytes=self._lookup_table_bytes,
                quality_mode=resolved_quality_mode,
                refine_exact_top_l=resolved_refine_exact_top_l,
                init=self._init,
                nredo=resolved_nredo,
                early_stopping=self._early_stopping,
                metric=self._metric,
                training_sample=resolved_training_sample,
            )

        encoder = PQEncoder(
            num_subquantizers=resolved_num_subquantizers,
            codebook_size=resolved_codebook_size,
            iterations=self._iterations,
            seed=self._seed,
            opq_iterations=0,
            metric=self._metric,
            training_sample=resolved_training_sample,
        )
        return PQKMeans(
            encoder=encoder,
            k=self._requested_k,
            iterations=self._iterations,
            seed=self._seed,
            verbose=self._verbose,
            lookup_table_bytes=self._lookup_table_bytes,
            quality_mode=resolved_quality_mode,
            refine_exact_top_l=resolved_refine_exact_top_l,
            init=self._init,
            nredo=resolved_nredo,
            early_stopping=self._early_stopping,
            metric=self._metric,
        )

    def _build_clusterer_for_algorithm(
        self,
        mode: str,
        *,
        dim: int,
        raw_vectors_in_memory: bool,
        max_ram_bytes: int | None,
        allow_fallback: bool,
    ) -> tuple[PQKMeans | OPQMeans | DenseKMeans, str, dict[str, str]]:
        raw_required = mode in _AUTO_RAW_VECTOR_MODES or mode.startswith("quality+hybrid-L")
        if raw_required and not raw_vectors_in_memory:
            if allow_fallback:
                return self._build_clusterer(), "clostera-default", {}
            raise ValueError(f"algorithm {mode!r} requires raw vectors in memory")
        if mode in _AUTO_DENSE_EXACT_MODES and max_ram_bytes is not None:
            if allow_fallback:
                return self._build_clusterer(), "clostera-default", {}
            raise ValueError(f"algorithm {mode!r} does not support max_ram_bytes")

        if mode in _AUTO_DENSE_EXACT_MODES:
            dense_init = "random" if mode == "clostera-dense-exact-random" else "kmeans++"
            dense_nredo = 3 if mode == "clostera-dense-exact-nredo" else 1
            runtime_env = {"CLOSTERA_DENSE_ASSIGN": "row"} if mode == "clostera-dense-exact-row" else {}
            return (
                DenseKMeans(
                    k=int(self._requested_k),
                    iterations=self._iterations,
                    seed=self._seed,
                    verbose=self._verbose,
                    init=dense_init,
                    early_stopping=self._early_stopping,
                    metric=self._metric,
                    nredo=dense_nredo,
                ),
                mode,
                runtime_env,
            )

        if mode == "clostera-fastest":
            return (
                self._build_clusterer(opq=False, quality_mode="compressed", opq_iterations=0, nredo=1),
                mode,
                {},
            )

        if mode == "clostera-default":
            return self._build_clusterer(), mode, {}

        if mode == "quality+adc":
            return (
                self._build_clusterer(opq=True, quality_mode="adc", nredo=1),
                mode,
                {},
            )

        if mode == "quality+adc+nredo":
            return (
                self._build_clusterer(opq=True, quality_mode="adc", nredo=4),
                mode,
                {},
            )

        if mode == "quality+adc+coreset":
            return (
                self._build_clusterer(
                    opq=True,
                    quality_mode="adc",
                    nredo=1,
                    training_sample="lightweight_coreset",
                ),
                mode,
                {},
            )

        if mode.startswith("quality+hybrid-L") and "+pq4-fastscan-lut-cluster" not in mode:
            top_l = int(mode.removeprefix("quality+hybrid-L"))
            return (
                self._build_clusterer(opq=True, quality_mode="hybrid", refine_exact_top_l=top_l, nredo=1),
                mode,
                {},
            )

        if mode == "quality+hybrid-L4+pq4-fastscan-lut-cluster":
            base_m = self._num_subquantizers or _infer_num_subquantizers(dim)
            pq4_m = _scaled_num_subquantizers(dim, base_m, 2)
            return (
                self._build_clusterer(
                    opq=True,
                    num_subquantizers=pq4_m,
                    codebook_size=16,
                    quality_mode="hybrid",
                    refine_exact_top_l=4,
                    nredo=1,
                ),
                mode,
                {
                    "CLOSTERA_PQ4_FASTSCAN": "1",
                    "CLOSTERA_PQ4_LUT_CALIBRATION": "cluster",
                },
            )

        return self._build_clusterer(), "clostera-default", {}

    def _auto_shape_for_data(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None,
        batch_size: int,
    ) -> tuple[int, int, bool] | None:
        if is_path_like(data):
            rows = parquet_num_rows(data)
            dim = parquet_vector_width(data, column=parquet_column, batch_size=min(batch_size, 1024))
            return int(rows), int(dim), False

        array = np.asarray(data)
        if array.ndim != 2 or np.issubdtype(array.dtype, np.integer):
            return None
        rows, dim = int(array.shape[0]), int(array.shape[1])
        return rows, dim, True

    def _prepare_clusterer_for_fit(
        self,
        clusterer: PQKMeans | OPQMeans,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None,
        batch_size: int,
        max_ram_bytes: int | None,
    ) -> None:
        if isinstance(clusterer, OPQMeans):
            return

        if not is_path_like(data):
            array = np.asarray(data)
            if array.ndim != 2:
                raise ValueError("expected a 2D matrix of vectors")
            if np.issubdtype(array.dtype, np.integer):
                raise ValueError(
                    "Clusterer expects raw float vectors for fitting; use PQEncoder/PQKMeans directly when working with pre-encoded PQ codes"
                )

        clusterer.encoder.fit(
            data,
            parquet_column=parquet_column,
            batch_size=batch_size,
            max_ram_bytes=max_ram_bytes,
        )

    def _require_clusterer(self) -> PQKMeans | OPQMeans | DenseKMeans:
        if self._clusterer is None:
            raise ValueError("clusterer is not fitted; call fit or fit_transform first")
        return self._clusterer
