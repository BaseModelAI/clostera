from __future__ import annotations

import gc
import importlib.util
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ._io import (
    PathLike,
    as_code_matrix,
    as_float32_matrix,
    encode_parquet,
    estimate_training_peak_bytes,
    is_path_like,
    normalize_float32_rows,
    parquet_num_rows,
    parquet_vector_width,
    recommend_encode_batch_rows,
    sample_array_rows,
    sample_parquet_rows,
)

DEFAULT_LOOKUP_TABLE_BYTES = 64 << 20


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
    from ._clostera import _RustPQKMeans, _RustProductQuantizer, simd_runtime as _simd_runtime
except ModuleNotFoundError:  # pragma: no cover - exercised in editable/dev installs
    _load_dev_extension()
    from ._clostera import _RustPQKMeans, _RustProductQuantizer, simd_runtime as _simd_runtime


def simd_runtime() -> str:
    return str(_simd_runtime())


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
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"sqeuclidean", "cosine"}:
        raise ValueError("metric must be one of 'sqeuclidean' or 'cosine'")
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
    ) -> None:
        self._requested_num_subquantizers = None if num_subquantizers is None else int(num_subquantizers)
        self._resolved_num_subquantizers = self._requested_num_subquantizers
        self._resolved_dim: int | None = None
        self._codebook_size = int(codebook_size)
        self._iterations = int(iterations)
        self._seed = int(seed)
        self._opq_iterations = int(opq_iterations)
        self._metric = _validate_metric(metric)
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
        if is_path_like(data):
            default_rows = max(self.codebook_size * 64, 4_096)
            effective_train_rows = train_rows or default_rows
            effective_batch_size = batch_size
            if max_ram_bytes is not None:
                dim = parquet_vector_width(data, column=parquet_column, batch_size=min(batch_size, 1024))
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
            default_rows = max(self.codebook_size * 64, 4_096)
            effective_train_rows = train_rows or (default_rows if max_ram_bytes is not None else matrix.shape[0])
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
            else:
                train_matrix = sample_array_rows(matrix, train_rows=effective_train_rows)
        train_matrix = self._prepare_vectors(train_matrix)
        self._ensure_core_for_dim(train_matrix.shape[1])
        self._require_initialized_core().fit(train_matrix)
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

    def __getstate__(self) -> dict[str, Any]:
        return {
            "codewords": self.codewords,
            "rotation": self.rotation,
            "iterations": self.iterations,
            "seed": self.seed,
            "opq_iterations": self.opq_iterations,
            "metric": self.metric,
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
    ) -> None:
        super().__init__(
            num_subquantizers=num_subquantizers,
            codebook_size=codebook_size,
            iterations=iterations,
            seed=seed,
            opq_iterations=opq_iterations,
            metric=metric,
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
    ) -> "OPQEncoder":
        return super().from_codewords(
            codewords,
            rotation=rotation,
            iterations=iterations,
            seed=seed,
            opq_iterations=opq_iterations,
            metric=metric,
        )


class PQKMeans:
    def __init__(
        self,
        *,
        encoder: PQEncoder,
        k: int | None = None,
        iterations: int = 20,
        seed: int = 0,
        verbose: bool = False,
        lookup_table_bytes: int = DEFAULT_LOOKUP_TABLE_BYTES,
        auto_k_method: str = "centroid_silhouette",
        auto_k_candidates: list[int] | tuple[int, ...] | np.ndarray | None = None,
        auto_k_min: int = 2,
        auto_k_max: int | None = None,
        auto_k_step: int | None = None,
        auto_k_sample_rows: int = 16_384,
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
        self._requested_k = None if k is None else int(k)
        self._iterations = int(iterations)
        self._seed = int(seed)
        self._verbose = bool(verbose)
        self._lookup_table_bytes = int(lookup_table_bytes)
        self._auto_k_method = auto_k_method
        self._auto_k_candidates = None if auto_k_candidates is None else [int(value) for value in np.asarray(auto_k_candidates).ravel()]
        self._auto_k_min = int(auto_k_min)
        self._auto_k_max = None if auto_k_max is None else int(auto_k_max)
        self._auto_k_step = None if auto_k_step is None else int(auto_k_step)
        self._auto_k_sample_rows = int(auto_k_sample_rows)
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
        self._selected_k: int | None = self._requested_k
        self._k_selection: dict[str, Any] | None = None
        self._core: _RustPQKMeans | None = None
        if self._requested_k is not None and self.encoder._is_fitted:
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
    def k(self) -> int | None:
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
    def selected_k_(self) -> int | None:
        return self._selected_k

    @property
    def k_selection_(self) -> dict[str, Any] | None:
        return self._k_selection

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
            "auto_k_method": self._auto_k_method,
            "auto_k_candidates": self._auto_k_candidates,
            "auto_k_min": self._auto_k_min,
            "auto_k_max": self._auto_k_max,
            "auto_k_step": self._auto_k_step,
            "auto_k_sample_rows": self._auto_k_sample_rows,
            "quality_mode": self._quality_mode,
            "fitted_quality_mode": self._fitted_quality_mode,
            "refine_exact_top_l": self._refine_exact_top_l,
            "init": self._init,
            "nredo": self._nredo,
            "early_stopping": self._early_stopping,
            "metric": self._metric,
            "k_selection": self._k_selection,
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
        self._auto_k_method = state.get("auto_k_method", "centroid_silhouette")
        self._auto_k_candidates = state.get("auto_k_candidates")
        self._auto_k_min = state.get("auto_k_min", 2)
        self._auto_k_max = state.get("auto_k_max")
        self._auto_k_step = state.get("auto_k_step")
        self._auto_k_sample_rows = state.get("auto_k_sample_rows", 16_384)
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
        self._k_selection = state.get("k_selection")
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
        if self._requested_k is not None:
            self._selected_k = self._requested_k
            self._k_selection = None
            if self._core is None or self._core.k != self._requested_k:
                self._core = self._make_core(self._requested_k)
            return

        candidate_ks = self._resolve_auto_k_candidates(codes.shape[0])
        report = _RustPQKMeans.analyze_k_candidates(
            np.ascontiguousarray(self.encoder.codewords, dtype=np.float32),
            as_code_matrix(codes, self.encoder.num_subquantizers),
            candidate_ks,
            self._iterations,
            self._seed,
            self._verbose,
            self._lookup_table_bytes,
            self._auto_k_sample_rows,
            self._auto_k_method,
        )
        self._selected_k = int(report["selected_k"])
        self._k_selection = report
        self._core = self._make_core(self._selected_k)

    def _resolve_auto_k_candidates(self, row_count: int) -> list[int]:
        if self._auto_k_candidates is not None:
            return sorted({int(value) for value in self._auto_k_candidates if int(value) > 0 and int(value) <= row_count})

        if self._auto_k_step is not None:
            upper = self._auto_k_max if self._auto_k_max is not None else min(row_count, 128)
            return list(range(self._auto_k_min, upper + 1, self._auto_k_step))

        upper = self._auto_k_max
        if upper is None:
            upper = min(row_count, max(16, min(128, int(np.sqrt(row_count)) * 2)))

        template = [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128]
        candidates = [value for value in template if self._auto_k_min <= value <= upper and value <= row_count]
        if not candidates:
            candidates = [value for value in range(max(1, self._auto_k_min), min(row_count, upper) + 1)]
        return candidates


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
        k: int | None = None,
        iterations: int = 20,
        verbose: bool = False,
        lookup_table_bytes: int = DEFAULT_LOOKUP_TABLE_BYTES,
        auto_k_method: str = "centroid_silhouette",
        auto_k_candidates: list[int] | tuple[int, ...] | np.ndarray | None = None,
        auto_k_min: int = 2,
        auto_k_max: int | None = None,
        auto_k_step: int | None = None,
        auto_k_sample_rows: int = 16_384,
        quality_mode: str = "auto",
        refine_exact_top_l: int = 4,
        init: str = "farthest_first",
        nredo: int = 1,
        early_stopping: bool = False,
        metric: str = "sqeuclidean",
    ) -> None:
        if encoder is None:
            encoder = OPQEncoder(
                num_subquantizers=num_subquantizers,
                codebook_size=codebook_size,
                iterations=encoder_iterations,
                seed=seed,
                opq_iterations=opq_iterations,
                metric=metric,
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
            auto_k_method=auto_k_method,
            auto_k_candidates=auto_k_candidates,
            auto_k_min=auto_k_min,
            auto_k_max=auto_k_max,
            auto_k_step=auto_k_step,
            auto_k_sample_rows=auto_k_sample_rows,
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


class Clusterer:
    def __init__(
        self,
        *,
        k: int | None = None,
        fastest: bool = False,
        num_subquantizers: int | None = None,
        codebook_size: int = 256,
        iterations: int = 20,
        seed: int = 0,
        opq_iterations: int = 3,
        verbose: bool = False,
        lookup_table_bytes: int = DEFAULT_LOOKUP_TABLE_BYTES,
        auto_k_method: str = "centroid_silhouette",
        auto_k_candidates: list[int] | tuple[int, ...] | np.ndarray | None = None,
        auto_k_min: int = 2,
        auto_k_max: int | None = None,
        auto_k_step: int | None = None,
        auto_k_sample_rows: int = 16_384,
        quality_mode: str = "auto",
        refine_exact_top_l: int = 4,
        init: str = "farthest_first",
        nredo: int = 1,
        early_stopping: bool = False,
        metric: str = "sqeuclidean",
    ) -> None:
        self._requested_k = None if k is None else int(k)
        self._fastest = bool(fastest)
        self._opq = not self._fastest
        self._num_subquantizers = None if num_subquantizers is None else int(num_subquantizers)
        self._codebook_size = int(codebook_size)
        self._iterations = int(iterations)
        self._seed = int(seed)
        self._opq_iterations = int(opq_iterations)
        self._verbose = bool(verbose)
        self._lookup_table_bytes = int(lookup_table_bytes)
        self._auto_k_method = auto_k_method
        self._auto_k_candidates = None if auto_k_candidates is None else [int(value) for value in np.asarray(auto_k_candidates).ravel()]
        self._auto_k_min = int(auto_k_min)
        self._auto_k_max = None if auto_k_max is None else int(auto_k_max)
        self._auto_k_step = None if auto_k_step is None else int(auto_k_step)
        self._auto_k_sample_rows = int(auto_k_sample_rows)
        self._quality_mode = _validate_quality_mode(quality_mode)
        self._refine_exact_top_l = int(refine_exact_top_l)
        if self._refine_exact_top_l <= 0:
            raise ValueError("refine_exact_top_l must be greater than zero")
        self._init = _validate_init(init)
        self._nredo = int(nredo)
        if self._nredo <= 0:
            raise ValueError("nredo must be greater than zero")
        self._early_stopping = bool(early_stopping)
        self._metric = _validate_metric(metric)
        self._clusterer: PQKMeans | OPQMeans | None = None

    def fit(
        self,
        data: np.ndarray | PathLike,
        *,
        parquet_column: str | None = None,
        batch_size: int = 65_536,
        codes_output_path: PathLike | None = None,
        max_ram_bytes: int | None = None,
    ) -> "Clusterer":
        self._clusterer = self._build_clusterer()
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
        self._clusterer = self._build_clusterer()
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
        return self._require_clusterer().predict(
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
    def selected_k_(self) -> int | None:
        return self._require_clusterer().selected_k_

    @property
    def k_selection_(self) -> dict[str, Any] | None:
        return self._require_clusterer().k_selection_

    @property
    def encoder_(self) -> PQEncoder:
        return self._require_clusterer().encoder

    @property
    def clusterer_(self) -> PQKMeans | OPQMeans:
        return self._require_clusterer()

    @property
    def fitted_quality_mode_(self) -> str | None:
        return self._require_clusterer().fitted_quality_mode_

    @property
    def metric(self) -> str:
        return self._metric

    def __getstate__(self) -> dict[str, Any]:
        return {
            "k": self._requested_k,
            "fastest": self._fastest,
            "opq": self._opq,
            "num_subquantizers": self._num_subquantizers,
            "codebook_size": self._codebook_size,
            "iterations": self._iterations,
            "seed": self._seed,
            "opq_iterations": self._opq_iterations,
            "verbose": self._verbose,
            "lookup_table_bytes": self._lookup_table_bytes,
            "auto_k_method": self._auto_k_method,
            "auto_k_candidates": self._auto_k_candidates,
            "auto_k_min": self._auto_k_min,
            "auto_k_max": self._auto_k_max,
            "auto_k_step": self._auto_k_step,
            "auto_k_sample_rows": self._auto_k_sample_rows,
            "quality_mode": self._quality_mode,
            "refine_exact_top_l": self._refine_exact_top_l,
            "init": self._init,
            "nredo": self._nredo,
            "early_stopping": self._early_stopping,
            "metric": self._metric,
            "clusterer": self._clusterer,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._requested_k = state["k"]
        self._fastest = state.get("fastest")
        if self._fastest is None:
            self._opq = state.get("opq", True)
            self._fastest = not self._opq
        else:
            self._fastest = bool(self._fastest)
            self._opq = not self._fastest
        self._num_subquantizers = state["num_subquantizers"]
        self._codebook_size = state["codebook_size"]
        self._iterations = state["iterations"]
        self._seed = state["seed"]
        self._opq_iterations = state["opq_iterations"]
        self._verbose = state["verbose"]
        self._lookup_table_bytes = state["lookup_table_bytes"]
        self._auto_k_method = state["auto_k_method"]
        self._auto_k_candidates = state["auto_k_candidates"]
        self._auto_k_min = state["auto_k_min"]
        self._auto_k_max = state["auto_k_max"]
        self._auto_k_step = state["auto_k_step"]
        self._auto_k_sample_rows = state["auto_k_sample_rows"]
        self._quality_mode = _validate_quality_mode(state.get("quality_mode", "auto"))
        self._refine_exact_top_l = int(state.get("refine_exact_top_l", 4))
        self._init = _validate_init(state.get("init", "farthest_first"))
        self._nredo = int(state.get("nredo", 1))
        self._early_stopping = bool(state.get("early_stopping", False))
        self._metric = _validate_metric(state.get("metric", "sqeuclidean"))
        self._clusterer = state["clusterer"]

    def _build_clusterer(self) -> PQKMeans | OPQMeans:
        quality_mode = "compressed" if self._fastest else self._quality_mode
        if self._opq:
            return OPQMeans(
                k=self._requested_k,
                num_subquantizers=self._num_subquantizers,
                codebook_size=self._codebook_size,
                encoder_iterations=self._iterations,
                seed=self._seed,
                opq_iterations=self._opq_iterations,
                iterations=self._iterations,
                verbose=self._verbose,
                lookup_table_bytes=self._lookup_table_bytes,
                auto_k_method=self._auto_k_method,
                auto_k_candidates=self._auto_k_candidates,
                auto_k_min=self._auto_k_min,
                auto_k_max=self._auto_k_max,
                auto_k_step=self._auto_k_step,
                auto_k_sample_rows=self._auto_k_sample_rows,
                quality_mode=quality_mode,
                refine_exact_top_l=self._refine_exact_top_l,
                init=self._init,
                nredo=self._nredo,
                early_stopping=self._early_stopping,
                metric=self._metric,
            )

        encoder = PQEncoder(
            num_subquantizers=self._num_subquantizers,
            codebook_size=self._codebook_size,
            iterations=self._iterations,
            seed=self._seed,
            opq_iterations=0,
            metric=self._metric,
        )
        return PQKMeans(
            encoder=encoder,
            k=self._requested_k,
            iterations=self._iterations,
            seed=self._seed,
            verbose=self._verbose,
            lookup_table_bytes=self._lookup_table_bytes,
            auto_k_method=self._auto_k_method,
            auto_k_candidates=self._auto_k_candidates,
            auto_k_min=self._auto_k_min,
            auto_k_max=self._auto_k_max,
            auto_k_step=self._auto_k_step,
            auto_k_sample_rows=self._auto_k_sample_rows,
            quality_mode=quality_mode,
            refine_exact_top_l=self._refine_exact_top_l,
            init=self._init,
            nredo=self._nredo,
            early_stopping=self._early_stopping,
            metric=self._metric,
        )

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

    def _require_clusterer(self) -> PQKMeans | OPQMeans:
        if self._clusterer is None:
            raise ValueError("clusterer is not fitted; call fit or fit_transform first")
        return self._clusterer
