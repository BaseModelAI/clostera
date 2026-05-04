from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


PathLike = str | Path
RAM_HEADROOM_BYTES = 8 << 20


def is_path_like(value: object) -> bool:
    return isinstance(value, (str, Path))


def as_float32_matrix(data: object) -> np.ndarray:
    matrix = np.asarray(data, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("expected a 2D matrix of vectors")
    return np.ascontiguousarray(matrix)


def normalize_float32_rows(data: object) -> np.ndarray:
    matrix = as_float32_matrix(data).copy()
    norms = np.linalg.norm(matrix, axis=1)
    nonzero = norms > 0.0
    matrix[nonzero] /= norms[nonzero, None]
    return matrix


def as_code_matrix(data: object, width: int) -> np.ndarray:
    codes = np.asarray(data, dtype=np.uint8)
    if codes.ndim != 2:
        raise ValueError("expected a 2D matrix of PQ codes")
    if codes.shape[1] != width:
        raise ValueError(f"expected {width} code columns, got {codes.shape[1]}")
    return np.ascontiguousarray(codes)


def parquet_num_rows(path: PathLike) -> int:
    return pq.ParquetFile(path).metadata.num_rows


def parquet_vector_width(
    path: PathLike,
    *,
    column: str | None = None,
    batch_size: int = 1024,
) -> int:
    for batch in iter_parquet_matrices(path, column=column, batch_size=batch_size):
        return int(batch.shape[1])
    raise ValueError("parquet file contains no rows")


def iter_parquet_matrices(
    path: PathLike,
    *,
    column: str | None = None,
    batch_size: int = 65_536,
) -> Iterable[np.ndarray]:
    parquet = pq.ParquetFile(path)
    columns = [column] if column is not None else None
    for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
        yield record_batch_to_matrix(batch, column=column)


def sample_parquet_rows(
    path: PathLike,
    *,
    train_rows: int,
    column: str | None = None,
    batch_size: int = 65_536,
) -> np.ndarray:
    total_rows = parquet_num_rows(path)
    if total_rows == 0:
        raise ValueError("parquet file contains no rows")
    train_rows = min(train_rows, total_rows)
    targets = np.linspace(0, total_rows - 1, num=train_rows, dtype=np.int64)

    sampled: np.ndarray | None = None
    cursor = 0
    row_offset = 0
    for batch in iter_parquet_matrices(path, column=column, batch_size=batch_size):
        if sampled is None:
            sampled = np.empty((train_rows, batch.shape[1]), dtype=np.float32)
        batch_end = row_offset + len(batch)
        while cursor < len(targets) and targets[cursor] < batch_end:
            sampled[cursor] = batch[targets[cursor] - row_offset]
            cursor += 1
        row_offset = batch_end

    if sampled is None:
        raise ValueError("failed to read parquet rows")
    return sampled


def random_sample_parquet_rows(
    path: PathLike,
    *,
    train_rows: int,
    seed: int = 0,
    column: str | None = None,
    batch_size: int = 65_536,
) -> np.ndarray:
    total_rows = parquet_num_rows(path)
    if total_rows == 0:
        raise ValueError("parquet file contains no rows")
    train_rows = min(int(train_rows), total_rows)
    if train_rows == total_rows:
        return sample_parquet_rows(
            path,
            train_rows=train_rows,
            column=column,
            batch_size=batch_size,
        )

    rng = np.random.default_rng(int(seed))
    targets = np.sort(rng.choice(total_rows, size=train_rows, replace=False).astype(np.int64, copy=False))
    sampled: np.ndarray | None = None
    cursor = 0
    row_offset = 0
    for batch in iter_parquet_matrices(path, column=column, batch_size=batch_size):
        if sampled is None:
            sampled = np.empty((train_rows, batch.shape[1]), dtype=np.float32)
        batch_end = row_offset + len(batch)
        while cursor < len(targets) and targets[cursor] < batch_end:
            sampled[cursor] = batch[targets[cursor] - row_offset]
            cursor += 1
        row_offset = batch_end

    if sampled is None:
        raise ValueError("failed to read parquet rows")
    return sampled


def sample_array_rows(data: object, *, train_rows: int) -> np.ndarray:
    matrix = np.asarray(data)
    if matrix.ndim != 2:
        raise ValueError("expected a 2D matrix of vectors")

    total_rows = matrix.shape[0]
    if total_rows == 0:
        raise ValueError("input matrix contains no rows")
    train_rows = min(train_rows, total_rows)
    if train_rows == total_rows:
        return as_float32_matrix(matrix)

    sampled = np.empty((train_rows, matrix.shape[1]), dtype=np.float32)
    targets = np.linspace(0, total_rows - 1, num=train_rows, dtype=np.int64)
    for out_idx, row_idx in enumerate(targets):
        sampled[out_idx] = np.asarray(matrix[row_idx], dtype=np.float32)
    return sampled


def random_sample_array_rows(data: object, *, train_rows: int, seed: int = 0) -> np.ndarray:
    matrix = np.asarray(data)
    if matrix.ndim != 2:
        raise ValueError("expected a 2D matrix of vectors")

    total_rows = matrix.shape[0]
    if total_rows == 0:
        raise ValueError("input matrix contains no rows")
    train_rows = min(int(train_rows), total_rows)
    if train_rows == total_rows:
        return as_float32_matrix(matrix)

    rng = np.random.default_rng(int(seed))
    targets = np.sort(rng.choice(total_rows, size=train_rows, replace=False).astype(np.int64, copy=False))
    return np.ascontiguousarray(matrix[targets], dtype=np.float32)


def lightweight_coreset_sample_array(
    data: object,
    *,
    train_rows: int,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    matrix = as_float32_matrix(data)
    total_rows = matrix.shape[0]
    if total_rows == 0:
        raise ValueError("input matrix contains no rows")
    train_rows = min(int(train_rows), total_rows)
    if train_rows == total_rows:
        return matrix, np.ones(total_rows, dtype=np.float32)

    mean = np.mean(matrix, axis=0, dtype=np.float64).astype(np.float32)
    distances = np.sum((matrix - mean) ** 2, axis=1, dtype=np.float64)
    distance_sum = float(np.sum(distances))
    if distance_sum <= 0.0 or not np.isfinite(distance_sum):
        probabilities = np.full(total_rows, 1.0 / total_rows, dtype=np.float64)
    else:
        probabilities = 0.5 / total_rows + 0.5 * distances / distance_sum
        probabilities = probabilities / np.sum(probabilities)

    rng = np.random.default_rng(int(seed))
    indices = rng.choice(total_rows, size=train_rows, replace=True, p=probabilities)
    sampled = np.ascontiguousarray(matrix[indices], dtype=np.float32)
    weights = (1.0 / (train_rows * probabilities[indices])).astype(np.float32)
    return sampled, weights


def recommend_encode_batch_rows(
    *,
    dim: int,
    code_width: int,
    max_ram_bytes: int,
    resident_output_bytes: int = 0,
    has_rotation: bool = False,
) -> int:
    if max_ram_bytes <= 0:
        raise ValueError("max_ram_bytes must be positive")
    headroom = min(RAM_HEADROOM_BYTES, max_ram_bytes // 4)
    working_budget = max_ram_bytes - resident_output_bytes - headroom
    float_copies = 4 if has_rotation else 3
    bytes_per_row = dim * np.dtype(np.float32).itemsize * float_copies + code_width
    if working_budget < bytes_per_row:
        raise ValueError(
            "max_ram_bytes is too small for even one encoding batch with the requested dimensionality"
        )
    return max(1, working_budget // bytes_per_row)


def estimate_training_peak_bytes(*, train_rows: int, dim: int, opq_iterations: int) -> int:
    sample_bytes = train_rows * dim * np.dtype(np.float32).itemsize
    if opq_iterations > 0:
        rotation_bytes = dim * dim * np.dtype(np.float32).itemsize
        return sample_bytes * 4 + rotation_bytes * 2
    return sample_bytes * 2


def encode_parquet(
    encoder_core: object,
    path: PathLike,
    *,
    code_width: int,
    output_path: PathLike | None = None,
    column: str | None = None,
    batch_size: int = 65_536,
    normalize: bool = False,
) -> np.ndarray:
    total_rows = parquet_num_rows(path)
    if output_path is None:
        encoded: np.ndarray = np.empty((total_rows, code_width), dtype=np.uint8)
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        encoded = np.memmap(output_path, mode="w+", dtype=np.uint8, shape=(total_rows, code_width))

    row_offset = 0
    for batch in iter_parquet_matrices(path, column=column, batch_size=batch_size):
        if normalize:
            batch = normalize_float32_rows(batch)
        batch_codes = encoder_core.encode(batch)
        batch_end = row_offset + len(batch_codes)
        encoded[row_offset:batch_end] = batch_codes
        row_offset = batch_end

    return encoded


def record_batch_to_matrix(batch: pa.RecordBatch, *, column: str | None = None) -> np.ndarray:
    if column is not None:
        return arrow_column_to_matrix(batch.column(0))

    arrays: list[np.ndarray] = []
    for field, column_array in zip(batch.schema, batch.columns):
        if pa.types.is_floating(field.type) or pa.types.is_integer(field.type):
            arrays.append(np.asarray(column_array.to_numpy(zero_copy_only=False), dtype=np.float32))

    if not arrays:
        raise TypeError(
            "no numeric scalar columns found; pass `parquet_column=` for a fixed-size-list vector column"
        )

    return np.ascontiguousarray(np.column_stack(arrays), dtype=np.float32)


def arrow_column_to_matrix(column: pa.Array) -> np.ndarray:
    if pa.types.is_fixed_size_list(column.type):
        values = np.asarray(column.values.to_numpy(zero_copy_only=False), dtype=np.float32)
        return np.ascontiguousarray(values.reshape(len(column), column.type.list_size), dtype=np.float32)
    if pa.types.is_list(column.type):
        return np.ascontiguousarray(np.asarray(column.to_pylist(), dtype=np.float32))
    if pa.types.is_floating(column.type) or pa.types.is_integer(column.type):
        values = np.asarray(column.to_numpy(zero_copy_only=False), dtype=np.float32)
        return np.ascontiguousarray(values.reshape(-1, 1))
    raise TypeError(f"unsupported parquet vector column type: {column.type}")
