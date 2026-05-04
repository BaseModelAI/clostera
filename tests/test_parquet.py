from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import adjusted_rand_score

import clostera
from tests.test_correctness import synthetic_vectors


def write_numeric_column_parquet(path: Path, matrix: np.ndarray) -> None:
    columns = {f"f{idx}": pa.array(matrix[:, idx]) for idx in range(matrix.shape[1])}
    pq.write_table(pa.table(columns), path)


def test_parquet_fit_transform_and_cluster(tmp_path: Path) -> None:
    vectors, truth = synthetic_vectors(seed=4, clusters=4, points_per_cluster=200, dim=32)
    parquet_path = tmp_path / "vectors.parquet"
    codes_path = tmp_path / "codes.uint8"
    write_numeric_column_parquet(parquet_path, vectors)

    encoder = clostera.PQEncoder(num_subquantizers=8, codebook_size=24, iterations=8, seed=4)
    encoder.fit(parquet_path, train_rows=512, batch_size=128)
    codes = encoder.transform(parquet_path, output_path=codes_path, batch_size=128)

    assert isinstance(codes, np.memmap)
    assert codes.shape == (len(vectors), 8)
    assert codes.dtype == np.uint8

    clusterer = clostera.PQKMeans(encoder=encoder, k=4, iterations=8, seed=4)
    predicted = clusterer.fit_predict(parquet_path, batch_size=128, codes_output_path=codes_path)

    ari = adjusted_rand_score(truth, predicted)
    assert ari > 0.9


def test_clusterer_parquet_fit_transform_respects_max_ram(tmp_path: Path) -> None:
    vectors, truth = synthetic_vectors(seed=14, clusters=4, points_per_cluster=180, dim=32)
    parquet_path = tmp_path / "vectors.parquet"
    write_numeric_column_parquet(parquet_path, vectors)

    clusterer = clostera.Clusterer(k=4, metric="euclidean")
    predicted = clusterer.fit_transform(
        parquet_path,
        batch_size=128,
        max_ram_bytes=512 * 1024,
    )

    assert isinstance(clusterer.encoder_, clostera.OPQEncoder)
    ari = adjusted_rand_score(truth, predicted)
    assert ari > 0.85


def test_parquet_cluster_respects_max_ram_with_implicit_temp_codes(tmp_path: Path) -> None:
    vectors, truth = synthetic_vectors(seed=6, clusters=4, points_per_cluster=180, dim=32)
    parquet_path = tmp_path / "vectors.parquet"
    write_numeric_column_parquet(parquet_path, vectors)

    encoder = clostera.PQEncoder(num_subquantizers=8, codebook_size=24, iterations=8, seed=6)
    encoder.fit(parquet_path, train_rows=512, batch_size=128, max_ram_bytes=256 * 1024)

    clusterer = clostera.PQKMeans(encoder=encoder, k=4, iterations=8, seed=6)
    predicted = clusterer.fit_predict(
        parquet_path,
        batch_size=128,
        max_ram_bytes=4 * 1024,
    )

    ari = adjusted_rand_score(truth, predicted)
    assert ari > 0.9


def test_parquet_pq_cluster_respects_max_ram_with_explicit_k(tmp_path: Path) -> None:
    vectors, truth = synthetic_vectors(seed=16, clusters=5, points_per_cluster=160, dim=40, spread=0.05)
    parquet_path = tmp_path / "vectors.parquet"
    write_numeric_column_parquet(parquet_path, vectors)

    encoder = clostera.PQEncoder(num_subquantizers=8, codebook_size=24, iterations=8, seed=16)
    encoder.fit(parquet_path, train_rows=512, batch_size=128, max_ram_bytes=256 * 1024)

    clusterer = clostera.PQKMeans(
        encoder=encoder,
        k=5,
        iterations=8,
        seed=16,
    )
    predicted = clusterer.fit_predict(
        parquet_path,
        batch_size=128,
        max_ram_bytes=8 * 1024,
    )

    assert clusterer.selected_k_ == 5
    assert clusterer.k_selection_ is None
    ari = adjusted_rand_score(truth, predicted)
    assert ari > 0.88


def test_parquet_opq_cluster_respects_max_ram(tmp_path: Path) -> None:
    vectors, truth = synthetic_vectors(seed=8, clusters=4, points_per_cluster=160, dim=32)
    parquet_path = tmp_path / "vectors.parquet"
    write_numeric_column_parquet(parquet_path, vectors)

    encoder = clostera.PQEncoder(
        num_subquantizers=8,
        codebook_size=24,
        iterations=8,
        seed=8,
        opq_iterations=2,
    )
    encoder.fit(parquet_path, train_rows=384, batch_size=128, max_ram_bytes=512 * 1024)

    clusterer = clostera.PQKMeans(encoder=encoder, k=4, iterations=8, seed=8)
    predicted = clusterer.fit_predict(
        parquet_path,
        batch_size=128,
        max_ram_bytes=8 * 1024,
    )

    ari = adjusted_rand_score(truth, predicted)
    assert ari > 0.85


def test_opqmeans_parquet_lazy_fit_respects_max_ram(tmp_path: Path) -> None:
    vectors, truth = synthetic_vectors(seed=18, clusters=4, points_per_cluster=160, dim=32)
    parquet_path = tmp_path / "vectors.parquet"
    write_numeric_column_parquet(parquet_path, vectors)

    clusterer = clostera.OPQMeans(
        k=4,
        iterations=8,
        seed=18,
        num_subquantizers=8,
        codebook_size=24,
        encoder_iterations=8,
    )
    predicted = clusterer.fit_predict(
        parquet_path,
        batch_size=128,
        max_ram_bytes=512 * 1024,
    )

    assert clusterer.encoder.rotation is not None
    ari = adjusted_rand_score(truth, predicted)
    assert ari > 0.85


def test_parquet_fit_raises_when_train_sample_exceeds_max_ram(tmp_path: Path) -> None:
    vectors, _ = synthetic_vectors(seed=10, clusters=4, points_per_cluster=128, dim=64)
    parquet_path = tmp_path / "vectors.parquet"
    write_numeric_column_parquet(parquet_path, vectors)

    encoder = clostera.PQEncoder(num_subquantizers=8, codebook_size=24, iterations=8, seed=10)

    try:
        encoder.fit(
            parquet_path,
            train_rows=512,
            batch_size=128,
            max_ram_bytes=8 * 1024,
        )
    except ValueError as error:
        assert "max_ram_bytes" in str(error)
    else:
        raise AssertionError("expected max_ram_bytes guard to reject the oversized training sample")
