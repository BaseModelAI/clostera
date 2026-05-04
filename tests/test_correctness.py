from __future__ import annotations

import pickle

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

import clostera
from clostera.api import _adaptive_training_sample_rows, _select_pareto_auto_mode_v2


def synthetic_vectors(
    seed: int = 0,
    *,
    clusters: int = 4,
    points_per_cluster: int = 256,
    dim: int = 32,
    spread: float = 0.06,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.normal(loc=0.0, scale=4.0, size=(clusters, dim)).astype(np.float32)
    blocks = []
    labels = []
    for label, center in enumerate(centers):
        block = center + rng.normal(loc=0.0, scale=spread, size=(points_per_cluster, dim)).astype(np.float32)
        blocks.append(block)
        labels.extend([label] * points_per_cluster)
    matrix = np.vstack(blocks).astype(np.float32, copy=False)
    permutation = rng.permutation(len(matrix))
    return np.ascontiguousarray(matrix[permutation]), np.asarray(labels, dtype=np.int32)[permutation]


def mixed_vectors(
    seed: int = 0,
    *,
    clusters: int = 4,
    points_per_cluster: int = 256,
    dim: int = 64,
    block_size: int = 8,
    noise: float = 0.08,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = np.zeros((clusters, dim), dtype=np.float32)
    num_blocks = dim // block_size
    for cluster in range(clusters):
        active = rng.choice(num_blocks, size=max(2, num_blocks // 3), replace=False)
        for block in active:
            start = block * block_size
            stop = start + block_size
            centers[cluster, start:stop] = rng.normal(loc=0.0, scale=2.0, size=block_size).astype(np.float32)

    vectors = []
    for cluster, center in enumerate(centers):
        block = center + noise * rng.normal(size=(points_per_cluster, dim)).astype(np.float32)
        vectors.append(block)
    matrix = np.vstack(vectors).astype(np.float32, copy=False)

    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=dim).astype(np.float32)
    matrix *= signs

    step = 1
    scale = np.float32(np.sqrt(0.5))
    while step < dim:
        reshaped = matrix.reshape(-1, dim // (2 * step), 2, step)
        left = reshaped[:, :, 0, :].copy()
        right = reshaped[:, :, 1, :].copy()
        reshaped[:, :, 0, :] = (left + right) * scale
        reshaped[:, :, 1, :] = (left - right) * scale
        step *= 2

    return np.ascontiguousarray(matrix)


def test_encoder_roundtrip_is_stable() -> None:
    vectors, _ = synthetic_vectors(seed=1, clusters=4, points_per_cluster=128, dim=24)
    encoder = clostera.PQEncoder(num_subquantizers=6, codebook_size=24, iterations=8, seed=1)
    encoder.fit(vectors)

    codes_a = encoder.transform(vectors)
    codes_b = encoder.transform(vectors)
    decoded = encoder.inverse_transform(codes_a)

    assert codes_a.dtype == np.uint8
    assert codes_a.shape == (len(vectors), 6)
    assert np.array_equal(codes_a, codes_b)
    assert decoded.shape == vectors.shape

    mse = np.mean((decoded - vectors) ** 2)
    assert mse < 0.2


def test_encoder_infers_num_subquantizers_from_dimension() -> None:
    vectors, _ = synthetic_vectors(seed=17, clusters=4, points_per_cluster=128, dim=128)
    encoder = clostera.PQEncoder()
    encoder.fit(vectors)

    codes = encoder.transform(vectors)

    assert encoder.num_subquantizers == 16
    assert encoder.opq_iterations == 0
    assert encoder.training_sample == "random"
    assert codes.shape == (len(vectors), 16)


def test_adaptive_training_sample_policy_is_bounded_not_percentage_based() -> None:
    tiny = _adaptive_training_sample_rows(
        row_count=2048,
        dim=64,
        num_subquantizers=8,
        codebook_size=256,
        opq_iterations=0,
    )
    moderate = _adaptive_training_sample_rows(
        row_count=16_000,
        dim=64,
        num_subquantizers=8,
        codebook_size=16,
        opq_iterations=0,
    )
    large = _adaptive_training_sample_rows(
        row_count=10_000_000,
        dim=768,
        num_subquantizers=16,
        codebook_size=256,
        opq_iterations=0,
    )
    opq_high_dim = _adaptive_training_sample_rows(
        row_count=10_000_000,
        dim=1536,
        num_subquantizers=64,
        codebook_size=256,
        opq_iterations=3,
    )
    capped = _adaptive_training_sample_rows(
        row_count=10_000_000,
        dim=1536,
        num_subquantizers=256,
        codebook_size=512,
        opq_iterations=3,
    )

    assert tiny == 2048
    assert moderate == 16_000
    assert large == 16_384
    assert 16_384 < opq_high_dim <= 65_536
    assert capped == 65_536


def test_pareto_auto_selector_v2_covers_guardrail_modes() -> None:
    assert _select_pareto_auto_mode_v2(100_000_000, 256, 64, "sqeuclidean") == "quality+adc+nredo"
    assert _select_pareto_auto_mode_v2(100_000_000, 256, 64, "cosine") == "clostera-default"
    assert _select_pareto_auto_mode_v2(70_000, 512, 10, "cosine") == "clostera-fastest"
    assert (
        _select_pareto_auto_mode_v2(630_000, 384, 14, "cosine")
        == "quality+hybrid-L4+pq4-fastscan-lut-cluster"
    )
    assert (
        _select_pareto_auto_mode_v2(630_000, 384, 32, "cosine")
        == "quality+hybrid-L4+pq4-fastscan-lut-cluster"
    )
    assert _select_pareto_auto_mode_v2(127_600, 384, 64, "sqeuclidean") == "clostera-dense-exact-row"
    assert _select_pareto_auto_mode_v2(1_000_000, 128, 512, "sqeuclidean") == "quality+hybrid-L16"
    assert _select_pareto_auto_mode_v2(18_846, 384, 40, "sqeuclidean") == "clostera-dense-exact-random"
    assert _select_pareto_auto_mode_v2(1_024, 32, 2, "sqeuclidean") == "clostera-dense-exact-nredo"


def test_clusterer_exposes_supported_algorithms() -> None:
    algorithms = clostera.available_algorithms()

    assert algorithms == clostera.Clusterer.available_algorithms()
    assert "auto" in algorithms
    assert "clostera-dense-exact-row" in algorithms
    assert "quality+hybrid-L2" in algorithms
    assert "quality+hybrid-L4" in algorithms
    assert "quality+hybrid-L8" in algorithms
    assert "quality+hybrid-L16" in algorithms
    assert "quality+hybrid-L4+pq4-fastscan-lut-cluster" in algorithms
    assert "quality+hybrid-L{top_l}" not in algorithms
    assert "N, D, K" in algorithms["auto"]

    assert clostera.Clusterer(k=4, metric="l2", algorithm="quality+hybrid-L16").algorithm == "quality+hybrid-L16"
    assert clostera.Clusterer(k=4, metric="l2", algorithm="quality+hybrid-l16").algorithm == "quality+hybrid-L16"
    with pytest.raises(ValueError, match="algorithm must be"):
        clostera.Clusterer(k=4, metric="l2", algorithm="quality+hybrid-L99")
    with pytest.raises(ValueError, match="algorithm must be"):
        clostera.Clusterer(k=4, metric="l2", algorithm="quality+hybrid-L8+pq4-fastscan-lut-cluster")


def test_clusterer_exposes_supported_metrics() -> None:
    metrics = clostera.available_metrics()

    assert metrics == clostera.Clusterer.available_metrics()
    assert set(metrics) == {"l2", "cos"}

    assert clostera.Clusterer(k=4, metric="l2").metric == "sqeuclidean"
    assert clostera.Clusterer(k=4, metric="euclidean").metric == "sqeuclidean"
    assert clostera.Clusterer(k=4, metric="cos").metric == "cosine"
    assert clostera.Clusterer(k=4, metric="cosine-similarity").metric == "cosine"
    with pytest.raises(ValueError, match="metric must be"):
        clostera.Clusterer(k=4, metric="manhattan")


def test_encoder_fit_transform_matches_fit_then_transform() -> None:
    vectors, _ = synthetic_vectors(seed=19, clusters=4, points_per_cluster=128, dim=32)

    baseline = clostera.PQEncoder(num_subquantizers=8, codebook_size=24, iterations=8, seed=19)
    baseline.fit(vectors)
    expected_codes = baseline.transform(vectors)

    encoder = clostera.PQEncoder(num_subquantizers=8, codebook_size=24, iterations=8, seed=19)
    actual_codes = encoder.fit_transform(vectors)

    np.testing.assert_array_equal(expected_codes, actual_codes)


def test_encoder_lightweight_coreset_training_is_deterministic_and_pickleable() -> None:
    vectors, _ = synthetic_vectors(seed=21, clusters=4, points_per_cluster=160, dim=32)
    encoder = clostera.PQEncoder(
        num_subquantizers=8,
        codebook_size=16,
        iterations=6,
        seed=21,
        training_sample="lightweight_coreset",
    )
    encoder.fit(vectors, train_rows=128)
    codes = encoder.transform(vectors[:32])

    repeat = clostera.PQEncoder(
        num_subquantizers=8,
        codebook_size=16,
        iterations=6,
        seed=21,
        training_sample="lightweight_coreset",
    )
    repeat.fit(vectors, train_rows=128)
    np.testing.assert_array_equal(codes, repeat.transform(vectors[:32]))

    restored = pickle.loads(pickle.dumps(encoder))
    assert restored.training_sample == "lightweight-coreset"
    np.testing.assert_array_equal(codes, restored.transform(vectors[:32]))


def test_cosine_metric_normalizes_encoder_inputs_and_round_trips() -> None:
    vectors, _ = synthetic_vectors(seed=20, clusters=4, points_per_cluster=96, dim=32)
    scales = np.linspace(0.25, 4.0, num=len(vectors), dtype=np.float32).reshape(-1, 1)

    encoder = clostera.PQEncoder(
        num_subquantizers=8,
        codebook_size=24,
        iterations=8,
        seed=20,
        metric="cosine",
    )
    encoder.fit(vectors)

    np.testing.assert_array_equal(encoder.transform(vectors), encoder.transform(vectors * scales))
    assert encoder.metric == "cosine"

    restored = pickle.loads(pickle.dumps(encoder))
    assert restored.metric == "cosine"
    np.testing.assert_array_equal(encoder.transform(vectors), restored.transform(vectors * scales))


def test_clusterer_cosine_metric_preserves_scaled_predictions() -> None:
    vectors, truth = synthetic_vectors(seed=22, clusters=4, points_per_cluster=128, dim=32)
    scales = np.linspace(0.5, 3.0, num=len(vectors), dtype=np.float32).reshape(-1, 1)

    clusterer = clostera.Clusterer(
        k=4,
        algorithm="clostera-fastest",
        metric="cosine",
        num_subquantizers=8,
        codebook_size=24,
        iterations=8,
        seed=22,
    )
    baseline = clusterer.fit_predict(vectors)
    scaled = clusterer.predict(vectors * scales)

    assert adjusted_rand_score(truth, baseline) > 0.9
    assert clusterer.metric == "cosine"
    np.testing.assert_array_equal(baseline, scaled)


def test_clusterer_cosine_hybrid_uses_spherical_dense_centers() -> None:
    vectors, truth = synthetic_vectors(seed=24, clusters=4, points_per_cluster=96, dim=32)
    scales = np.linspace(0.5, 3.0, num=len(vectors), dtype=np.float32).reshape(-1, 1)

    clusterer = clostera.Clusterer(
        k=4,
        algorithm="quality+hybrid-L4",
        metric="cosine",
        num_subquantizers=8,
        codebook_size=16,
        iterations=6,
        seed=24,
    )
    predicted = clusterer.fit_predict(vectors * scales)

    assert adjusted_rand_score(truth, predicted) > 0.9
    np.testing.assert_allclose(
        np.linalg.norm(clusterer.dense_centers_, axis=1),
        np.ones(4, dtype=np.float32),
        rtol=1e-4,
        atol=1e-4,
    )


def test_clusterer_fit_transform_recovers_clusters_from_raw_vectors() -> None:
    vectors, truth = synthetic_vectors(seed=41, clusters=5, points_per_cluster=180, dim=40)

    clusterer = clostera.Clusterer(k=5, metric="euclidean")
    predicted = clusterer.fit_transform(vectors)

    ari = adjusted_rand_score(truth, predicted)
    assert ari > 0.95
    assert isinstance(clusterer.clusterer_, clostera.DenseKMeans)
    assert clusterer.fitted_quality_mode_ == "dense"
    assert clusterer.algorithm_ == "clostera-dense-exact-nredo"
    assert clusterer.dense_centers_.shape == (5, vectors.shape[1])
    with pytest.raises(ValueError, match="does not use a PQ encoder"):
        _ = clusterer.encoder_


def test_dense_kmeans_backend_is_exact_predictable_and_pickleable() -> None:
    vectors, truth = synthetic_vectors(seed=42, clusters=4, points_per_cluster=128, dim=32)

    clusterer = clostera.DenseKMeans(k=4, iterations=8, seed=42, metric="sqeuclidean", nredo=2)
    labels = clusterer.fit_predict(vectors)

    assert adjusted_rand_score(truth, labels) > 0.95
    np.testing.assert_array_equal(labels, clusterer.predict(vectors))
    assert clusterer.cluster_centers_.shape == (4, vectors.shape[1])

    restored = pickle.loads(pickle.dumps(clusterer))
    np.testing.assert_array_equal(labels, restored.predict(vectors))


def test_clusterer_specific_compressed_algorithm_remains_available() -> None:
    vectors, truth = synthetic_vectors(seed=43, clusters=4, points_per_cluster=180, dim=32)

    clusterer = clostera.Clusterer(k=4, metric="l2", algorithm="clostera-fastest")
    predicted = clusterer.fit_transform(vectors)

    ari = adjusted_rand_score(truth, predicted)
    assert ari > 0.9
    assert isinstance(clusterer.encoder_, clostera.PQEncoder)
    assert not isinstance(clusterer.encoder_, clostera.OPQEncoder)
    assert isinstance(clusterer.clusterer_, clostera.PQKMeans)
    assert clusterer.fitted_quality_mode_ == "compressed"
    assert clusterer.algorithm_ == "clostera-fastest"


def test_clusterer_auto_rule_can_select_fastest_compressed_mode_without_fit() -> None:
    vectors = np.zeros((4_200, 512), dtype=np.float32)

    clusterer = clostera.Clusterer(
        k=10,
        metric="euclidean",
        num_subquantizers=16,
        codebook_size=16,
        iterations=2,
        seed=44,
    )
    built = clusterer._build_clusterer_for_data(
        vectors,
        parquet_column=None,
        batch_size=1_024,
        max_ram_bytes=None,
    )

    assert clusterer.algorithm_ == "clostera-fastest"
    assert isinstance(built, clostera.PQKMeans)
    assert not isinstance(built.encoder, clostera.OPQEncoder)
    assert built.quality_mode == "compressed"


def test_clusterer_quality_mode_hybrid_exposes_dense_and_encoded_centers() -> None:
    vectors, truth = synthetic_vectors(seed=53, clusters=5, points_per_cluster=144, dim=40)

    clusterer = clostera.Clusterer(k=5, metric="l2", algorithm="quality+hybrid-L4")
    predicted = clusterer.fit_predict(vectors)

    ari = adjusted_rand_score(truth, predicted)
    assert ari > 0.95
    assert clusterer.fitted_quality_mode_ == "hybrid"
    assert clusterer.encoded_centers_.shape == (5, clusterer.encoder_.num_subquantizers)
    assert clusterer.dense_centers_.shape == (5, vectors.shape[1])

    restored = pickle.loads(pickle.dumps(clusterer))
    np.testing.assert_array_equal(predicted, restored.predict(vectors))


def test_pqkmeans_adc_mode_keeps_codes_only_workflow() -> None:
    vectors, truth = synthetic_vectors(seed=55, clusters=4, points_per_cluster=144, dim=32)
    encoder = clostera.PQEncoder(num_subquantizers=8, codebook_size=24, iterations=8, seed=55)
    encoder.fit(vectors)
    codes = encoder.transform(vectors)

    clusterer = clostera.PQKMeans(
        encoder=encoder,
        k=4,
        iterations=8,
        seed=55,
        quality_mode="adc",
        init="pq-kmeans++",
        nredo=1,
        early_stopping=True,
        metric="sqeuclidean",
    )
    predicted = clusterer.fit_predict(codes)

    ari = adjusted_rand_score(truth, predicted)
    assert ari > 0.9
    assert clusterer.fitted_quality_mode_ == "adc"
    assert clusterer.encoded_centers_.shape == (4, 8)
    assert clusterer.dense_centers_.shape == (4, 32)


def test_pqkmeans_nredo_kmeanspp_and_early_stopping_round_trip() -> None:
    vectors, truth = synthetic_vectors(seed=57, clusters=4, points_per_cluster=128, dim=32)
    encoder = clostera.PQEncoder(num_subquantizers=8, codebook_size=24, iterations=8, seed=57)
    encoder.fit(vectors)
    codes = encoder.transform(vectors)

    clusterer = clostera.PQKMeans(
        encoder=encoder,
        k=4,
        iterations=10,
        seed=57,
        quality_mode="adc",
        init="kmeans++",
        nredo=2,
        early_stopping=True,
    )
    predicted = clusterer.fit_predict(codes)

    assert adjusted_rand_score(truth, predicted) > 0.9
    assert clusterer.fitted_quality_mode_ == "adc"
    assert 0 < len(clusterer.inertia_history_) <= 10

    restored = pickle.loads(pickle.dumps(clusterer))
    np.testing.assert_array_equal(restored.predict(codes), clusterer.predict(codes))


def test_opq_encoder_defaults_to_three_iterations() -> None:
    vectors = mixed_vectors(seed=23, clusters=5, points_per_cluster=96, dim=64, block_size=8, noise=0.06)
    encoder = clostera.OPQEncoder(num_subquantizers=8, codebook_size=16, iterations=8, seed=23)
    encoder.fit(vectors)

    codes = encoder.transform(vectors)

    assert encoder.opq_iterations == 3
    assert encoder.rotation is not None
    assert codes.shape == (len(vectors), 8)


def test_pqkmeans_recovers_clusters_from_raw_vectors() -> None:
    vectors, truth = synthetic_vectors(seed=2, clusters=5, points_per_cluster=180, dim=40)
    encoder = clostera.PQEncoder(num_subquantizers=8, codebook_size=32, iterations=10, seed=2)
    encoder.fit(vectors)

    clusterer = clostera.PQKMeans(encoder=encoder, k=5, iterations=10, seed=2)
    predicted = clusterer.fit_predict(vectors)

    ari = adjusted_rand_score(truth, predicted)
    assert ari > 0.95
    assert clusterer.cluster_centers_.shape == (5, 8)
    assert clusterer.inertia_history_.shape == (10,)


def test_pqkmeans_transform_and_fit_transform_aliases_match_existing_api() -> None:
    vectors, _ = synthetic_vectors(seed=27, clusters=4, points_per_cluster=128, dim=32)
    encoder = clostera.PQEncoder(num_subquantizers=8, codebook_size=24, iterations=8, seed=27)
    encoder.fit(vectors)
    codes = encoder.transform(vectors)

    baseline = clostera.PQKMeans(encoder=encoder, k=4, iterations=8, seed=27)
    expected_labels = baseline.fit_predict(codes)
    expected_predictions = baseline.predict(codes[:64])

    clusterer = clostera.PQKMeans(encoder=encoder, k=4, iterations=8, seed=27)
    actual_labels = clusterer.fit_transform(codes)
    actual_predictions = clusterer.transform(codes[:64])

    np.testing.assert_array_equal(expected_labels, actual_labels)
    np.testing.assert_array_equal(expected_predictions, actual_predictions)


def test_clusterers_reject_missing_k() -> None:
    encoder = clostera.PQEncoder()

    with pytest.raises(ValueError, match="k must be supplied"):
        clostera.Clusterer(k=None, metric="l2")
    with pytest.raises(ValueError, match="k must be supplied"):
        clostera.PQKMeans(encoder=encoder, k=None)
    with pytest.raises(TypeError, match="metric"):
        clostera.Clusterer(k=4)
    with pytest.raises(TypeError, match="unexpected keyword argument 'fastest'"):
        clostera.Clusterer(k=4, metric="l2", fastest=True)
    with pytest.raises(TypeError, match="unexpected keyword argument 'quality_mode'"):
        clostera.Clusterer(k=4, metric="l2", quality_mode="hybrid")


def test_pickled_models_preserve_predictions() -> None:
    vectors, _ = synthetic_vectors(seed=3, clusters=4, points_per_cluster=96, dim=24)
    encoder = clostera.PQEncoder(num_subquantizers=6, codebook_size=24, iterations=8, seed=3)
    encoder.fit(vectors)
    clusterer = clostera.PQKMeans(encoder=encoder, k=4, iterations=8, seed=3)

    baseline = clusterer.fit_predict(vectors)
    reloaded_encoder = pickle.loads(pickle.dumps(encoder))
    reloaded_clusterer = pickle.loads(pickle.dumps(clusterer))

    np.testing.assert_array_equal(encoder.transform(vectors), reloaded_encoder.transform(vectors))
    np.testing.assert_array_equal(baseline, reloaded_clusterer.predict(vectors))


def test_clusterer_transform_matches_predict() -> None:
    vectors, _ = synthetic_vectors(seed=47, clusters=4, points_per_cluster=120, dim=32)
    clusterer = clostera.Clusterer(k=4, metric="euclidean")
    clusterer.fit(vectors)

    via_transform = clusterer.transform(vectors[:64])
    via_predict = clusterer.predict(vectors[:64])

    np.testing.assert_array_equal(via_transform, via_predict)


def test_pickled_clusterer_preserves_predictions() -> None:
    vectors, _ = synthetic_vectors(seed=49, clusters=4, points_per_cluster=120, dim=32)
    clusterer = clostera.Clusterer(k=4, metric="l2")
    baseline = clusterer.fit_transform(vectors)

    restored = pickle.loads(pickle.dumps(clusterer))
    assert restored.algorithm_ == clusterer.algorithm_
    replay = restored.transform(vectors)

    np.testing.assert_array_equal(baseline, replay)


def test_opq_reduces_reconstruction_error_on_mixed_data() -> None:
    vectors = mixed_vectors(seed=9, clusters=6, points_per_cluster=128, dim=64, block_size=8, noise=0.05)

    plain = clostera.PQEncoder(
        num_subquantizers=8,
        codebook_size=16,
        iterations=8,
        seed=9,
        opq_iterations=0,
    )
    plain.fit(vectors)
    plain_mse = np.mean((plain.inverse_transform(plain.transform(vectors)) - vectors) ** 2)

    opq = clostera.PQEncoder(
        num_subquantizers=8,
        codebook_size=16,
        iterations=8,
        seed=9,
        opq_iterations=5,
    )
    opq.fit(vectors)
    opq_mse = np.mean((opq.inverse_transform(opq.transform(vectors)) - vectors) ** 2)

    assert opq.rotation is not None
    assert opq_mse < plain_mse * 0.95


def test_opqmeans_lazy_fits_opq_encoder_from_raw_vectors() -> None:
    vectors, truth = synthetic_vectors(seed=27, clusters=5, points_per_cluster=160, dim=48, spread=0.05)

    clusterer = clostera.OPQMeans(
        k=5,
        iterations=10,
        seed=27,
        num_subquantizers=8,
        codebook_size=32,
        encoder_iterations=10,
    )
    predicted = clusterer.fit_predict(vectors)

    assert isinstance(clusterer.encoder, clostera.OPQEncoder)
    assert clusterer.encoder.opq_iterations == 3
    assert clusterer.encoder.rotation is not None
    ari = adjusted_rand_score(truth, predicted)
    assert ari > 0.9


def test_opqmeans_rejects_plain_encoder() -> None:
    encoder = clostera.PQEncoder(num_subquantizers=8, codebook_size=24, iterations=8, seed=31)
    try:
        clostera.OPQMeans(encoder=encoder, k=4)
    except ValueError as error:
        assert "opq_iterations" in str(error)
    else:
        raise AssertionError("expected OPQMeans to reject a plain PQ encoder")


def test_memmap_vectors_respect_max_ram(tmp_path) -> None:
    vectors, truth = synthetic_vectors(seed=12, clusters=4, points_per_cluster=180, dim=32)
    memmap_path = tmp_path / "vectors.f32"
    writer = np.memmap(memmap_path, mode="w+", dtype=np.float32, shape=vectors.shape)
    writer[:] = vectors
    writer.flush()
    del writer

    memmap_vectors = np.memmap(memmap_path, mode="r", dtype=np.float32, shape=vectors.shape)

    encoder = clostera.PQEncoder(num_subquantizers=8, codebook_size=24, iterations=8, seed=12)
    encoder.fit(memmap_vectors, train_rows=512, max_ram_bytes=256 * 1024)

    clusterer = clostera.PQKMeans(encoder=encoder, k=4, iterations=8, seed=12)
    predicted = clusterer.fit_predict(memmap_vectors, max_ram_bytes=4 * 1024)

    ari = adjusted_rand_score(truth, predicted)
    assert ari > 0.9
