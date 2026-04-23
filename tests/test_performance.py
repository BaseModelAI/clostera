from __future__ import annotations

import time

import numpy as np
import pytest

import clostera
from tests.test_correctness import synthetic_vectors


@pytest.mark.performance
def test_end_to_end_performance_smoke() -> None:
    vectors, _ = synthetic_vectors(seed=5, clusters=8, points_per_cluster=2_500, dim=64)
    train = vectors[:4_096]

    encoder = clostera.PQEncoder(num_subquantizers=8, codebook_size=32, iterations=8, seed=5)

    start = time.perf_counter()
    encoder.fit(train)
    fit_seconds = time.perf_counter() - start

    start = time.perf_counter()
    codes = encoder.transform(vectors)
    encode_seconds = time.perf_counter() - start

    clusterer = clostera.PQKMeans(encoder=encoder, k=8, iterations=8, seed=5)
    start = time.perf_counter()
    labels = clusterer.fit_predict(codes)
    cluster_seconds = time.perf_counter() - start

    encode_rate = len(vectors) / encode_seconds
    cluster_rate = len(vectors) / cluster_seconds

    print(
        f"fit={fit_seconds:.3f}s encode={encode_seconds:.3f}s "
        f"cluster={cluster_seconds:.3f}s encode_rate={encode_rate:.0f}/s cluster_rate={cluster_rate:.0f}/s"
    )

    assert labels.shape == (len(vectors),)
    assert encode_rate > 10_000
    assert cluster_rate > 2_000
