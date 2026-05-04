#!/usr/bin/env python3
from __future__ import annotations

import base64
import json
from pathlib import Path

_CELL_COUNTER = 0


def next_cell_id() -> str:
    global _CELL_COUNTER
    _CELL_COUNTER += 1
    return f"cell-{_CELL_COUNTER:04d}"


def markdown_cell(source: str, *, attachments: dict | None = None) -> dict:
    cell = {
        "cell_type": "markdown",
        "id": next_cell_id(),
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }
    if attachments is not None:
        cell["attachments"] = attachments
    return cell


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": next_cell_id(),
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def image_cell(assets_dir: Path, filename: str, alt: str, *, lead: str = "") -> dict:
    payload = base64.b64encode((assets_dir / filename).read_bytes()).decode("ascii")
    source = ""
    if lead:
        source += lead.rstrip() + "\n\n"
    source += f"![{alt}](attachment:{filename})\n"
    return markdown_cell(source, attachments={filename: {"image/png": payload}})


def build_notebook() -> dict:
    global _CELL_COUNTER
    _CELL_COUNTER = 0

    repo_root = Path(__file__).resolve().parents[1]
    assets_dir = repo_root / "docs" / "assets"

    cells = [
        markdown_cell(
            """# clostera Tutorial

This notebook is a **hands-on tutorial** for using `clostera`, the Rust rewrite of the original `pqkmeans` project. It focuses on the public API and the workflows you are most likely to use in practice:

1. Use the high-level `Clusterer` API
2. Cluster with a known number of clusters (`K`)
3. Reuse a fitted model with `transform(...)`
4. Pick a concrete algorithm when you need one
5. Inspect the algorithm selected by `algorithm="auto"`
6. Stream directly from parquet
7. Bound RAM with `numpy.memmap` and `max_ram_bytes`
8. Drop into the advanced encoder/clusterer API when you need it
9. Persist models with `pickle`

The README carries the benchmark story. This notebook is about **how to use the library well**.
"""
        ),
        image_cell(
            assets_dir,
            "clostera_hero.png",
            "clostera benchmark hero",
            lead="A quick visual summary of the project before diving into the API.",
        ),
        code_cell(
            """from pathlib import Path
import json
import pickle
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import adjusted_rand_score

import clostera


ROOT = Path.cwd()
if not (ROOT / "docs").exists():
    ROOT = ROOT.parent

plt.style.use("seaborn-v0_8-whitegrid")
np.set_printoptions(precision=3, suppress=True)
"""
        ),
        markdown_cell(
            """## 1. Build a deterministic toy dataset

We will use a simple clustered synthetic dataset for most of the notebook. The generator is fully deterministic so the tutorial is repeatable.
"""
        ),
        code_cell(
            """rng = np.random.default_rng(7)
cluster_centers = rng.normal(scale=3.0, size=(6, 64)).astype(np.float32)

blocks = []
truth = []
for label, center in enumerate(cluster_centers):
    block = center + 0.15 * rng.normal(size=(400, 64)).astype(np.float32)
    blocks.append(block)
    truth.extend([label] * len(block))

vectors = np.vstack(blocks).astype(np.float32, copy=False)
truth = np.asarray(truth, dtype=np.int32)

shuffle = rng.permutation(len(vectors))
vectors = np.ascontiguousarray(vectors[shuffle])
truth = truth[shuffle]

print("vectors:", vectors.shape, vectors.dtype)
print("truth labels:", truth.shape, truth.dtype)
"""
        ),
        code_cell(
            """plt.figure(figsize=(6, 5))
plt.scatter(vectors[:, 0], vectors[:, 1], c=truth, s=10, cmap="tab10", alpha=0.75)
plt.title("Toy dataset projected onto the first two dimensions")
plt.xlabel("x0")
plt.ylabel("x1")
plt.show()
"""
        ),
        markdown_cell(
            """## 2. Start with the high-level `Clusterer`

For most users, this is the right entry point. `Clusterer` hides the encoder/clusterer split and gives you a simple `fit`, `transform`, and `fit_transform` surface. Pass `K`, pass the metric, and keep `algorithm="auto"` unless you want a specific backend.
"""
        ),
        code_cell(
            """clusterer = clostera.Clusterer(k=6, metric="euclidean")  # k = number of clusters
labels = clusterer.fit_transform(vectors)
ari = adjusted_rand_score(truth, labels)

print("ARI:", round(ari, 4))
print("selected_k_ (number of clusters):", clusterer.selected_k_)
print("selected algorithm:", clusterer.algorithm_)
print("clusterer type:", type(clusterer.clusterer_).__name__)
"""
        ),
        markdown_cell(
            """## 3. `transform(...)` predicts labels for new vectors

After fitting, `transform(...)` gives you cluster labels for new raw vectors. `predict(...)` is also available as an alias, but the high-level tutorial sticks to the simpler `fit` / `transform` / `fit_transform` vocabulary.
"""
        ),
        code_cell(
            """new_labels = clusterer.transform(vectors[:256])

print("new_labels shape:", new_labels.shape)
print("cluster_centers_:", clusterer.cluster_centers_.shape)
print("inertia_history_:", np.round(clusterer.inertia_history_[:5], 4))
"""
        ),
        code_cell(
            """if isinstance(clusterer.clusterer_, clostera.DenseKMeans):
    display_centers = clusterer.cluster_centers_
else:
    display_centers = clusterer.encoder_.inverse_transform(clusterer.cluster_centers_)

plt.figure(figsize=(6, 5))
plt.scatter(vectors[:, 0], vectors[:, 1], c=labels, s=10, cmap="tab10", alpha=0.4)
plt.scatter(display_centers[:, 0], display_centers[:, 1], c="white", s=140, marker="X", edgecolors="black")
plt.title("Cluster assignments and centers")
plt.xlabel("x0")
plt.ylabel("x1")
plt.show()
"""
        ),
        markdown_cell(
            """## 4. Pin a concrete algorithm

`algorithm="clostera-dense-exact-row"` selects one concrete backend from the public algorithm registry. Use this pattern when you deliberately want a specific implementation instead of the auto selector.
"""
        ),
        code_cell(
            """pinned_clusterer = clostera.Clusterer(k=6, metric="euclidean", algorithm="clostera-dense-exact-row")
pinned_labels = pinned_clusterer.fit_transform(vectors)

print("pinned algorithm:", pinned_clusterer.algorithm_)
print("pinned clusterer type:", type(pinned_clusterer.clusterer_).__name__)
print("pinned ARI:", round(adjusted_rand_score(truth, pinned_labels), 4))
"""
        ),
        markdown_cell(
            """## 5. Let `clostera` choose the algorithm automatically

Pass explicit `K` and `metric`, then keep `algorithm="auto"` to use the benchmark-derived `{N, D, K, metric}` selector.
"""
        ),
        code_cell(
            """auto_clusterer = clostera.Clusterer(k=6, metric="euclidean", algorithm="auto")
auto_labels = auto_clusterer.fit_transform(vectors)

print("selected algorithm:", auto_clusterer.algorithm_)
print("auto algorithm ARI:", round(adjusted_rand_score(truth, auto_labels), 4))
"""
        ),
        code_cell(
            """pd.DataFrame(
    [{"k": auto_clusterer.selected_k_, "algorithm": auto_clusterer.algorithm_}]
)
"""
        ),
        markdown_cell(
            """## 6. Stream directly from parquet

The common API accepts parquet files directly. If the file contains numeric scalar columns, `clostera` will stack them into a dense matrix automatically.
"""
        ),
        code_cell(
            """with tempfile.TemporaryDirectory() as tmp_dir:
    tmp_dir = Path(tmp_dir)
    parquet_path = tmp_dir / "vectors.parquet"

    table = pa.table({f"f{i}": pa.array(vectors[:, i]) for i in range(vectors.shape[1])})
    pq.write_table(table, parquet_path)

    parquet_clusterer = clostera.Clusterer(k=6, metric="euclidean")
    parquet_labels = parquet_clusterer.fit_transform(
        parquet_path,
        batch_size=512,
    )

    print("encoder type:", type(parquet_clusterer.encoder_).__name__)
    print("parquet ARI:", round(adjusted_rand_score(truth, parquet_labels), 4))
"""
        ),
        markdown_cell(
            """## 7. Keep RAM bounded with `numpy.memmap` and `max_ram_bytes`

For large raw-vector datasets, the intended out-of-core inputs are parquet files and `numpy.memmap` arrays. `clostera` can keep its own working set bounded while streaming raw vectors and spilling PQ codes to disk when needed.
"""
        ),
        code_cell(
            """with tempfile.TemporaryDirectory() as tmp_dir:
    tmp_dir = Path(tmp_dir)
    memmap_path = tmp_dir / "vectors.f32"

    writer = np.memmap(memmap_path, mode="w+", dtype=np.float32, shape=vectors.shape)
    writer[:] = vectors
    writer.flush()
    del writer

    memmap_vectors = np.memmap(memmap_path, mode="r", dtype=np.float32, shape=vectors.shape)

    bounded_clusterer = clostera.Clusterer(k=6, metric="euclidean")
    bounded_labels = bounded_clusterer.fit_transform(memmap_vectors, max_ram_bytes=768 * 1024)

    print("bounded encoder:", type(bounded_clusterer.encoder_).__name__)
    print("bounded ARI:", round(adjusted_rand_score(truth, bounded_labels), 4))
"""
        ),
        markdown_cell(
            """## 8. Advanced API: explicit encoders, PQ codes, and reconstruction

Most users can stop at `Clusterer`. The explicit encoder/clusterer split is still available when you want to reuse PQ codes across multiple clustering runs, or when you want to inspect PQ-vs-OPQ reconstruction quality directly.
"""
        ),
        code_cell(
            """plain_encoder = clostera.PQEncoder()
plain_codes = plain_encoder.fit_transform(vectors)
plain_clusterer = clostera.PQKMeans(encoder=plain_encoder, k=6)
plain_labels = plain_clusterer.fit_transform(plain_codes)

opq_encoder = clostera.OPQEncoder()
opq_codes = opq_encoder.fit_transform(vectors)
opq_clusterer = clostera.OPQMeans(encoder=opq_encoder, k=6)
opq_labels = opq_clusterer.fit_transform(opq_codes)

mixed_rng = np.random.default_rng(9)
base = mixed_rng.normal(size=(4096, 64)).astype(np.float32)
rotation = np.linalg.qr(mixed_rng.normal(size=(64, 64)))[0].astype(np.float32)
mixed_vectors = np.ascontiguousarray(base @ rotation, dtype=np.float32)

recon_plain = clostera.PQEncoder()
recon_plain_codes = recon_plain.fit_transform(mixed_vectors)
plain_mse = np.mean((recon_plain.inverse_transform(recon_plain_codes) - mixed_vectors) ** 2)

recon_opq = clostera.OPQEncoder()
recon_opq_codes = recon_opq.fit_transform(mixed_vectors)
opq_mse = np.mean((recon_opq.inverse_transform(recon_opq_codes) - mixed_vectors) ** 2)

pd.DataFrame(
    [
        {
            "mode": "PQ",
            "clustering_ari": adjusted_rand_score(truth, plain_labels),
            "reconstruction_mse": plain_mse,
        },
        {
            "mode": "PQ + OPQ",
            "clustering_ari": adjusted_rand_score(truth, opq_labels),
            "reconstruction_mse": opq_mse,
        },
    ]
)
"""
        ),
        markdown_cell(
            """## 9. Persist models with `pickle`

The high-level `Clusterer` object can be serialized with Python pickling, which is convenient for small experiments and simple deployment flows.
"""
        ),
        code_cell(
            """blob = pickle.dumps(clusterer)
restored = pickle.loads(blob)

restored_labels = restored.transform(vectors)

print("pickle round-trip preserves predictions:", np.array_equal(labels, restored_labels))
"""
        ),
        markdown_cell(
            """## 10. Practical rules of thumb

- Use **`Clusterer`** first unless you have a concrete reason to split the encoder from the clusterer.
- Choose **`metric`** explicitly: `"euclidean"` / `"l2"` or `"cosine"` / `"cosine-similarity"`.
- Use **`algorithm="auto"`** to let Clostera pick from the exposed algorithm registry.
- Use **`clostera.available_metrics()`** to inspect supported metric spellings.
- Use **`clostera.available_algorithms()`** to inspect every concrete algorithm name before pinning one.
- Choose **`K` explicitly**; auto-K is disabled until it has enough benchmark coverage.
- Use **parquet** or **`numpy.memmap`** inputs together with `max_ram_bytes` when the original float vectors are too large to hold comfortably in RAM.
- Use **precomputed PQ codes** if you want to cluster repeatedly with the same encoding but different downstream settings.
"""
        ),
        markdown_cell(
            """## 11. Where to go next

The README contains the full benchmark story, published plots, and reproduction commands. After working through this notebook, the next useful references are:

- `README.md` for performance results and packaging details
- `python/clostera/api.py` for the public Python API and the advanced low-level entry points
- `tests/` for small deterministic usage examples
"""
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.13",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    output_path = Path(__file__).resolve().parents[1] / "notebooks" / "clostera_showcase.ipynb"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(build_notebook(), indent=2) + "\n")
    print(output_path)


if __name__ == "__main__":
    main()
