#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from datasets import concatenate_datasets, load_dataset
from huggingface_hub import model_info
from sklearn.datasets import fetch_20newsgroups
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoTokenizer,
    CLIPModel,
    CLIPProcessor,
)
from torchvision.datasets import CIFAR100, FashionMNIST

from hardening_utils import ensure_parent, set_thread_environment


IMAGE_DATASETS = {"fashion-mnist", "cifar100", "imagenet-1k"}
TEXT_DATASETS = {"20newsgroups", "ag-news", "dbpedia-14"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build labeled embedding datasets for clostera hardening benchmarks.")
    parser.add_argument(
        "--dataset",
        choices=[
            "fashion-mnist",
            "cifar100",
            "imagenet-1k",
            "20newsgroups",
            "ag-news",
            "dbpedia-14",
        ],
        required=True,
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


class ParquetVectorWriter:
    def __init__(self, *, path: Path, dim: int) -> None:
        ensure_parent(path)
        self.path = path
        self.dim = int(dim)
        self._schema = pa.schema([("vector", pa.list_(pa.float32(), list_size=self.dim))])
        self._writer = pq.ParquetWriter(path, self._schema, compression="zstd")

    def write(self, vectors: np.ndarray) -> None:
        array = np.ascontiguousarray(vectors, dtype=np.float32)
        flat = pa.array(array.reshape(-1), type=pa.float32())
        column = pa.FixedSizeListArray.from_arrays(flat, self.dim)
        self._writer.write_table(pa.table({"vector": column}, schema=self._schema))

    def close(self) -> None:
        self._writer.close()


class ParquetLabelWriter:
    def __init__(self, *, path: Path) -> None:
        ensure_parent(path)
        self.path = path
        self._schema = pa.schema([("label", pa.int64())])
        self._writer = pq.ParquetWriter(path, self._schema, compression="zstd")

    def write(self, labels: np.ndarray) -> None:
        column = pa.array(np.asarray(labels, dtype=np.int64), type=pa.int64())
        self._writer.write_table(pa.table({"label": column}, schema=self._schema))

    def close(self) -> None:
        self._writer.close()


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    array = np.ascontiguousarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return np.ascontiguousarray(array / norms, dtype=np.float32)


def extract_embedding_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    if hasattr(value, "image_embeds") and value.image_embeds is not None:
        return value.image_embeds
    if hasattr(value, "pooler_output") and value.pooler_output is not None:
        return value.pooler_output
    if hasattr(value, "last_hidden_state") and value.last_hidden_state is not None:
        return value.last_hidden_state[:, 0]
    raise TypeError(f"unsupported embedding output type: {type(value)!r}")


def configure_threads(threads: int) -> None:
    set_thread_environment(int(threads))
    torch.set_num_threads(int(threads))
    torch.set_num_interop_threads(1)


def model_revision(repo_id: str) -> str:
    return str(model_info(repo_id).sha)


def yield_fashion_mnist(root: Path, batch_size: int) -> Iterator[tuple[list[Any], np.ndarray]]:
    train = FashionMNIST(root=str(root), train=True, download=True)
    test = FashionMNIST(root=str(root), train=False, download=True)
    images: list[Any] = []
    labels: list[int] = []
    for dataset in (train, test):
        for image, label in dataset:
            images.append(image.convert("RGB"))
            labels.append(int(label))
            if len(images) >= batch_size:
                yield images, np.asarray(labels, dtype=np.int64)
                images, labels = [], []
    if images:
        yield images, np.asarray(labels, dtype=np.int64)


def yield_cifar100(root: Path, batch_size: int) -> Iterator[tuple[list[Any], np.ndarray]]:
    train = CIFAR100(root=str(root), train=True, download=True)
    test = CIFAR100(root=str(root), train=False, download=True)
    images: list[Any] = []
    labels: list[int] = []
    for dataset in (train, test):
        for image, label in dataset:
            images.append(image.convert("RGB"))
            labels.append(int(label))
            if len(images) >= batch_size:
                yield images, np.asarray(labels, dtype=np.int64)
                images, labels = [], []
    if images:
        yield images, np.asarray(labels, dtype=np.int64)


def yield_hf_images(name: str, split: str, cache_dir: Path, batch_size: int) -> Iterator[tuple[list[Any], np.ndarray, str]]:
    dataset = load_dataset(name, split=split, cache_dir=str(cache_dir))
    fingerprint = str(dataset._fingerprint)
    images: list[Any] = []
    labels: list[int] = []
    for row in dataset:
        images.append(row["image"].convert("RGB"))
        labels.append(int(row["label"]))
        if len(images) >= batch_size:
            yield images, np.asarray(labels, dtype=np.int64), fingerprint
            images, labels = [], []
    if images:
        yield images, np.asarray(labels, dtype=np.int64), fingerprint


def yield_text_dataset(name: str, cache_dir: Path, batch_size: int) -> tuple[Iterator[tuple[list[str], np.ndarray]], dict[str, Any]]:
    if name == "20newsgroups":
        bunch = fetch_20newsgroups(subset="all", data_home=str(cache_dir), remove=())
        texts = [str(text) for text in bunch.data]
        labels = np.asarray(bunch.target, dtype=np.int64)
        metadata = {
            "source": "sklearn.datasets.fetch_20newsgroups",
            "class_names": list(bunch.target_names),
            "fingerprint": hashlib.sha256("\n".join(texts[:1024]).encode("utf-8")).hexdigest(),
        }

        def iterator() -> Iterator[tuple[list[str], np.ndarray]]:
            for start in range(0, len(texts), batch_size):
                end = min(start + batch_size, len(texts))
                yield texts[start:end], labels[start:end]

        return iterator(), metadata

    if name == "ag-news":
        train = load_dataset("ag_news", split="train", cache_dir=str(cache_dir))
        test = load_dataset("ag_news", split="test", cache_dir=str(cache_dir))
        dataset = concatenate_datasets([train, test])
        metadata = {"source": "hf://ag_news", "fingerprint": str(dataset._fingerprint)}
    elif name == "dbpedia-14":
        train = load_dataset("dbpedia_14", split="train", cache_dir=str(cache_dir))
        test = load_dataset("dbpedia_14", split="test", cache_dir=str(cache_dir))
        dataset = concatenate_datasets([train, test])
        metadata = {"source": "hf://dbpedia_14", "fingerprint": str(dataset._fingerprint)}
    else:  # pragma: no cover - guarded by argparse
        raise ValueError(f"unsupported text dataset {name}")

    def iterator() -> Iterator[tuple[list[str], np.ndarray]]:
        texts: list[str] = []
        labels: list[int] = []
        for row in dataset:
            text = row.get("text")
            if text is None:
                title = row.get("title", "")
                content = row.get("content", row.get("description", ""))
                text = f"{title}\n{content}".strip()
            texts.append(str(text))
            labels.append(int(row["label"]))
            if len(texts) >= batch_size:
                yield texts, np.asarray(labels, dtype=np.int64)
                texts, labels = [], []
        if texts:
            yield texts, np.asarray(labels, dtype=np.int64)

    return iterator(), metadata


def build_image_embeddings(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = args.output_dir
    raw_root = args.cache_root / "raw" / args.dataset
    model_root = args.cache_root / "models"
    ensure_parent(output_dir / "manifest.json")

    if args.dataset in {"fashion-mnist", "cifar100"}:
        model_id = "openai/clip-vit-base-patch32"
        revision = model_revision(model_id)
        processor = CLIPProcessor.from_pretrained(model_id, revision=revision, cache_dir=str(model_root))
        model = CLIPModel.from_pretrained(model_id, revision=revision, cache_dir=str(model_root))
        model.eval()
        dim = 512
        if args.dataset == "fashion-mnist":
            source_iter = yield_fashion_mnist(raw_root, args.batch_size)
            dataset_rows = 70_000
            class_count = 10
        else:
            source_iter = yield_cifar100(raw_root, args.batch_size)
            dataset_rows = 60_000
            class_count = 100
        fingerprint = None
        source_name = args.dataset
    else:
        model_id = "facebook/dinov2-base"
        revision = model_revision(model_id)
        processor = AutoImageProcessor.from_pretrained(model_id, revision=revision, cache_dir=str(model_root))
        model = AutoModel.from_pretrained(model_id, revision=revision, cache_dir=str(model_root))
        model.eval()
        dim = 768
        image_iter = yield_hf_images("ILSVRC/imagenet-1k", "train", args.cache_root / "hf", args.batch_size)
        first_batch = next(image_iter)

        def prepend_first() -> Iterator[tuple[list[Any], np.ndarray]]:
            yield first_batch[0], first_batch[1]
            for images, labels, _fingerprint in image_iter:
                yield images, labels

        source_iter = prepend_first()
        fingerprint = first_batch[2]
        dataset_rows = 1_281_167
        class_count = 1_000
        source_name = "ILSVRC/imagenet-1k"

    vectors_writer = ParquetVectorWriter(path=output_dir / "vectors.parquet", dim=dim)
    labels_writer = ParquetLabelWriter(path=output_dir / "labels.parquet")
    rows_written = 0
    progress_every = 10_000
    try:
        with torch.inference_mode():
            for images, labels in source_iter:
                batch = processor(images=images, return_tensors="pt")
                if hasattr(model, "get_image_features"):
                    embeddings = model.get_image_features(**batch)
                else:
                    outputs = model(**batch)
                    embeddings = outputs
                encoded = l2_normalize(extract_embedding_tensor(embeddings).detach().cpu().numpy())
                vectors_writer.write(encoded)
                labels_writer.write(labels)
                rows_written += len(labels)
                if rows_written % progress_every < len(labels):
                    print(
                        json.dumps(
                            {
                                "dataset": args.dataset,
                                "stage": "embedding",
                                "rows_written": rows_written,
                                "rows_total": dataset_rows,
                            }
                        ),
                        flush=True,
                    )
    finally:
        vectors_writer.close()
        labels_writer.close()

    manifest = {
        "dataset": args.dataset,
        "source": source_name,
        "rows": rows_written,
        "dim": dim,
        "class_count": class_count,
        "embedding_model": model_id,
        "embedding_revision": revision,
        "embedding_backend": "transformers",
        "normalized_l2": True,
        "cache_root": str(args.cache_root),
        "raw_fingerprint": fingerprint,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def build_text_embeddings(args: argparse.Namespace) -> dict[str, Any]:
    from sentence_transformers import SentenceTransformer

    output_dir = args.output_dir
    ensure_parent(output_dir / "manifest.json")
    model_id = "sentence-transformers/all-MiniLM-L6-v2"
    revision = model_revision(model_id)
    model = SentenceTransformer(
        model_id,
        revision=revision,
        cache_folder=str(args.cache_root / "models"),
        device="cpu",
    )
    texts_iter, text_metadata = yield_text_dataset(args.dataset, args.cache_root / "raw", args.batch_size)
    vectors_writer = ParquetVectorWriter(path=output_dir / "vectors.parquet", dim=384)
    labels_writer = ParquetLabelWriter(path=output_dir / "labels.parquet")
    rows_written = 0
    class_ids: set[int] = set()
    progress_every = 10_000
    try:
        for texts, labels in texts_iter:
            embeddings = model.encode(
                texts,
                batch_size=len(texts),
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            vectors_writer.write(np.asarray(embeddings, dtype=np.float32))
            labels_writer.write(labels)
            rows_written += len(labels)
            class_ids.update(int(label) for label in labels)
            if rows_written % progress_every < len(labels):
                print(
                    json.dumps(
                        {
                            "dataset": args.dataset,
                            "stage": "embedding",
                            "rows_written": rows_written,
                        }
                    ),
                    flush=True,
                )
    finally:
        vectors_writer.close()
        labels_writer.close()

    manifest = {
        "dataset": args.dataset,
        "source": text_metadata["source"],
        "rows": rows_written,
        "dim": 384,
        "class_count": len(class_ids),
        "embedding_model": model_id,
        "embedding_revision": revision,
        "embedding_backend": "sentence-transformers",
        "normalized_l2": True,
        "cache_root": str(args.cache_root),
        "raw_fingerprint": text_metadata["fingerprint"],
        "class_names": text_metadata.get("class_names"),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    args = parse_args()
    configure_threads(args.threads)
    os.environ.setdefault("HF_HOME", str(args.cache_root / "hf-home"))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(args.cache_root / "hf-hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(args.cache_root / "hf-datasets"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(args.cache_root / "hf-models"))

    if args.output_dir.exists() and not args.force:
        manifest_path = args.output_dir / "manifest.json"
        if manifest_path.exists():
            print(json.dumps(json.loads(manifest_path.read_text()), indent=2))
            return

    if args.dataset in IMAGE_DATASETS:
        manifest = build_image_embeddings(args)
    elif args.dataset in TEXT_DATASETS:
        manifest = build_text_embeddings(args)
    else:  # pragma: no cover - guarded by argparse
        raise ValueError(f"unsupported dataset {args.dataset}")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
