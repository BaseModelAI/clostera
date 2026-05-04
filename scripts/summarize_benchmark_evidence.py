#!/usr/bin/env python3
"""Build README-sized benchmark evidence tables from raw sweep JSON files."""
from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
REAL_JSONS = (
    RESULTS / "grand-pareto-resweep-20260426-postfaiss.json",
    RESULTS / "gist-unlocked-exact-20260427.json",
)
SYNTHETIC_JSON = RESULTS / "synthetic-large-scale-pareto-20260427.json"
QUALITY_TOLERANCE_PCT = 2.5
SPEEDUP_THRESHOLD = 1.5


def scalar(value: Any) -> float | None:
    if isinstance(value, dict):
        value = value.get("median")
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def failed(row: dict[str, Any]) -> bool:
    return bool(row.get("failed") or row.get("failure_type") or row.get("pruned_after_timeout") or row.get("error"))


def method_name(row: dict[str, Any], key: str) -> str:
    return str(row.get("variant") or row.get("method") or key.split(":", 1)[0])


def k_value(row: dict[str, Any], key: str) -> int | None:
    value = scalar(row.get("k"))
    if value is not None:
        return int(value)
    if ":k=" in key:
        try:
            return int(key.rsplit(":k=", 1)[1])
        except ValueError:
            return None
    return None


def elapsed_seconds(row: dict[str, Any]) -> float | None:
    for field in ("end_to_end_seconds", "algorithm_end_to_end_seconds"):
        value = scalar(row.get(field))
        if value is not None:
            return value
    return None


def rows_dim(dataset: dict[str, Any]) -> tuple[int | None, int | None]:
    metadata = dataset.get("metadata") or dataset.get("manifest") or {}
    family = metadata.get("family") if isinstance(metadata.get("family"), dict) else {}

    def read_int(keys: tuple[str, ...]) -> int | None:
        for source in (dataset, metadata, family):
            if not isinstance(source, dict):
                continue
            for key in keys:
                if source.get(key) is None:
                    continue
                try:
                    return int(source[key])
                except (TypeError, ValueError):
                    continue
        return None

    return read_int(("rows", "N_vectors", "n_total")), read_int(("dim", "vector_dim", "D"))


def display_dataset_name(name: str) -> str:
    return name.split("/", 1)[0]


def display_metric_name(metric: str) -> str:
    if metric in {"sqeuclidean", "l2", "euclidean", "squared-l2"}:
        return "l2"
    if metric in {"cosine", "cos", "cosine-similarity", "cosine-sim"}:
        return "cos"
    return metric


def display_score_metric_name(metric: str) -> str:
    return (
        metric.replace("sqeuclidean", "l2")
        .replace("cosine", "cos")
        .replace("cluster_cos_loss", "cos_loss")
    )


def score_for(kind: str, metric: str, row: dict[str, Any]) -> tuple[str, str, float] | tuple[None, None, None]:
    if kind == "real":
        value = scalar(row.get("v_measure"))
        if value is not None:
            return "v_measure", "higher", value
        if metric == "cosine":
            for field, direction in (
                ("assigned_center_cosine", "higher"),
                ("mean_cosine_similarity_full", "higher"),
                ("cluster_cosine_loss", "lower"),
            ):
                value = scalar(row.get(field))
                if value is not None:
                    return field, direction, value
        for field in ("cluster_mse", "cluster_mse_full", "exact_inertia_full", "cluster_sse_per_row"):
            value = scalar(row.get(field))
            if value is not None:
                return field, "lower", value
        return None, None, None

    if metric == "cosine":
        for field in ("cosine_loss_full", "cluster_cosine_loss"):
            value = scalar(row.get(field))
            if value is not None:
                return field, "lower", value
        for field in ("mean_cosine_similarity_full", "assigned_center_cosine"):
            value = scalar(row.get(field))
            if value is not None:
                return field, "higher", value
    for field in ("cluster_mse_full", "cluster_mse", "exact_inertia_full", "cluster_sse_per_row"):
        value = scalar(row.get(field))
        if value is not None:
            return field, "lower", value
    return None, None, None


def is_better(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if left["direction"] == "higher":
        if left["score"] != right["score"]:
            return left["score"] > right["score"]
    else:
        if left["score"] != right["score"]:
            return left["score"] < right["score"]
    return left["time"] < right["time"]


def score_gap_pct(candidate: dict[str, Any], best: dict[str, Any]) -> float:
    if best["direction"] == "higher":
        if best["score"] == 0:
            return 0.0
        return max(0.0, (best["score"] - candidate["score"]) / abs(best["score"]) * 100.0)
    if best["score"] == 0:
        return 0.0
    return max(0.0, (candidate["score"] - best["score"]) / abs(best["score"]) * 100.0)


def within_quality(candidate: dict[str, Any], best: dict[str, Any], tolerance_pct: float) -> bool:
    return score_gap_pct(candidate, best) <= tolerance_pct + 1e-12


def select_auto(row_count: int, dim: int, k: int, metric: str) -> str:
    metric = "sqeuclidean" if metric in {"l2", "euclidean", "sqeuclidean", "squared-l2"} else "cosine"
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


def collect_candidates() -> tuple[dict[tuple[Any, ...], dict[str, dict[str, Any]]], list[dict[str, Any]]]:
    candidates: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    datasets: dict[str, dict[str, Any]] = {}

    for path in REAL_JSONS:
        payload = json.loads(path.read_text())
        for dataset_name, dataset in payload["datasets"].items():
            row_count, dim = rows_dim(dataset)
            output_kind = "ann" if str(dataset.get("kind", "")).startswith("ann") else "real"
            datasets[dataset_name] = {
                "dataset": display_dataset_name(dataset_name),
                "kind": output_kind,
                "rows": row_count,
                "dim": dim,
                "true_k": dataset.get("true_k"),
                "k_grid": ",".join(str(k) for k in dataset.get("k_grid", [])),
                "metrics": ",".join(display_metric_name(metric) for metric in dataset.get("metrics", {}).keys()),
            }
            for metric, metric_payload in dataset.get("metrics", {}).items():
                for section in ("clostera", "faiss"):
                    for key, result in metric_payload.get(section, {}).items():
                        if not isinstance(result, dict) or failed(result):
                            continue
                        k = k_value(result, key)
                        elapsed = elapsed_seconds(result)
                        score_metric, direction, score = score_for("real", metric, result)
                        if k is None or elapsed is None or score is None:
                            continue
                        group_key = (dataset_name, output_kind, row_count, dim, metric, k)
                        variant = method_name(result, key)
                        row = {
                            "variant": variant,
                            "time": elapsed,
                            "score": score,
                            "score_metric": score_metric,
                            "direction": direction,
                        }
                        old = candidates[group_key].get(variant)
                        if old is None or is_better(row, old):
                            candidates[group_key][variant] = row

    synthetic = json.loads(SYNTHETIC_JSON.read_text())
    for dataset_name, dataset in synthetic["datasets"].items():
        row_count, dim = rows_dim(dataset)
        datasets[dataset_name] = {
            "dataset": display_dataset_name(dataset_name),
            "kind": "synthetic",
            "rows": row_count,
            "dim": dim,
            "true_k": dataset.get("true_k"),
            "k_grid": ",".join(str(k) for k in dataset.get("k_grid", [])),
            "metrics": ",".join(display_metric_name(metric) for metric in dataset.get("metrics", {}).keys()),
        }
        for metric, metric_payload in dataset.get("metrics", {}).items():
            for section in ("clostera", "faiss"):
                for key, result in metric_payload.get(section, {}).items():
                    if not isinstance(result, dict) or failed(result):
                        continue
                    k = k_value(result, key)
                    elapsed = elapsed_seconds(result)
                    score_metric, direction, score = score_for("synthetic", metric, result)
                    if k is None or elapsed is None or score is None:
                        continue
                    group_key = (dataset_name, "synthetic", row_count, dim, metric, k)
                    variant = method_name(result, key)
                    row = {
                        "variant": variant,
                        "time": elapsed,
                        "score": score,
                        "score_metric": score_metric,
                        "direction": direction,
                    }
                    old = candidates[group_key].get(variant)
                    if old is None or is_better(row, old):
                        candidates[group_key][variant] = row

    return candidates, sorted(datasets.values(), key=lambda row: (row["kind"], row["dataset"]))


def choose_rows(candidates: dict[tuple[Any, ...], dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, variants in sorted(candidates.items()):
        dataset, kind, row_count, dim, metric, k = key
        ordered = sorted(variants.values(), key=lambda item: item["time"])
        best = ordered[0]
        for candidate in ordered[1:]:
            if is_better(candidate, best):
                best = candidate

        qualifying = [
            candidate
            for candidate in ordered
            if within_quality(candidate, best, QUALITY_TOLERANCE_PCT)
            and best["time"] / candidate["time"] >= SPEEDUP_THRESHOLD
        ]
        quality_speed = min(qualifying, key=lambda item: item["time"]) if qualifying else best

        auto_name = select_auto(int(row_count), int(dim), int(k), str(metric))
        auto = variants.get(auto_name)
        if auto is None:
            auto_name = ""
            auto = {
                "variant": "",
                "time": math.nan,
                "score": math.nan,
                "score_metric": display_score_metric_name(str(best["score_metric"])),
                "direction": best["direction"],
            }

        rows.append(
            {
                "dataset": display_dataset_name(str(dataset)),
                "kind": kind,
                "N_vectors": row_count,
                "vector_dim": dim,
                "metric": display_metric_name(str(metric)),
                "K": k,
                "score_metric": display_score_metric_name(str(best["score_metric"])),
                "score_direction": best["direction"],
                "candidate_count": len(variants),
                "best_quality_variant": best["variant"],
                "best_quality_score": best["score"],
                "best_quality_time_s": best["time"],
                "quality_speed_variant": quality_speed["variant"],
                "quality_speed_score": quality_speed["score"],
                "quality_speed_time_s": quality_speed["time"],
                "quality_speed_score_gap_pct": score_gap_pct(quality_speed, best),
                "quality_speed_speedup_vs_best": best["time"] / quality_speed["time"],
                "auto_variant": auto_name,
                "auto_score": auto["score"],
                "auto_time_s": auto["time"],
                "auto_score_gap_pct": score_gap_pct(auto, best) if auto_name else math.nan,
                "auto_speedup_vs_best": best["time"] / auto["time"] if auto_name else math.nan,
                "auto_matches_quality_speed": auto_name == quality_speed["variant"],
            }
        )
    return rows


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    if not values:
        return math.nan
    pos = (len(values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["kind"], int(row["N_vectors"]), int(row["vector_dim"]))].append(row)

    summary: list[dict[str, Any]] = []
    for (dataset, kind, row_count, dim), group in sorted(groups.items()):
        auto_gaps = [float(row["auto_score_gap_pct"]) for row in group if not math.isnan(float(row["auto_score_gap_pct"]))]
        auto_speedups = [float(row["auto_speedup_vs_best"]) for row in group if not math.isnan(float(row["auto_speedup_vs_best"]))]
        heuristic_gaps = [float(row["quality_speed_score_gap_pct"]) for row in group]
        heuristic_speedups = [float(row["quality_speed_speedup_vs_best"]) for row in group]
        auto_choices = Counter(str(row["auto_variant"]) for row in group)
        quality_speed_choices = Counter(str(row["quality_speed_variant"]) for row in group)
        best_choices = Counter(str(row["best_quality_variant"]) for row in group)
        summary.append(
            {
                "dataset": display_dataset_name(str(dataset)),
                "kind": kind,
                "N_vectors": row_count,
                "vector_dim": dim,
                "cells": len(group),
                "K_values": ",".join(str(k) for k in sorted({int(row["K"]) for row in group})),
                "metrics": ",".join(sorted({str(row["metric"]) for row in group})),
                "auto_top_choices": "; ".join(f"{name}:{count}" for name, count in auto_choices.most_common(3)),
                "best_quality_top_choices": "; ".join(f"{name}:{count}" for name, count in best_choices.most_common(3)),
                "quality_speed_top_choices": "; ".join(f"{name}:{count}" for name, count in quality_speed_choices.most_common(3)),
                "auto_matches_quality_speed_cells": sum(1 for row in group if row["auto_matches_quality_speed"]),
                "median_auto_score_gap_pct": statistics.median(auto_gaps) if auto_gaps else math.nan,
                "p95_auto_score_gap_pct": percentile(auto_gaps, 0.95),
                "median_auto_speedup_vs_best": statistics.median(auto_speedups) if auto_speedups else math.nan,
                "median_quality_speed_score_gap_pct": statistics.median(heuristic_gaps),
                "median_quality_speed_speedup_vs_best": statistics.median(heuristic_speedups),
            }
        )
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    candidates, datasets = collect_candidates()
    rows = choose_rows(candidates)
    summary = summarize(rows)
    write_csv(RESULTS / "readme_dataset_matrix_20260504.csv", datasets)
    write_csv(RESULTS / "readme_quality_speed_winners_20260504.csv", rows)
    write_csv(RESULTS / "readme_auto_vs_quality_summary_20260504.csv", summary)
    print(f"wrote {len(datasets)} datasets, {len(rows)} dataset/metric/K cells, {len(summary)} summaries")


if __name__ == "__main__":
    main()
