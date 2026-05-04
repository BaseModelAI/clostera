#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

import clostera


plt.rcParams.update(
    {
        "axes.labelsize": 13,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "legend.fontsize": 11.5,
        "legend.title_fontsize": 12,
    }
)


VARIANT_ALIASES = {
    "original": "original",
    "baseline": "baseline",
    "enhanced_simd": "enhanced_simd",
    "enhanced_opq": "enhanced_opq",
}

VARIANT_LABELS = {
    "original": "original",
    "baseline": "Rust Baseline",
    "enhanced_simd": "clostera-fastest",
    "enhanced_opq": "clostera-quality",
}

VARIANT_SHORT_LABELS = {
    "original": "original",
    "baseline": "Baseline",
    "enhanced_simd": "clostera-fastest",
    "enhanced_opq": "clostera-quality",
}

VARIANT_COLORS = {
    "original": "#b56576",
    "baseline": "#6c757d",
    "enhanced_simd": "#2a9d8f",
    "enhanced_opq": "#264653",
}

SCENARIO_MARKERS = {
    "gaussian_10m_256": "o",
    "anisotropic_10m_256": "s",
    "student_t_10m_256": "D",
    "block_mixed_10m_2048": "^",
}

SCENARIO_LABELS = {
    "gaussian_10m_256": "Gaussian",
    "anisotropic_10m_256": "Anisotropic",
    "student_t_10m_256": "Student-t",
    "block_mixed_10m_2048": "Block-mixed 2048D",
}

DISTINCT_CLUSTER_COLORS = [
    "#0057b8",
    "#d7263d",
    "#2ca02c",
    "#ff7f0e",
    "#7a3db8",
    "#00a6d6",
    "#bcbd22",
    "#e83e8c",
    "#8c564b",
    "#17becf",
    "#c77d00",
    "#6f2dbd",
    "#3a86ff",
    "#ff006e",
    "#588157",
    "#ffbe0b",
    "#4361ee",
    "#8338ec",
    "#ef476f",
    "#4d4d4d",
]

PUBLIC_VARIANTS = ["original", "enhanced_simd", "enhanced_opq"]
PUBLIC_CLUSTER_VARIANTS = ["original", "enhanced_simd"]


def cluster_cmap(cluster_count: int) -> plt.matplotlib.colors.ListedColormap:
    if cluster_count <= len(DISTINCT_CLUSTER_COLORS):
        colors = DISTINCT_CLUSTER_COLORS[:cluster_count]
    else:
        repeats = int(np.ceil(cluster_count / len(DISTINCT_CLUSTER_COLORS)))
        colors = (DISTINCT_CLUSTER_COLORS * repeats)[:cluster_count]
    return plt.matplotlib.colors.ListedColormap(colors)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render static benchmark figures for README and notebook usage.")
    parser.add_argument("--suite-json", type=Path, required=True)
    parser.add_argument("--large-json", type=Path, required=True)
    parser.add_argument("--k-sweep-json", type=Path, required=True)
    parser.add_argument("--n-sweep-json", type=Path, required=True)
    parser.add_argument("--auto-k-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def canonical_variant_name(name: str) -> str:
    return VARIANT_ALIASES.get(name, name)


def normalized_item(item: dict) -> dict:
    updated = dict(item)
    if "variant" in updated:
        updated["variant"] = canonical_variant_name(updated["variant"])
    if "implementation" in updated:
        updated["implementation"] = canonical_variant_name(updated["implementation"])
    return updated


def scenario_variant_map(suite_payload: dict) -> dict[str, dict[str, dict]]:
    scenarios: dict[str, dict[str, dict]] = {}
    for scenario_payload in suite_payload["scenarios"]:
        name = scenario_payload["scenario"]["name"]
        scenarios[name] = {
            normalized_item(item)["variant"]: normalized_item(item)
            for item in scenario_payload["compare"]["results"]
        }
    return scenarios


def large_result_map(large_payload: dict) -> dict[str, dict]:
    return {
        normalized_item(item)["variant"]: normalized_item(item)
        for item in large_payload["results"]
    }


def pipeline_seconds(item: dict) -> float:
    timings = item["timings"]
    return (
        float(timings["pq_fit_seconds"])
        + float(timings["encode_seconds"])
        + float(timings["cluster_seconds"])
    )


def save_grouped_bar(
    output_path: Path,
    *,
    title: str,
    ylabel: str,
    scenario_names: list[str],
    variant_order: list[str],
    values: dict[str, list[float]],
) -> None:
    width = 0.18
    x = np.arange(len(scenario_names), dtype=np.float32)
    fig, ax = plt.subplots(figsize=(12, 6))
    for idx, variant in enumerate(variant_order):
        offsets = x + (idx - (len(variant_order) - 1) / 2.0) * width
        ax.bar(
            offsets,
            values[variant],
            width=width,
            label=VARIANT_LABELS[variant],
            color=VARIANT_COLORS[variant],
        )
    ax.set_title(title, fontsize=16, weight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels([SCENARIO_LABELS.get(name, name) for name in scenario_names], rotation=12, ha="right")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, ncols=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def render_tradeoff_asset(output_path: Path, scenarios: dict[str, dict[str, dict]], variant_order: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 6.6))

    for name, scenario_values in scenarios.items():
        marker = SCENARIO_MARKERS.get(name, "o")
        for variant in variant_order:
            item = scenario_values[variant]
            ax.scatter(
                pipeline_seconds(item),
                item["reconstruction_mse_sample"],
                s=125,
                alpha=0.92,
                color=VARIANT_COLORS[variant],
                marker=marker,
                edgecolors="#1f1f1f",
                linewidths=0.45,
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("End-to-end clustering pipeline / quality tradeoff", fontsize=16, weight="bold")
    ax.set_xlabel("pipeline time [s] (log scale, lower is better)")
    ax.set_ylabel("reconstruction MSE (log scale, lower is better)")
    ax.grid(which="major", alpha=0.22)
    ax.grid(which="minor", alpha=0.08)

    variant_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=VARIANT_COLORS[variant],
            markeredgecolor="#1f1f1f",
            markersize=9,
            label=VARIANT_LABELS[variant],
        )
        for variant in variant_order
    ]
    scenario_handles = [
        Line2D(
            [0],
            [0],
            marker=SCENARIO_MARKERS[name],
            color="#1f1f1f",
            markerfacecolor="white",
            markersize=8,
            linestyle="none",
            label=SCENARIO_LABELS.get(name, name),
        )
        for name in scenarios
    ]

    legend_variants = ax.legend(
        handles=variant_handles,
        title="Variant",
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.00),
        borderaxespad=0.0,
    )
    ax.add_artist(legend_variants)
    ax.legend(
        handles=scenario_handles,
        title="Dataset family",
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.02, 0.54),
        borderaxespad=0.0,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def k_sweep_result_map(payload: dict) -> dict[str, dict]:
    return {
        canonical_variant_name(item["variant"]): normalized_item(item)
        for item in payload["results"]
    }


def render_k_sweep_asset(output_path: Path, payload: dict) -> None:
    results = k_sweep_result_map(payload)
    variant_order = PUBLIC_CLUSTER_VARIANTS
    dataset = payload["dataset"]
    distribution_label = str(dataset["distribution"]).replace("_", "-")

    fig, ax = plt.subplots(figsize=(9.4, 5.4))
    for variant in variant_order:
        sweep = results[variant]["sweep"]
        ks = [item["k"] for item in sweep]
        cluster_seconds = [item["cluster_seconds"] for item in sweep]
        ax.plot(
            ks,
            cluster_seconds,
            marker="o",
            linewidth=2.2,
            markersize=7,
            color=VARIANT_COLORS[variant],
            label=VARIANT_LABELS[variant],
        )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_title(
        f"Clustering time vs K on {dataset['rows'] // 1_000}k x {dataset['dim']} {distribution_label} data",
        fontsize=16,
        weight="bold",
    )
    ax.set_xlabel("K (log2 scale, more clusters usually means slower clustering)")
    ax.set_ylabel("cluster time [s] (log scale, lower is better)")
    ax.grid(which="major", alpha=0.22)
    ax.grid(which="minor", alpha=0.08)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def n_sweep_result_map(payload: dict) -> dict[str, dict]:
    return {
        canonical_variant_name(item["variant"]): normalized_item(item)
        for item in payload["results"]
    }


def render_n_sweep_asset(output_path: Path, payload: dict) -> None:
    results = n_sweep_result_map(payload)
    variant_order = PUBLIC_CLUSTER_VARIANTS
    dataset = payload["dataset"]
    method = payload.get("benchmark_method", {})
    repeats = method.get("repeats")
    warmup_rows = method.get("warmup_rows")

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), sharex=True)
    panels = [
        ("encode_seconds", "Encode time [s] (log scale, lower is better)", "Encoding time vs dataset size"),
        ("cluster_seconds", "Cluster time [s] (log scale, lower is better)", "Clustering time vs dataset size"),
    ]

    for ax, (metric_key, ylabel, title) in zip(axes, panels):
        for variant in variant_order:
            sweep = results[variant]["sweep"]
            rows = [item["rows"] for item in sweep]
            seconds = [item[metric_key] for item in sweep]
            ax.plot(
                rows,
                seconds,
                marker="o",
                linewidth=2.2,
                markersize=7,
                color=VARIANT_COLORS[variant],
                label=VARIANT_LABELS[variant],
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=14, weight="bold")
        ax.set_xlabel("dataset rows N (log scale, farther right is larger)")
        ax.set_ylabel(ylabel)
        ax.grid(which="major", alpha=0.22)
        ax.grid(which="minor", alpha=0.08)

    axes[1].legend(frameon=False, loc="upper left")
    fig.suptitle(
        f"N sweep on {dataset['dim']}D {str(dataset['distribution']).replace('_', '-')} data"
        + (
            f" (median of {repeats} runs after {warmup_rows} row warm-up)"
            if repeats and warmup_rows
            else ""
        ),
        fontsize=16,
        weight="bold",
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def render_suite_assets(args: argparse.Namespace, suite_payload: dict) -> None:
    scenarios = scenario_variant_map(suite_payload)
    scenario_names = list(scenarios)
    variant_order = PUBLIC_VARIANTS

    mse_values = {
        variant: [scenarios[name][variant]["reconstruction_mse_sample"] for name in scenario_names]
        for variant in variant_order
    }
    purity_values = {
        variant: [scenarios[name][variant]["purity"] for name in scenario_names]
        for variant in variant_order
    }

    save_grouped_bar(
        args.output_dir / "benchmark_reconstruction_mse.png",
        title="Reconstruction error across dataset families",
        ylabel="sample MSE",
        scenario_names=scenario_names,
        variant_order=variant_order,
        values=mse_values,
    )
    save_grouped_bar(
        args.output_dir / "benchmark_purity.png",
        title="Clustering purity across dataset families",
        ylabel="purity",
        scenario_names=scenario_names,
        variant_order=variant_order,
        values=purity_values,
    )
    render_tradeoff_asset(args.output_dir / "benchmark_tradeoff.png", scenarios, variant_order)


def render_large_scale_asset(args: argparse.Namespace, large_payload: dict) -> None:
    results = large_result_map(large_payload)
    variant_order = PUBLIC_VARIANTS
    labels = [VARIANT_LABELS[item] for item in variant_order]
    encode = [results[item]["timings"]["encode_seconds"] for item in variant_order]
    cluster = [results[item]["timings"]["cluster_seconds"] for item in variant_order]
    mse = [results[item]["reconstruction_mse_sample"] for item in variant_order]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].bar(labels, encode, color=[VARIANT_COLORS[item] for item in variant_order])
    axes[0].set_title("10M x 2048 encode time")
    axes[0].set_ylabel("seconds")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(labels, cluster, color=[VARIANT_COLORS[item] for item in variant_order])
    axes[1].set_title("10M x 2048 cluster time")
    axes[1].tick_params(axis="x", rotation=20)

    axes[2].bar(labels, mse, color=[VARIANT_COLORS[item] for item in variant_order])
    axes[2].set_title("10M x 2048 reconstruction MSE")
    axes[2].tick_params(axis="x", rotation=20)

    for axis in axes:
        axis.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(args.output_dir / "benchmark_large_scale_10m.png", dpi=160)
    plt.close(fig)


def render_auto_k_asset(output_path: Path, payload: dict) -> None:
    methods = payload["summary"]["ranking"]
    by_method = payload["summary"]["by_method"]
    total_cases = len(payload["cases"])

    exact_rates = [by_method[method]["exact_match_rate"] for method in methods]
    mean_abs_error = [by_method[method]["mean_absolute_error"] for method in methods]
    labels = [
        "Centroid\nsilhouette" if method == "centroid_silhouette" else method.replace("_", "\n").title()
        for method in methods
    ]
    colors = [
        VARIANT_COLORS["enhanced_simd"] if method == payload["summary"]["recommended_default_method"] else "#9bb7b8"
        for method in methods
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))

    axes[0].bar(labels, exact_rates, color=colors)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("Exact K recovery rate", fontsize=14, weight="bold")
    axes[0].set_ylabel("fraction of benchmark cases (higher is better)")
    axes[0].grid(axis="y", alpha=0.2)
    for idx, rate in enumerate(exact_rates):
        exact_matches = by_method[methods[idx]]["exact_matches"]
        axes[0].text(idx, rate + 0.03, f"{exact_matches}/{total_cases}", ha="center", va="bottom", fontsize=10.5)

    axes[1].bar(labels, mean_abs_error, color=colors)
    axes[1].set_title("Mean absolute K error", fontsize=14, weight="bold")
    axes[1].set_ylabel("clusters (lower is better)")
    axes[1].grid(axis="y", alpha=0.2)
    for idx, error in enumerate(mean_abs_error):
        axes[1].text(idx, error + max(mean_abs_error) * 0.025, f"{error:.2f}", ha="center", va="bottom", fontsize=10.5)

    fig.suptitle(
        "Automatic K selection in Rust across deterministic benchmark families",
        fontsize=16,
        weight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.01,
        "The selected default uses centroid silhouette scoring over one reused PQ/OPQ encoding path and one sampled code matrix.",
        ha="center",
        fontsize=10.5,
        color="#5f5f5f",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def metric_card(
    ax: plt.Axes,
    *,
    x: float,
    y: float,
    width: float,
    height: float,
    headline: str,
    title: str,
    detail: str,
    accent: str,
    facecolor: str = "#fffaf2",
    edgecolor: str = "#d8c8af",
    title_color: str = "#264653",
    detail_color: str = "#5b5b5b",
) -> None:
    card = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.032",
        linewidth=1.5,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(card)
    ax.text(
        x + width * 0.07,
        y + height * 0.74,
        headline,
        fontsize=28,
        weight="bold",
        color=accent,
        va="center",
    )
    ax.text(
        x + width * 0.07,
        y + height * 0.46,
        title,
        fontsize=15.0,
        weight="bold",
        color=title_color,
        va="center",
    )
    ax.text(
        x + width * 0.07,
        y + height * 0.16,
        detail,
        fontsize=12.0,
        color=detail_color,
        va="center",
    )


def render_hero_asset(args: argparse.Namespace, suite_payload: dict, large_payload: dict, auto_k_payload: dict) -> None:
    scenarios = scenario_variant_map(suite_payload)
    large_results = large_result_map(large_payload)

    original = large_results["original"]
    current = large_results["enhanced_simd"]
    enhanced_opq = large_results["enhanced_opq"]
    auto_k_summary = auto_k_payload["summary"]["by_method"]["centroid_silhouette"]
    auto_k_exact = auto_k_summary["exact_matches"]
    auto_k_total = len(auto_k_payload["cases"])

    current_encode_gain = original["timings"]["encode_seconds"] / current["timings"]["encode_seconds"]
    current_cluster_gain = original["timings"]["cluster_seconds"] / current["timings"]["cluster_seconds"]
    opq_mse_gain = current["reconstruction_mse_sample"] / enhanced_opq["reconstruction_mse_sample"]

    current_suite_gains = []
    opq_suite_gains = []
    for scenario in scenarios.values():
        current_suite_gains.append(
            scenario["enhanced_simd"]["encode_vectors_per_second"]
            / scenario["original"]["encode_vectors_per_second"]
        )
        opq_suite_gains.append(
            scenario["enhanced_simd"]["reconstruction_mse_sample"]
            / scenario["enhanced_opq"]["reconstruction_mse_sample"]
        )

    bg_dark = "#07110a"
    bg_mid = "#102116"
    grid = "#183022"
    phosphor = "#dfffe1"
    phosphor_dim = "#a6c7ab"
    phosphor_green = "#97ff9b"
    phosphor_green_soft = "#c2ffbe"
    card_face = "#0f1b12"
    card_edge = "#35553a"

    fig = plt.figure(figsize=(10.8, 14.4), facecolor=bg_dark)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    gradient = np.linspace(0.0, 1.0, 512, dtype=np.float32)
    gradient = np.outer(gradient, np.ones(1024, dtype=np.float32))
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        "nv_green",
        [bg_dark, bg_mid],
    )
    ax.imshow(gradient[::-1], extent=(0, 1, 0, 1), cmap=cmap, aspect="auto", zorder=0)
    for y in np.linspace(0.06, 0.96, 18):
        ax.hlines(y, 0.04, 0.96, color=grid, linewidth=0.85, alpha=0.35, zorder=0.1)

    ax.text(
        0.05,
        0.965,
        "clostera // single-machine billion-vector clustering",
        fontsize=14,
        weight="bold",
        color=phosphor_green,
        va="top",
    )
    ax.text(
        0.05,
        0.905,
        "Cluster billions of vectors.\nOn one machine.\nStream from parquet.",
        fontsize=42,
        weight="bold",
        color=phosphor,
        va="top",
        linespacing=1.12,
    )
    ax.text(
        0.05,
        0.695,
        "A from-scratch Rust rebuild of the original pqkmeans project with deterministic initialization,\n"
        "full-core CPU execution, parquet-native ingestion, out-of-core raw-vector workflows, and automatic K selection.",
        fontsize=17,
        color=phosphor_dim,
        va="top",
        linespacing=1.35,
    )
    ax.text(
        0.05,
        0.615,
        "Rust core  •  Rayon  •  OpenBLAS/LAPACK",
        fontsize=15,
        weight="bold",
        color=phosphor_green_soft,
        va="top",
    )
    ax.text(
        0.05,
        0.582,
        "NumPy + parquet  •  memmap + max_ram_bytes  •  Apple Silicon NEON",
        fontsize=15,
        weight="bold",
        color=phosphor_green_soft,
        va="top",
    )

    metric_card(
        ax,
        x=0.06,
        y=0.415,
        width=0.88,
        height=0.125,
        headline=f"{current_encode_gain:.1f}x",
        title="faster encode than original repo",
        detail="10M x 2048 deterministic run on a 24-core machine",
        accent=phosphor_green,
        facecolor=card_face,
        edgecolor=card_edge,
        title_color=phosphor,
        detail_color=phosphor_dim,
    )
    metric_card(
        ax,
        x=0.06,
        y=0.267,
        width=0.88,
        height=0.125,
        headline=f"{current_cluster_gain:.1f}x",
        title="faster clustering than original repo",
        detail="Same 10M x 2048 workload on the same 24-core machine",
        accent=phosphor_green,
        facecolor=card_face,
        edgecolor=card_edge,
        title_color=phosphor,
        detail_color=phosphor_dim,
    )
    metric_card(
        ax,
        x=0.06,
        y=0.119,
        width=0.88,
        height=0.125,
        headline=f"{opq_mse_gain:.1f}x",
        title="lower reconstruction MSE with OPQ",
        detail="Versus clostera-fastest on the 10M x 2048 checkpoint",
        accent=phosphor_green_soft,
        facecolor=card_face,
        edgecolor=card_edge,
        title_color=phosphor,
        detail_color=phosphor_dim,
    )
    metric_card(
        ax,
        x=0.06,
        y=0.012,
        width=0.88,
        height=0.09,
        headline=f"{auto_k_exact}/{auto_k_total}",
        title="retired auto-K checkpoint",
        detail="Kept as historical benchmark context; production now requires explicit K",
        accent=phosphor_green_soft,
        facecolor=card_face,
        edgecolor=card_edge,
        title_color=phosphor,
        detail_color=phosphor_dim,
    )
    fig.savefig(args.output_dir / "benchmark_hero.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def euclidean_assign(data: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    distances = np.sum((data[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    labels = np.argmin(distances, axis=1)
    mins = distances[np.arange(len(data)), labels]
    return labels.astype(np.int32), mins.astype(np.float32)


def farthest_first_indices(data: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    indices = np.arange(len(data), dtype=np.int32)
    rng.shuffle(indices)
    first = int(indices[0])
    selected = [first]
    selected_mask = np.zeros(len(data), dtype=bool)
    selected_mask[first] = True

    min_distances = np.sum((data - data[first]) ** 2, axis=1)
    for _ in range(1, k):
        next_idx = int(np.argmax(np.where(selected_mask, -1.0, min_distances)))
        selected.append(next_idx)
        selected_mask[next_idx] = True
        candidate = np.sum((data - data[next_idx]) ** 2, axis=1)
        min_distances = np.minimum(min_distances, candidate)
    return np.asarray(selected, dtype=np.int32)


def fit_lloyd_kmeans(data: np.ndarray, k: int, seed: int, iterations: int = 30) -> tuple[np.ndarray, np.ndarray]:
    center_indices = farthest_first_indices(data, k, seed)
    centers = np.ascontiguousarray(data[center_indices], dtype=np.float32)
    labels = np.zeros(len(data), dtype=np.int32)

    for _ in range(iterations):
        labels, _ = euclidean_assign(data, centers)
        updated = centers.copy()
        for cluster in range(k):
            members = data[labels == cluster]
            if len(members) == 0:
                replacement = int(np.argmax(np.sum((data - centers[cluster]) ** 2, axis=1)))
                updated[cluster] = data[replacement]
            else:
                updated[cluster] = members.mean(axis=0)
        if np.allclose(updated, centers):
            centers = updated
            break
        centers = updated
    labels, _ = euclidean_assign(data, centers)
    return centers, labels


def teaser_dataset(seed: int = 13) -> np.ndarray:
    rng = np.random.default_rng(seed)
    clouds = [
        rng.normal(loc=[0.2, -1.25], scale=[0.38, 0.28], size=(140, 2)),
        rng.normal(loc=[-1.15, 2.15], scale=[0.65, 0.40], size=(75, 2)),
        rng.normal(loc=[2.55, -0.55], scale=[0.42, 0.55], size=(28, 2)),
        rng.normal(loc=[2.85, 1.85], scale=[0.22, 0.22], size=(10, 2)),
        rng.normal(loc=[-2.55, -1.75], scale=[0.28, 0.28], size=(10, 2)),
    ]
    outliers = rng.uniform(low=[-3.4, -3.2], high=[3.7, 3.5], size=(28, 2))
    return np.ascontiguousarray(np.vstack(clouds + [outliers]), dtype=np.float32)


def render_original_style_teaser(output_path: Path) -> None:
    vectors = teaser_dataset()
    k = 20
    seed = 13

    classic_centers, _ = fit_lloyd_kmeans(vectors, k=k, seed=seed, iterations=35)

    pq_clusterer = clostera.Clusterer(
        k=k,
        metric="euclidean",
        algorithm="clostera-default",
        num_subquantizers=2,
        codebook_size=32,
        iterations=18,
        seed=seed,
    )
    pq_clusterer.fit(vectors)
    pq_centers = pq_clusterer.encoder_.inverse_transform(
        np.asarray(pq_clusterer.cluster_centers_, dtype=np.uint8)
    )

    fast_clusterer = clostera.Clusterer(
        k=k,
        metric="euclidean",
        algorithm="clostera-fastest",
        num_subquantizers=2,
        codebook_size=32,
        iterations=18,
        seed=seed,
    )
    fast_clusterer.fit(vectors)
    fast_centers = fast_clusterer.encoder_.inverse_transform(
        np.asarray(fast_clusterer.cluster_centers_, dtype=np.uint8)
    )

    x_min, y_min = vectors.min(axis=0) - 0.35
    x_max, y_max = vectors.max(axis=0) + 0.35

    fine_x = np.linspace(x_min, x_max, 340)
    fine_y = np.linspace(y_min, y_max, 280)
    fine_xx, fine_yy = np.meshgrid(fine_x, fine_y)
    fine_grid = np.column_stack([fine_xx.ravel(), fine_yy.ravel()]).astype(np.float32)
    classic_regions, _ = euclidean_assign(fine_grid, classic_centers)
    classic_regions = classic_regions.reshape(fine_xx.shape)

    coarse_x = np.linspace(x_min, x_max, 70)
    coarse_y = np.linspace(y_min, y_max, 52)
    coarse_xx, coarse_yy = np.meshgrid(coarse_x, coarse_y)
    coarse_grid = np.column_stack([coarse_xx.ravel(), coarse_yy.ravel()]).astype(np.float32)
    pq_regions = np.asarray(pq_clusterer.predict(coarse_grid), dtype=np.int32).reshape(coarse_xx.shape)
    fast_regions = np.asarray(fast_clusterer.predict(coarse_grid), dtype=np.int32).reshape(coarse_xx.shape)

    cmap = cluster_cmap(k)

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.8))
    axes[0].imshow(
        classic_regions,
        extent=(x_min, x_max, y_min, y_max),
        origin="lower",
        cmap=cmap,
        interpolation="nearest",
        alpha=0.92,
        aspect="auto",
    )
    axes[0].scatter(vectors[:, 0], vectors[:, 1], c="black", s=13, marker="D", linewidths=0.0, alpha=0.92)
    axes[0].scatter(classic_centers[:, 0], classic_centers[:, 1], c="red", s=78, edgecolors="white", linewidths=0.7)

    axes[1].pcolormesh(
        coarse_xx,
        coarse_yy,
        pq_regions,
        cmap=cmap,
        shading="nearest",
        edgecolors="#9e9e9e",
        linewidth=0.18,
        alpha=0.95,
    )
    axes[1].scatter(vectors[:, 0], vectors[:, 1], c="black", s=13, marker="D", linewidths=0.0, alpha=0.92)
    axes[1].scatter(pq_centers[:, 0], pq_centers[:, 1], c="red", s=78, edgecolors="white", linewidths=0.7)

    axes[2].pcolormesh(
        coarse_xx,
        coarse_yy,
        fast_regions,
        cmap=cmap,
        shading="nearest",
        edgecolors="#9e9e9e",
        linewidth=0.18,
        alpha=0.95,
    )
    axes[2].scatter(vectors[:, 0], vectors[:, 1], c="black", s=13, marker="D", linewidths=0.0, alpha=0.92)
    axes[2].scatter(fast_centers[:, 0], fast_centers[:, 1], c="red", s=78, edgecolors="white", linewidths=0.7)

    for axis, title in zip(axes, ["(a) k-means", "(b) clostera-quality", "(c) clostera-fastest"]):
        axis.set_xlim(x_min, x_max)
        axis.set_ylim(y_min, y_max)
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.set_title(title, y=-0.10, fontsize=20, fontfamily="DejaVu Serif", weight="bold")

    fig.subplots_adjust(wspace=0.02, bottom=0.16)
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def render_large_scale_table(output_path: Path, large_payload: dict) -> None:
    results = large_result_map(large_payload)
    variant_order = PUBLIC_VARIANTS
    sample = results[variant_order[0]]

    columns = ["Variant", "N", "D", "K", "Encode [s]", "Cluster [s]", "Recon MSE", "Purity"]
    rows = []
    for variant in variant_order:
        item = results[variant]
        rows.append(
            [
                VARIANT_LABELS[variant],
                f"{item['rows'] / 1_000_000:.0f}M",
                str(item["dim"]),
                str(item["clusters"]),
                f"{item['timings']['encode_seconds']:.2f}",
                f"{item['timings']['cluster_seconds']:.2f}",
                f"{item['reconstruction_mse_sample']:.5f}",
                f"{item['purity']:.4f}",
            ]
        )

    x_positions = [0.03, 0.25, 0.34, 0.41, 0.50, 0.66, 0.82, 0.93]
    fig, ax = plt.subplots(figsize=(12.6, 3.6))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    top = 0.92
    header_y = 0.82
    row_ys = [0.60, 0.42, 0.24]
    bottom = 0.10

    ax.hlines([top, 0.74, bottom], xmin=0.02, xmax=0.98, colors="#232323", linewidths=[2.0, 1.0, 2.0])

    for xpos, column in zip(x_positions, columns):
        ax.text(
            xpos,
            header_y,
            column,
            ha="left" if column == "Variant" else "center",
            va="center",
            fontsize=15,
            fontfamily="DejaVu Serif",
        )

    for y, variant, values in zip(row_ys, variant_order, rows):
        ax.scatter([0.035], [y], s=90, color=VARIANT_COLORS[variant], marker="s", clip_on=False)
        ax.text(0.055, y, values[0], ha="left", va="center", fontsize=13.8, fontfamily="DejaVu Serif")
        for xpos, value in zip(x_positions[1:], values[1:]):
            ax.text(xpos, y, value, ha="center", va="center", fontsize=13.2, fontfamily="DejaVu Serif")

    threads = sample["thread_settings"]
    ax.text(
        0.02,
        0.03,
        f"Large-scale evaluation on a deterministic 10M x {sample['dim']} synthetic dataset with K={sample['clusters']} "
        f"using {threads['blas_threads']} BLAS threads, {threads['omp_threads']} OpenMP threads, and {threads['rayon_threads']} Rayon threads.",
        fontsize=10.2,
        color="#5f5f5f",
    )
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def toy_visualization(output_path: Path) -> None:
    rng = np.random.default_rng(5)
    angles = np.linspace(0, 2 * np.pi, num=4, endpoint=False)
    centers = np.column_stack([np.cos(angles), np.sin(angles)]).astype(np.float32) * 4.0
    points = []
    truth = []
    for label, center in enumerate(centers):
        noise = rng.normal(scale=[0.55, 0.18], size=(220, 2)).astype(np.float32)
        rotation = np.array(
            [
                [np.cos(angles[label] / 2), -np.sin(angles[label] / 2)],
                [np.sin(angles[label] / 2), np.cos(angles[label] / 2)],
            ],
            dtype=np.float32,
        )
        block = noise @ rotation.T + center
        points.append(block)
        truth.extend([label] * len(block))
    vectors = np.ascontiguousarray(np.vstack(points), dtype=np.float32)
    truth = np.asarray(truth, dtype=np.int32)

    encoder = clostera.PQEncoder(num_subquantizers=2, codebook_size=16, iterations=10, seed=5)
    encoder.fit(vectors)
    clusterer = clostera.PQKMeans(encoder=encoder, k=4, iterations=10, seed=5)
    predicted = clusterer.fit_predict(vectors)

    cmap = cluster_cmap(4)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(vectors[:, 0], vectors[:, 1], c=truth, s=10, cmap=cmap, alpha=0.8)
    axes[0].set_title("Ground truth clusters")
    axes[1].scatter(vectors[:, 0], vectors[:, 1], c=predicted, s=10, cmap=cmap, alpha=0.8)
    axes[1].set_title("clostera prediction")
    for axis in axes:
        axis.set_xlabel("x0")
        axis.set_ylabel("x1")
        axis.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    suite_payload = load_json(args.suite_json)
    large_payload = load_json(args.large_json)
    k_sweep_payload = load_json(args.k_sweep_json)
    n_sweep_payload = load_json(args.n_sweep_json)
    auto_k_payload = load_json(args.auto_k_json)

    render_suite_assets(args, suite_payload)
    render_large_scale_asset(args, large_payload)
    render_k_sweep_asset(args.output_dir / "benchmark_k_sweep.png", k_sweep_payload)
    render_n_sweep_asset(args.output_dir / "benchmark_n_sweep.png", n_sweep_payload)
    render_auto_k_asset(args.output_dir / "benchmark_auto_k_methods.png", auto_k_payload)
    render_hero_asset(args, suite_payload, large_payload, auto_k_payload)
    render_original_style_teaser(args.output_dir / "kmeans_vs_clostera_2d.png")
    render_large_scale_table(args.output_dir / "large_scale_evaluation_table.png", large_payload)
    toy_visualization(args.output_dir / "clustering_visualization.png")


if __name__ == "__main__":
    main()
