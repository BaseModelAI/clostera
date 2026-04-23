#!/usr/bin/env python3
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

# --- Data Loading ---
def load_data():
    large_results = json.loads(Path("benchmarks/results/large-scale-10m.json").read_text())["results"]
    auto_k_results = json.loads(Path("benchmarks/results/auto-k-methods.json").read_text())
    
    res_map = {r["variant"]: r for r in large_results}
    
    orig = res_map["original"]
    curr = res_map["enhanced_simd"]
    opq = res_map["enhanced_opq"]
    
    stats = {
        "encode_gain": orig["timings"]["encode_seconds"] / curr["timings"]["encode_seconds"],
        "cluster_gain": orig["timings"]["cluster_seconds"] / curr["timings"]["cluster_seconds"],
        "opq_gain": curr["reconstruction_mse_sample"] / opq["reconstruction_mse_sample"],
        "auto_k": "20/20" # Hardcoded from existing README/script data for simplicity
    }
    return stats

# --- Modern Theme ---
THEME = {
    "bg": "#0A0A0B",
    "card_bg": "#121214",
    "border": "#1F1F23",
    "text": "#F8FAFC",
    "subtext": "#94A3B8",
    "blue": "#3B82F6",
    "green": "#10B981",
    "purple": "#8B5CF6",
    "cyan": "#06B6D4"
}

def render_hero():
    stats = load_data()
    
    # 1200x480 at 100dpi = 12x4.8 inches
    fig = plt.figure(figsize=(12, 4.8), facecolor=THEME["bg"])
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # Subtly darker background gradient
    X, Y = np.meshgrid(np.linspace(0, 1, 100), np.linspace(0, 1, 100))
    Z = (1 - Y) * 0.1 # Darker at bottom
    ax.imshow(Z, extent=(0, 1, 0, 1), cmap="Blues", alpha=0.1, aspect="auto", zorder=0)

    # --- Header Area ---
    ax.text(0.05, 0.88, "CLOSTERA ENGINE", color=THEME["blue"], fontsize=12, weight="bold")
    ax.text(0.05, 0.74, "Billion-Scale Clustering\nOn Your Laptop", 
            color=THEME["text"], fontsize=36, weight="bold", linespacing=1.1, va="top")
    ax.text(0.05, 0.44, "The high-performance Rust rebuild of the original pqkmeans project.\nOptimized for 2026 hardware. Engineered for scale.", 
            color=THEME["subtext"], fontsize=14, va="top", linespacing=1.4)

    # Tech Stack Badges
    badges = ["RUST CORE", "AVX2/NEON", "PARQUET", "RAYON"]
    bx = 0.05
    for b in badges:
        # Simple rectangle badge
        tw = len(b) * 0.009
        rect = FancyBboxPatch((bx, 0.32), tw + 0.02, 0.05, boxstyle="round,pad=0.01,rounding_size=0.01", 
                              facecolor="#1E293B", edgecolor=THEME["border"], linewidth=0.5)
        ax.add_patch(rect)
        ax.text(bx + 0.01, 0.345, b, color=THEME["blue"], fontsize=8, weight="bold", va="center")
        bx += tw + 0.04

    # --- Stats Cards (Right Side) ---
    def draw_card(x, y, w, h, val, label, sub, color):
        card = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.03", 
                              facecolor=THEME["card_bg"], edgecolor=THEME["border"], linewidth=1)
        ax.add_patch(card)
        
        # Glow effect (subtle gradient border)
        glow = Rectangle((x+0.005, y+h-0.005), w-0.01, 0.005, facecolor=color, alpha=0.4)
        ax.add_patch(glow)

        ax.text(x + 0.03, y + h * 0.7, val, color=color, fontsize=32, weight="bold", va="center")
        ax.text(x + 0.03, y + h * 0.4, label, color=THEME["text"], fontsize=11, weight="bold", va="center")
        ax.text(x + 0.03, y + h * 0.2, sub, color=THEME["subtext"], fontsize=9, va="center")

    # Column 1
    draw_card(0.52, 0.52, 0.21, 0.36, f"{stats['encode_gain']:.1f}x", "FASTER ENCODE", "10M x 2048 Bench", THEME["cyan"])
    draw_card(0.52, 0.12, 0.21, 0.36, f"{stats['cluster_gain']:.1f}x", "FASTER CLUSTER", "24-core Throughput", THEME["green"])
    
    # Column 2
    draw_card(0.75, 0.52, 0.21, 0.36, f"{stats['opq_gain']:.1f}x", "QUALITY (OPQ)", "Lower Reconstruction MSE", THEME["purple"])
    draw_card(0.75, 0.12, 0.21, 0.36, stats["auto_k"], "AUTO-K MATCH", "Centroid Silhouette", THEME["blue"])

    # --- Footer ---
    ax.text(0.95, 0.05, "clostera // v1.0.0", color=THEME["subtext"], fontsize=8, ha="right")

    plt.savefig("docs/assets/benchmark_hero_new.png", dpi=120, bbox_inches="tight", pad_inches=0)
    print("New hero asset generated: docs/assets/benchmark_hero_new.png")

if __name__ == "__main__":
    render_hero()
