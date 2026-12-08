#!/usr/bin/env python3
"""
generate_iccabs_figures.py — Regenerate Fig 2 from ICCABS experiment data.

Produces:
  1. fig_contour_3cancer.pdf — 3×3 contour grid (rows=optimizers, cols=cancers)
  2. fig2_row3_shapley_trajectory.png — Shapley φ_img trajectories for 3 cancers

Data sources (read from iccabs-experiments branch via git show):
  - Loss landscapes: results_msam_paper_landscape/{cancer}/npz/landscape_{opt}.npz
  - Shapley history: results_iccabs/{cancer}/seed_42/fold_0/msam_survival.json

Usage:
    python generate_iccabs_figures.py --output_dir paper/iccabs_overleaf_sync/figures
"""

import argparse
import json
import os
import subprocess
import tempfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize


# ── Constants ────────────────────────────────────────────────────────────────

CANCERS = ["brca", "kirc", "luad"]
OPTIMIZERS = ["cosine_ge", "sam", "msam"]
BRANCH = "iccabs-experiments"

DISPLAY_NAMES = {
    "cosine_ge": "GM",
    "sam": "SAM",
    "msam": "SGM-SAM",
}

CANCER_DISPLAY = {
    "brca": "BRCA",
    "kirc": "KIRC",
    "luad": "LUAD",
}

# Colormaps per optimizer row
CONTOUR_CMAPS = {
    "cosine_ge": "Reds",
    "sam": "Oranges",
    "msam": "Greens",
}

SHAPLEY_COLORS = {
    "brca": "#d73027",
    "kirc": "#4575b4",
    "luad": "#1b7837",
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def git_show_binary(branch, path):
    """Extract a binary file from a git branch into a temp file."""
    result = subprocess.run(
        ["git", "show", f"{branch}:{path}"],
        capture_output=True,
    )
    if result.returncode != 0:
        raise FileNotFoundError(
            f"git show {branch}:{path} failed: {result.stderr.decode()}"
        )
    tmp = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
    tmp.write(result.stdout)
    tmp.close()
    return tmp.name


def git_show_json(branch, path):
    """Read a JSON file from a git branch."""
    result = subprocess.run(
        ["git", "show", f"{branch}:{path}"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise FileNotFoundError(
            f"git show {branch}:{path} failed: {result.stderr}"
        )
    return json.loads(result.stdout)


def ema_smooth(values, alpha=0.02):
    """Exponential moving average smoothing."""
    smoothed = []
    s = values[0]
    for v in values:
        s = alpha * v + (1 - alpha) * s
        smoothed.append(s)
    return np.array(smoothed)


# ── Fig 2a: Contour plots ───────────────────────────────────────────────────

def generate_contour_figure(output_path):
    """Generate 3×3 contour grid: rows=optimizers, cols=cancers."""
    fig, axes = plt.subplots(
        len(OPTIMIZERS), len(CANCERS),
        figsize=(7.0, 6.5),
        constrained_layout=True,
    )

    for row, opt in enumerate(OPTIMIZERS):
        for col, cancer in enumerate(CANCERS):
            ax = axes[row, col]

            # Load landscape from git
            npz_path = f"results_msam_paper_landscape/{cancer}/npz/landscape_{opt}.npz"
            tmp_file = git_show_binary(BRANCH, npz_path)
            try:
                data = np.load(tmp_file)
                alphas = data["alphas"]
                betas = data["betas"]
                loss_grid = data["loss_grid"]
            finally:
                os.unlink(tmp_file)

            # Compute peak/min ratio
            ratio = loss_grid.max() / loss_grid.min()

            # Create contour plot
            X, Y = np.meshgrid(alphas, betas, indexing="ij")

            # Log-scale for better visualization of loss landscape
            Z = np.log10(loss_grid)

            # Filled contours
            levels = 25
            cmap = CONTOUR_CMAPS[opt]
            cf = ax.contourf(X, Y, Z, levels=levels, cmap=cmap)
            # Contour lines for structure
            ax.contour(X, Y, Z, levels=12, colors="k", linewidths=0.3, alpha=0.4)

            # Mark minimum
            min_idx = np.unravel_index(loss_grid.argmin(), loss_grid.shape)
            ax.plot(
                alphas[min_idx[0]], betas[min_idx[1]],
                marker="*", color="white", markersize=8,
                markeredgecolor="black", markeredgewidth=0.6,
            )

            # Annotate ratio
            ax.text(
                0.97, 0.95, f"{ratio:.0f}×",
                transform=ax.transAxes,
                ha="right", va="top",
                fontsize=9, fontweight="bold",
                color="white",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.6),
            )

            # Labels
            if row == 0:
                ax.set_title(CANCER_DISPLAY[cancer], fontsize=11, fontweight="bold")
            if col == 0:
                ax.set_ylabel(
                    DISPLAY_NAMES[opt],
                    fontsize=10, fontweight="bold",
                    rotation=90, labelpad=8,
                )
            if row == len(OPTIMIZERS) - 1:
                ax.set_xlabel(r"$\delta_1$", fontsize=9)

            # Minimal tick labels
            ax.set_xticks([-1, 0, 1])
            ax.set_yticks([-1, 0, 1])
            ax.tick_params(labelsize=7)

            if row != len(OPTIMIZERS) - 1:
                ax.set_xticklabels([])
            if col != 0:
                ax.set_yticklabels([])

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")

    return True


# ── Fig 2b: Shapley trajectories ────────────────────────────────────────────

def generate_shapley_figure(output_path):
    """Generate Shapley φ_img trajectory plots for 3 cancers."""
    fig, axes = plt.subplots(1, len(CANCERS), figsize=(7.0, 2.0), sharey=True)

    # Steps per epoch for each cancer (total_steps / 200 epochs)
    steps_per_epoch = {
        "brca": 23,  # 4600 / 200
        "kirc": 11,  # 2200 / 200
        "luad": 10,  # 2000 / 200
    }

    for idx, cancer in enumerate(CANCERS):
        ax = axes[idx]

        # Load shapley history from seed_42, fold_0
        json_path = f"results_iccabs/{cancer}/seed_42/fold_0/msam_survival.json"
        data = git_show_json(BRANCH, json_path)
        shapley = data["shapley_history"]
        img_vals = np.array(shapley["image"])

        # Convert steps to epochs
        spe = steps_per_epoch[cancer]
        n_steps = len(img_vals)
        epochs = np.arange(n_steps) / spe

        # Raw trace (light)
        ax.plot(
            epochs, img_vals,
            color=SHAPLEY_COLORS[cancer], alpha=0.15, linewidth=0.5,
        )

        # EMA-smoothed trace (bold)
        img_smooth = ema_smooth(img_vals, alpha=0.02)
        ax.plot(
            epochs, img_smooth,
            color=SHAPLEY_COLORS[cancer], linewidth=2.0,
            label=r"$\phi_{\mathrm{img}}$",
        )

        # Random baseline
        ax.axhline(0.5, color="red", linestyle="--", linewidth=1.0, alpha=0.7)

        # First/last 20 epoch means for annotation
        first_20_steps = int(20 * spe)
        last_20_steps = int(20 * spe)
        first_mean = img_vals[:first_20_steps].mean()
        last_mean = img_vals[-last_20_steps:].mean()

        ax.set_title(CANCER_DISPLAY[cancer], fontsize=10, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=9)
        ax.set_xlim(0, 200)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=7)

        if idx == 0:
            ax.set_ylabel(r"$\phi_{\mathrm{img}}$", fontsize=10)

        # Print stats
        print(f"  {cancer}: φ_img first 20ep mean={first_mean:.2f}, "
              f"last 20ep mean={last_mean:.2f}")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")

    return True


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Regenerate Fig 2 from ICCABS experiment data"
    )
    parser.add_argument(
        "--output_dir",
        default="paper/iccabs_overleaf_sync/figures",
        help="Output directory for figures",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("Generating Fig 2a: Loss landscape contours (3×3 grid)")
    print("=" * 60)
    contour_path = os.path.join(args.output_dir, "fig_contour_3cancer.pdf")
    generate_contour_figure(contour_path)

    print()
    print("=" * 60)
    print("Generating Fig 2b: Shapley trajectories")
    print("=" * 60)
    shapley_path = os.path.join(args.output_dir, "fig2_row3_shapley_trajectory.png")
    generate_shapley_figure(shapley_path)

    print()
    print("Done! Figures saved to:", args.output_dir)


if __name__ == "__main__":
    main()
