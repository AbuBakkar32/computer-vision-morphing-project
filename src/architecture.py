"""
Author: Abu Bakkar Siddikk
Date: 2026-12-31

Description: Draw the project architecture diagram.

Run: .venv/bin/python -m src.architecture
Output: figures/architecture.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent


def box(ax, x, y, w, h, title, body, face="#eef3f8"):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04",
                           facecolor=face, edgecolor="black", linewidth=1.1)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="center",
            fontsize=10, fontweight="bold")
    ax.text(x + w / 2, y + h / 2 - 0.28, body, ha="center", va="center",
            fontsize=8.2, linespacing=1.45)


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="->",
                                 mutation_scale=13, linewidth=1.2,
                                 color="black"))


def main():
    fig, ax = plt.subplots(figsize=(13.5, 8.2))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    ax.text(6.75, 7.95, "Project architecture: handcrafted differential "
                        "morph detector",
            ha="center", fontsize=14, fontweight="bold")

    # Top row: data and synthesis.
    box(ax, 0.2, 5.9, 2.5, 1.55, "FRLL photos",
        "102 consented people\nneutral + smiling\nCC BY 4.0")
    box(ax, 3.1, 5.9, 2.7, 1.55, "Landmarks",
        "MediaPipe Face Mesh\n468 points per face\nYuNet: detection only")
    box(ax, 6.2, 5.9, 2.9, 1.55, "Morph synthesis",
        "Delaunay triangles\nwarp both faces\nblend alpha 0.3, 0.5, 0.7")
    box(ax, 9.5, 5.9, 3.7, 1.55, "Photo pairs",
        "Morph pair: morph document + live smiling\n"
        "Bona fide pair: real document + live smiling\n"
        "Same warp + JPEG pipeline both classes")
    arrow(ax, (2.7, 6.68), (3.1, 6.68))
    arrow(ax, (5.8, 6.68), (6.2, 6.68))
    arrow(ax, (9.1, 6.68), (9.5, 6.68))

    # Middle row: embeddings and clues.
    box(ax, 9.5, 3.9, 3.7, 1.55, "SFace embeddings",
        "Ready made black box\n128 numbers per face\ncosine similarity")
    box(ax, 5.6, 3.9, 3.5, 1.55, "Handcrafted clues",
        "Identity: cosine, distance vs\nbona fide baseline, orthogonal\nresidual. Texture: LBP + noise.\n"
        "Shape: Procrustes on 468 points")
    box(ax, 1.6, 3.9, 3.4, 1.55, "Logistic regression",
        "Standardised clues in\none score from 0 to 1 out\nhigh score means morph like")
    arrow(ax, (11.35, 5.9), (11.35, 5.45))
    arrow(ax, (9.5, 4.68), (9.1, 4.68))
    arrow(ax, (5.6, 4.68), (5.0, 4.68))

    # Bottom row: decision and evaluation.
    box(ax, 1.6, 1.7, 3.4, 1.55, "Decision and demo",
        "Score compared with threshold\nACCEPT or MORPH SUSPECTED\nclue values printed")
    box(ax, 5.6, 1.7, 3.5, 1.55, "Grouped evaluation",
        "5 folds split by pair\nno identity in train and test\nbaseline + threshold: train only")
    box(ax, 9.5, 1.7, 3.7, 1.55, "Results",
        "Attack success rate, AUC, EER\naccuracy, false positive and\nfalse negative rates, ablation\n"
        "generalisation, CPU runtime")
    arrow(ax, (3.3, 3.9), (3.3, 3.25))
    arrow(ax, (5.0, 2.48), (5.6, 2.48))
    arrow(ax, (9.1, 2.48), (9.5, 2.48))

    ax.text(6.75, 1.05, "Live photo is never a morph source. Morph variants "
                        "of one pair stay in one fold.",
            ha="center", fontsize=9.5, style="italic")
    ax.text(6.75, 0.62, "Abu: synthesis, attack check, identity clues.   "
                        "Nayeema: texture and shape clues, evaluation, demo.",
            ha="center", fontsize=9.5)
    plt.tight_layout()
    out = ROOT / "figures" / "architecture.png"
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=200)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
