"""Static data-quality dashboard PNGs (matplotlib)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .schema import ATTRIBUTES, LEAVES, required_attributes

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def quality_dashboard(enriched: pd.DataFrame, scorecard: pd.DataFrame, extraction: pd.DataFrame,
                      metrics: dict, path: str) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=130)
    fig.patch.set_facecolor("white")
    fig.suptitle("Kestrel Lane Marketplace (fictional) - catalog data quality, held-out feed",
                 x=0.01, ha="left", fontsize=13, color=INK, fontweight="bold")

    ax = axes[0, 0]
    sc = scorecard.sort_values("completeness_before")
    y = np.arange(len(sc))
    ax.barh(y + 0.2, sc["completeness_before"], height=0.38, color=ORANGE, label="Before (supplier attributes only)")
    ax.barh(y - 0.2, sc["completeness_after"], height=0.38, color=BLUE, label="After enrichment")
    for yi, b, a in zip(y, sc["completeness_before"], sc["completeness_after"]):
        ax.text(b + 1, yi + 0.2, f"{b:.0f}%", va="center", fontsize=8, color=INK2)
        ax.text(a + 1, yi - 0.2, f"{a:.0f}%", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, sc["supplier"])
    ax.set_xlim(0, 112)
    _style(ax, "Required-attribute completeness by supplier")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)

    ax = axes[0, 1]
    ex = extraction[extraction["support"] > 0].sort_values("f1")
    y = np.arange(len(ex))
    ax.barh(y + 0.2, ex["precision"] * 100, height=0.38, color=BLUE, label="Precision")
    ax.barh(y - 0.2, ex["recall"] * 100, height=0.38, color=AQUA, label="Recall")
    ax.set_yticks(y, [f"{a} (n={s})" for a, s in zip(ex["attribute"], ex["support"])])
    ax.set_xlim(80, 101)
    _style(ax, "Attribute extraction vs ground truth (%)")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)

    ax = axes[1, 0]
    counts = {}
    for c in enriched["conflicts"]:
        for item in pd.read_json(__import__("io").StringIO(c)).to_dict("records") if c != "[]" else []:
            counts[item["attr"]] = counts.get(item["attr"], 0) + 1
    miss = {}
    for m in enriched["missing_required"]:
        for a in filter(None, m.split(",")):
            miss[a] = miss.get(a, 0) + 1
    attrs = [a for a in ATTRIBUTES if counts.get(a) or miss.get(a)]
    y = np.arange(len(attrs))
    ax.barh(y + 0.2, [counts.get(a, 0) for a in attrs], height=0.38, color=ORANGE, label="Conflicts flagged")
    ax.barh(y - 0.2, [miss.get(a, 0) for a in attrs], height=0.38, color=INK2, label="Required but missing")
    ax.set_yticks(y, attrs)
    _style(ax, "Issues routed to the review queue (SKU count)")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)

    ax = axes[1, 1]
    ax.axis("off")
    lines = [
        ("Taxonomy leaf macro-F1", f"{metrics['taxonomy']['leaf_macro_f1']:.3f}"),
        ("Invalid category paths (ours / flat baseline)", f"{metrics['taxonomy']['invalid_paths_ours']} / {metrics['taxonomy']['invalid_paths_flat']}"),
        ("Extraction micro P / R", f"{metrics['extraction_micro']['precision']:.3f} / {metrics['extraction_micro']['recall']:.3f}"),
        ("Conflict detection P / R", f"{metrics['conflicts']['precision']:.3f} / {metrics['conflicts']['recall']:.3f}"),
        ("Missing-attribute detection P / R", f"{metrics['missing']['precision']:.3f} / {metrics['missing']['recall']:.3f}"),
        ("Avg completeness before -> after", f"{metrics['completeness_before']:.1f}% -> {metrics['completeness_after']:.1f}%"),
        ("SKUs needing human review", f"{metrics['needs_review_pct']:.1f}%"),
        ("Held-out SKUs scored", f"{metrics['n_test']}"),
    ]
    ax.set_title("Headline numbers (synthetic data)", loc="left", fontsize=11, color=INK, fontweight="bold")
    for i, (k, v) in enumerate(lines):
        ax.text(0.0, 0.88 - i * 0.115, k, fontsize=10, color=INK2, transform=ax.transAxes)
        ax.text(1.0, 0.88 - i * 0.115, v, fontsize=11, color=INK, ha="right", fontweight="bold", transform=ax.transAxes)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def missing_heatmap(enriched: pd.DataFrame, path: str) -> str:
    """Share of SKUs missing each required attribute, by category (blank = not required)."""
    leaves = [l for l in LEAVES if l in set(enriched["category_path"])]
    M = np.full((len(leaves), len(ATTRIBUTES)), np.nan)
    for i, leaf in enumerate(leaves):
        sub = enriched[enriched["category_path"] == leaf]
        for j, a in enumerate(ATTRIBUTES):
            if a in required_attributes(leaf):
                M[i, j] = 100 * sub["missing_required"].str.split(",").apply(lambda xs: a in xs).mean()
    fig, ax = plt.subplots(figsize=(11, 6), dpi=130)
    cmap = matplotlib.colormaps["Blues"].with_extremes(bad="white")
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=max(20, np.nanmax(M)), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] > 12 else INK)
    ax.set_xticks(range(len(ATTRIBUTES)), ATTRIBUTES, rotation=30, ha="right", fontsize=8, color=INK2)
    ax.set_yticks(range(len(leaves)), [l.split(">")[-1].strip() for l in leaves], fontsize=8, color=INK2)
    ax.set_title("Required attributes still missing after enrichment (% of SKUs; blank = not required)",
                 loc="left", fontsize=11, color=INK, fontweight="bold")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.03, label="% SKUs missing")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path
