#!/usr/bin/env python3
"""
Accuracy change of D4, D5 and D6 on five backbones, at default and small ranks (mean and std of 3 calibration seeds).

Reads outputs/paper_tables/backbone_*.json (python -m experiments.paper_tables backbone --backbone ...).
Output: figures/backbone_comparison.pdf
"""
import numpy as np

from paper_style import BACKBONES, INK2, SERIES, plt, rows, save

fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.7), sharex=True)
for ax, (tag, title) in zip(axes, (("default", "Default ranks (shared d/2, expert d/4)"), ("small", "Small ranks (shared d/12, expert d/24)"))):
    for i, cfg in enumerate(("D4", "D5", "D6")):
        color, marker, name = SERIES[cfg]
        v = [[r["delta"] for r in rows(f"backbone_{b}") if r["label"] == f"{cfg} {tag}"] for b, _ in BACKBONES]
        ax.errorbar(np.arange(len(v)) + 0.2 * (i - 1), [np.mean(x) for x in v], yerr=[np.std(x, ddof=1) for x in v],
                    fmt=marker, color=color, markersize=5.5, markeredgecolor="white", markeredgewidth=0.6, elinewidth=1.2, label=name)
    ax.axhline(0, color=INK2, linewidth=1, linestyle=(0, (6, 4)), zorder=1)
    ax.set_title(title, fontsize=8, loc="left")
    ax.set_ylabel("Top-1 vs. dense (pp)")
    ax.grid(axis="x", visible=False)
axes[1].set_xticks(range(len(BACKBONES)), [n for _, n in BACKBONES])
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 0.0), handletextpad=0.3, columnspacing=1)
fig.tight_layout()
save(fig, "backbone_comparison.pdf")
