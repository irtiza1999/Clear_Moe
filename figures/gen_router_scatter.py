#!/usr/bin/env python3
"""
Benefit of learned routing over unspecialised experts of the same cost (D6 - D4) vs. router accuracy,
one point per backbone and calibration seed.

Reads outputs/paper_tables/backbone_*.json. Output: figures/router_scatter.pdf
"""
from paper_style import BACKBONES, INK2, SERIES, plt, rows, save

fig, ax = plt.subplots(figsize=(3.5, 2.5))
for tag, cfg, name in (("small", "D6", "Small ranks"), ("default", "D4", "Default ranks")):
    x, y = [], []
    for b, _ in BACKBONES:
        r = {(q["label"], q["seed"]): q for q in rows(f"backbone_{b}")}
        for seed in (42, 123, 456):
            x.append(100 * r[f"D6 {tag}", seed]["router_acc"])
            y.append(r[f"D6 {tag}", seed]["delta"] - r[f"D4 {tag}", seed]["delta"])
    color, marker, _ = SERIES[cfg]
    ax.scatter(x, y, s=34, color=color, marker=marker, edgecolors="white", linewidths=0.6, label=name, zorder=3)
ax.axhline(0, color=INK2, linewidth=1, linestyle=(0, (6, 4)), zorder=1)
ax.set_xlabel("Router accuracy on k-means labels (%)")
ax.set_ylabel("Benefit of routing, D6 - D4 (pp)")
ax.legend(loc="upper right")
fig.tight_layout()
save(fig, "router_scatter.pdf")
