#!/usr/bin/env python3
"""
Accuracy change vs. shared rank for the basis alone (D1), unspecialised experts (D4) and routed experts (D6).

Reads outputs/paper_tables/sweeps.json (python -m experiments.paper_tables sweeps).
Output: figures/rank_sweep.pdf
"""
from paper_style import INK2, SERIES, plt, rows, save

RANKS = (16, 32, 64, 96, 128, 192, 256)
delta = {r["label"]: r["delta"] for r in rows("sweeps")}
fig, ax = plt.subplots(figsize=(3.5, 2.5))
for cfg in ("D6", "D4", "D1"):
    color, marker, name = SERIES[cfg]
    ax.plot(RANKS, [delta[f"{cfg} r={r}"] for r in RANKS], color=color, marker=marker, markersize=5, markeredgecolor="white",
            markeredgewidth=0.6, linewidth=1.6, label=name)
ax.axhline(0, color=INK2, linewidth=1, linestyle=(0, (6, 4)), zorder=1)
ax.set_xscale("log", base=2)
ax.set_xticks(RANKS, [str(r) for r in RANKS])
ax.minorticks_off()
ax.set_xlabel("Shared rank r (expert rank r/2)")
ax.set_ylabel("Top-1 vs. dense (pp)")
ax.legend(loc="lower right")
fig.tight_layout()
save(fig, "rank_sweep.pdf")
