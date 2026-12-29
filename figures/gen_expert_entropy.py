#!/usr/bin/env python3
"""
Mean per-token routing entropy of the learned router (D6) in each converted layer; random routing has ln 4.

Reads outputs/paper_tables/sweeps.json (python -m experiments.paper_tables sweeps).
Output: figures/expert_entropy.pdf
"""
import math

from paper_style import INK2, SERIES, plt, rows, save

row = next(r for r in rows("sweeps") if r["label"] == "D6 r=192")
ent = dict(sorted((int(n.split(".")[1]), v) for n, v in row["token_entropy"].items()))
fig, ax = plt.subplots(figsize=(3.5, 2.1))
bars = ax.bar(range(len(ent)), ent.values(), width=0.5, color=SERIES["D6"][0])
ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=7.5)
ax.axhline(math.log(4), color=INK2, linewidth=1.2, linestyle=(0, (6, 4)))
ax.text(len(ent) - 0.6, math.log(4) + 0.03, "D5, random routing: ln 4 = 1.39", ha="right", va="bottom", fontsize=7.5, color=INK2)
ax.set_xticks(range(len(ent)), list(ent))
ax.set_xlabel("Transformer block")
ax.set_ylim(0, 1.6)
ax.set_ylabel("Routing entropy (nats)")
ax.grid(axis="x", visible=False)
fig.tight_layout()
save(fig, "expert_entropy.pdf")
print("mean", sum(ent.values()) / len(ent))
