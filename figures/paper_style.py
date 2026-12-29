"""Shared look of the result figures: one fixed colour per configuration."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "outputs" / "paper_tables"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = {  # colour, marker, name
    "D6": ("#257de0", "o", "D6 routed experts"),
    "D4": ("#f47230", "s", "D4 unspecialised experts"),
    "D5": ("#00b894", "^", "D5 random routing"),
    "D1": (INK2, "D", "D1 shared basis only"),
}
BACKBONES = [("deit_tiny", "DeiT-T"), ("deit_small", "DeiT-S"), ("vit_small", "ViT-S"), ("deit_base", "DeiT-B"), ("vit_base", "ViT-B")]
plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 7.5, "pdf.fonttype": 42,
})


def rows(name):
    return json.loads((RESULTS / f"{name}.json").read_text())["rows"]


def save(fig, name):
    fig.savefig(ROOT / "figures" / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)
