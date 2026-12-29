#!/usr/bin/env python3
"""
Redraws the layer-score chart inside the pipeline figure with the measured scores.

Reads clear_moe_pipeline_real.png and outputs/paper_tables/layer_scores.json. Output: figures/clear_moe_pipeline.png
"""
import io

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from paper_style import INK, RESULTS, ROOT, json, plt

GREEN, BOX = "#0f6b14", (583, 312, 967, 752)  # inside of the "Layer scoring" card
scores = [s["composite"] for s in json.loads((RESULTS / "layer_scores.json").read_text())]
sens = json.loads((RESULTS / "layer_scores.json").read_text())[0]["sensitivity"]
top = sorted(range(12), key=lambda i: -scores[i])[:6]

w, h = BOX[2] - BOX[0], BOX[3] - BOX[1]
fig = plt.figure(figsize=(w / 100, h / 100))
ax = fig.add_axes([0.2, 0.33, 0.78, 0.55])
ax.bar(range(12), scores, width=0.7, color=[GREEN if i in top else "#e4e4e4" for i in range(12)], edgecolor=INK, linewidth=0.9)
ax.axhline(0, color=INK, linewidth=1)
ax.grid(False)
ax.set_xticks(range(12))
ax.tick_params(labelsize=10.5, colors=INK)
ax.set_yticks([-0.10, -0.05, 0, 0.05])
fig.text(0.04, 0.93, "$S(l)$", fontsize=13)
fig.text(0.58, 0.215, "Layer index $l$", ha="center", fontsize=12)
for x, c, t in ((0.06, GREEN, "Top-6 selected"), (0.62, "#e4e4e4", "Skipped")):
    fig.patches.append(plt.Rectangle((x, 0.135), 0.05, 0.045, transform=fig.transFigure, facecolor=c, edgecolor=INK))
    fig.text(x + 0.07, 0.14, t, fontsize=12)
fig.text(0.5, 0.075, "Block 0 excluded", ha="center", fontsize=12)
fig.text(0.5, 0.015, f"(sensitivity={sens:.3f})", ha="center", fontsize=12)
img = Image.open(ROOT / "figures" / "clear_moe_pipeline_real.png").convert("RGB")
scale = img.width / 1054  # BOX was measured on a 1054 px wide view
box = tuple(round(v * scale) for v in BOX)
ImageDraw.Draw(img).rectangle(box, fill="white")
buf = io.BytesIO()
fig.savefig(buf, dpi=100 * scale, facecolor="white")
sym = Image.new("RGB", (26, 22), "white")  # the decomposition is approximate: "=" becomes an approximation sign
ImageDraw.Draw(sym).text((4, -3), "\u2248", fill="black", font=ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 21))
img.paste(sym.resize((round(26 * scale), round(22 * scale))), (round(213 * scale), round(901 * scale)))
img.paste(Image.open(buf).convert("RGB").resize((box[2] - box[0], box[3] - box[1])), box[:2])
img.save(ROOT / "figures" / "clear_moe_pipeline.png")
print("saved clear_moe_pipeline.png", img.size, top)
