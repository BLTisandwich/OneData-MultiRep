"""Limited vs. Standard Track overview (2_benchmark/tracks_overview.png).
Same grammar in both panels: sensor inputs -> encoders -> LLM. Blue = what the track varies, ink/gray = held fixed.
python visualization/fig_tracks.py"""
import glob, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from common import HERE, out
OUT = out("2_benchmark")
for f in glob.glob(os.path.join(HERE, "fonts", "*.ttf")): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Inter"})
INK, MUTED, RULE, PANEL, BLUE = "#1F1E1C", "#5F5E5A", "#D9D7D2", "#F4F3F0", "#2A78D6"
GRAY = "#B4B2AD"

def box(ax, x, y, w, h, fc, ec="none", r=0.12, lw=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))

def arrow(ax, a, b, color=MUTED):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=color, lw=1.3, shrinkA=0, shrinkB=0))

def header(ax, title, question):
    ax.set_xlim(0, 14); ax.set_ylim(1.2, 10); ax.axis("off")
    ax.text(0.3, 9.45, title, fontsize=17, color=INK, weight="semibold", va="center")
    ax.text(0.3, 8.75, question, fontsize=10.5, color=MUTED, va="center")

def rows(ax, items):
    y = 3.05
    for label, text in items:
        ax.plot([0.3, 13.7], [y + 0.32, y + 0.32], color=RULE, lw=0.8)
        ax.text(0.3, y, label, fontsize=9, color=MUTED, va="center")
        ax.text(2.7, y, text, fontsize=10.5, color=INK, va="center", weight="semibold" if label == "Varies" else "normal")
        y -= 0.72

def inputs(ax, y0, y1, n, label):
    h = (y1 - y0 - 0.12 * (n - 1)) / n
    for k in range(n): box(ax, 0.3, y0 + k * (h + 0.12), 0.55, h, PANEL, r=0.06)
    ax.text(0.575, y0 - 0.22, label, fontsize=8, color=MUTED, ha="center", va="top")

# ---------------------------------------------------------------- Limited Track
def limited(ax):
    header(ax, "Limited Track", "Same budget: one large encoder, or several small ones fused?")
    # variant A: one representation, one encoder with the whole budget
    ax.text(1.2, 7.95, "single representation", fontsize=8.5, color=MUTED)
    box(ax, 0.3, 6.75, 0.55, 0.95, PANEL, r=0.06)
    arrow(ax, (0.95, 7.22), (1.5, 7.22))
    box(ax, 1.6, 6.75, 4.6, 0.95, BLUE)
    ax.text(3.9, 7.22, "one encoder  ·  2M", fontsize=10.5, color="white", ha="center", va="center", weight="semibold")
    arrow(ax, (6.3, 7.22), (8.85, 6.6), INK)
    # variant B: several representations, small encoders + fusion, same total budget
    ax.text(1.2, 6.2, "multiple representations", fontsize=8.5, color=MUTED)
    names = ["view", "point", "proprio", "speech"]
    for k, nm in enumerate(names):
        y = 5.45 - k * 0.52
        box(ax, 0.3, y, 0.55, 0.4, PANEL, r=0.06)
        arrow(ax, (0.95, y + 0.2), (1.5, y + 0.2))
        box(ax, 1.6, y, 1.7, 0.4, BLUE)
        ax.text(2.45, y + 0.2, nm, fontsize=8.5, color="white", ha="center", va="center")
        arrow(ax, (3.4, y + 0.2), (3.95, 4.88))
    box(ax, 4.05, 4.4, 2.15, 0.95, BLUE)
    ax.text(5.125, 4.87, "fusion", fontsize=10.5, color="white", ha="center", va="center", weight="semibold")
    ax.text(4.05, 4.25, "encoders + fusion = 2M in total", fontsize=8.5, color=BLUE, va="top")
    arrow(ax, (6.3, 4.87), (8.85, 5.6), INK)
    # fixed LLM
    box(ax, 8.95, 4.4, 2.3, 3.3, INK, r=0.2)
    ax.text(10.1, 6.25, "LLM", fontsize=15, color="white", ha="center", va="center", weight="semibold")
    ax.text(10.1, 5.7, "Qwen2.5-0.5B", fontsize=8.5, color="#BFBDB8", ha="center", va="center")
    ax.text(10.1, 5.35, "frozen", fontsize=8.5, color="#BFBDB8", ha="center", va="center")
    ax.text(11.6, 6.05, "answer", fontsize=10, color=INK, va="center"); arrow(ax, (11.3, 6.05), (11.55, 6.05), INK)
    rows(ax, [("Varies", "encoder set: one representation vs. several fused"),
              ("Fixed", "frozen 0.5B LLM  ·  2M trainable parameters"),
              ("Evaluated by", "Frame QA (6 question types)")])

# ---------------------------------------------------------------- Standard Track
def standard(ax):
    header(ax, "Standard Track", "Same encoders: does a different LLM backbone change the result?")
    for k in range(13):                                         # 13 fixed encoder branches, 2 columns
        c, r = k % 2, k // 2; y = 7.5 - r * 0.5
        box(ax, 0.3 + c * 0.7, y, 0.55, 0.36, PANEL, r=0.05)
        box(ax, 1.9 + c * 1.25, y, 1.1, 0.36, GRAY, r=0.06)
    ax.text(0.3, 4.2, "13 inputs", fontsize=8, color=MUTED, va="top")
    ax.text(1.9, 4.2, "13 encoder branches, fixed", fontsize=8.5, color=MUTED, va="top")
    arrow(ax, (4.45, 6.0), (5.05, 6.0), INK)
    box(ax, 5.15, 5.4, 1.35, 1.2, GRAY)
    ax.text(5.825, 6.0, "projector", fontsize=9, color=INK, ha="center", va="center")
    arrow(ax, (6.6, 6.0), (7.2, 6.0), INK)
    # varied backbones: bar height ~ log size
    bb = [("0.5B", "Qwen2.5", 1.4), ("1B", "Llama-3.2", 1.85), ("2B", "Qwen3.5", 2.3), ("3B", "Llama-3.2", 2.6), ("4B", "Qwen3.5", 2.85)]
    for k, (sz, fam, h) in enumerate(bb):
        x = 7.35 + k * 1.05
        box(ax, x, 4.6, 0.85, h, BLUE, r=0.12)
        ax.text(x + 0.425, 4.6 + h - 0.3, sz, fontsize=10, color="white", ha="center", va="center", weight="semibold")
        ax.text(x + 0.425, 4.35, fam, fontsize=7.5, color=MUTED, ha="center", va="top")
    ax.text(7.35, 7.95, "LLM backbone  ·  LoRA", fontsize=8.5, color=BLUE)
    rows(ax, [("Varies", "LLM backbone: 0.5B – 4B, Qwen and Llama"),
              ("Fixed", "13 encoders (vision, speech pretrained)  ·  LoRA r16"),
              ("Evaluated by", "Episode QA  ·  EE action  ·  Execution")])

fig = plt.figure(figsize=(15, 6.0))
a1 = fig.add_axes([0.0, 0.11, 0.495, 0.89]); limited(a1)
a2 = fig.add_axes([0.505, 0.11, 0.495, 0.89]); standard(a2)
fig.add_artist(plt.Line2D([0.5, 0.5], [0.2, 0.95], color=RULE, lw=1))
box_ax = fig.add_axes([0.0, 0.0, 1, 0.1]); box_ax.set_xlim(0, 30); box_ax.set_ylim(0, 1); box_ax.axis("off")
box(box_ax, 0.3, 0.18, 29.4, 0.62, PANEL, r=0.15)
box_ax.text(15, 0.49, "Shared:  the same 678 episodes and the same splits  (train 418 · val 66 · IID 61 · compositional 67 · visual OOD 66)",
            fontsize=10.5, color=INK, ha="center", va="center")
fig.savefig(os.path.join(OUT, "tracks_overview.png"), dpi=200, facecolor="white"); plt.close(fig)
print("wrote tracks_overview.png")
