"""Standard Track architecture, as in standard_track/ (omnibench/model.py, encoders.py, configs/default.yaml)
-> 4_standard_track/architecture_standard.png.
python visualization/fig_standard_arch.py"""
import glob, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from common import HERE, out
OUT = out("4_standard_track")
for f in glob.glob(os.path.join(HERE, "fonts", "*.ttf")): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Inter"})
INK, MUTED, RULE, PANEL, BLUE, ORANGE = "#1F1E1C", "#5F5E5A", "#D9D7D2", "#F4F3F0", "#2A78D6", "#EB6834"
LBLUE = "#DCE9F8"

def box(ax, x, y, w, h, fc, ec="none", r=0.12, lw=1, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls))

def arrow(ax, a, b, color=MUTED, lw=1.2, rad=0.0, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=10, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

fig = plt.figure(figsize=(16, 8.4)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 20); ax.set_ylim(0, 10.5); ax.axis("off")
for x, t in ((0.3, "13 input branches"), (4.35, "Branch encoder"), (7.55, "Over time"), (10.05, "Projector"), (12.25, "Backbone (varies)"), (15.95, "Heads")):
    ax.text(x, 10.15, t, fontsize=10, color=MUTED, weight="semibold")

# family, branch, input, encoder, frozen pretrained part (None = trained from scratch)
ROWS = [("Vision", "vision", "front RGB", "Linear 512 → 128", "ResNet18"),
        ("", "multiview", "overhead + side RGB", "Linear 1024 → 128", "ResNet18"),
        ("", "depth", "depth image", "small CNN", None),
        ("", "segmentation", "instance masks", "small CNN", None),
        ("", "flow", "optical flow", "small CNN", None),
        ("Geometry", "points", "world point cloud", "PointNet", None),
        ("", "mesh", "target mesh (static)", "graph net (GIN)", None),
        ("Sound", "speech", "spoken instruction", "Linear 384 → 128", "Whisper-tiny"),
        ("", "impact", "impact audio (proxy)", "small CNN", None),
        ("State &\ncontact", "timeseries", "EE motion, joints, fingers", "MLP", None),
        ("", "force", "contact force", "MLP", None),
        ("", "tactile", "finger pads (proxy)", "small CNN", None),
        ("", "proprio", "EE pose, joints, fingers", "MLP", None)]
Y0, DY, H = 9.45, 0.6, 0.46
ys = [Y0 - i * DY for i in range(len(ROWS))]
for (fam, name, inp, enc, pre), y in zip(ROWS, ys):
    if fam: ax.text(0.3, y + 0.2, fam, fontsize=8.5, color=BLUE, weight="semibold", va="top", linespacing=1.15)
    ax.text(1.2, y + 0.08, name, fontsize=9.2, color=INK, weight="semibold", va="center")
    ax.text(2.55, y + 0.08, inp, fontsize=7.6, color=MUTED, va="center")
    if pre:                                                    # frozen pretrained feature extractor + trained linear
        box(ax, 4.35, y - H / 2, 1.35, H, INK, r=0.08)
        ax.text(5.025, y, pre, fontsize=7.8, color="white", ha="center", va="center", weight="semibold")
        arrow(ax, (5.72, y), (5.88, y), INK, lw=1)
        box(ax, 5.9, y - H / 2, 1.3, H, BLUE, r=0.08)
        ax.text(6.55, y, enc, fontsize=7.2, color="white", ha="center", va="center")
    else:
        box(ax, 4.35, y - H / 2, 2.85, H, BLUE, r=0.08)
        ax.text(5.775, y, enc, fontsize=8, color="white", ha="center", va="center")
    arrow(ax, (7.25, y), (7.5, y))
ytop, ybot = ys[0] + H / 2, ys[-1] - H / 2
# over time: temporal conv + pooling (mesh: one vector, repeated)
box(ax, 7.55, ybot, 2.1, ytop - ybot, BLUE, r=0.16)
ax.text(8.6, 6.95, "temporal conv\n(k = 3) per branch", fontsize=9, color="white", ha="center", va="center", weight="semibold", linespacing=1.2)
ax.text(8.6, 5.9, "→ average-pool\nover time", fontsize=8.5, color="white", ha="center", va="center", linespacing=1.2)
ax.text(8.6, 4.55, "QA: whole episode\n→ 16 tokens / branch", fontsize=8, color="white", ha="center", va="center", linespacing=1.2)
ax.text(8.6, 3.55, "EE: now + 15 previous\nframes → 1 token / branch", fontsize=8, color="white", ha="center", va="center", linespacing=1.2)
arrow(ax, (9.7, 6.2), (10.0, 6.2), INK)
# projector
box(ax, 10.05, ybot, 1.85, ytop - ybot, BLUE, r=0.16)
ax.text(10.975, 7.0, "per branch:\nLayerNorm +\nLinear 128 → d", fontsize=8.5, color="white", ha="center", va="center", weight="semibold", linespacing=1.2)
ax.text(10.975, 5.55, "+ modality\nembedding\n+ time\nembedding", fontsize=8, color="white", ha="center", va="center", linespacing=1.2)
ax.text(10.975, 3.95, "scaled to the\ntext-embedding\nsize", fontsize=7.6, color="white", ha="center", va="center", linespacing=1.2)
arrow(ax, (11.95, 6.2), (12.2, 6.2), INK)
ax.text(12.07, 6.45, "", fontsize=7)

# backbone
box(ax, 12.25, 3.15, 3.15, 6.45, INK, r=0.22)
ax.text(13.825, 8.85, "LLM", fontsize=17, color="white", ha="center", va="center", weight="semibold")
ax.text(13.825, 8.35, "frozen + LoRA r16", fontsize=8.5, color="#BFBDB8", ha="center", va="center")
box(ax, 12.55, 7.55, 2.55, 0.42, BLUE, r=0.08)
ax.text(13.825, 7.76, "LoRA on attention", fontsize=8, color="white", ha="center", va="center", weight="semibold")
for k, (n, f) in enumerate([("0.5B", "Qwen2.5"), ("1B", "Llama-3.2"), ("2B", "Qwen3.5"), ("3B", "Llama-3.2"), ("4B", "Qwen3.5")]):
    y = 6.95 - k * 0.42
    ax.text(12.6, y, n, fontsize=9, color="white", va="center", weight="semibold")
    ax.text(13.2, y, f, fontsize=8.5, color="#BFBDB8", va="center")
ax.text(13.825, 4.35, "input sequence", fontsize=7.6, color="#9A9893", ha="center", va="center")
ax.text(13.825, 3.85, "[sensor tokens] [prompt]\n(+ [action query] for EE)", fontsize=7.8, color="#D9D7D2", ha="center", va="center", linespacing=1.25)
ax.text(14.05, 2.95, "Qwen's native vision tower is not used:\nevery backbone gets the same sensor tokens", fontsize=7.6, color=ORANGE, ha="center", va="top", linespacing=1.2)

# prompts
box(ax, 4.35, 0.35, 7.55, 1.25, "white", ec=MUTED, lw=1)
ax.text(4.5, 1.33, "prompt (frozen text embeddings)", fontsize=8, color=MUTED, va="center")
ax.text(4.5, 0.98, "QA:  “Question: Does the end-effector finish higher than it starts?  Answer:”", fontsize=8.2, color=INK, va="center", style="italic")
ax.text(4.5, 0.62, "EE:  “Predict the next end-effector XYZ delta in meters and gripper opening. Instruction: …”", fontsize=8.2, color=INK, va="center", style="italic")
ax.plot([11.9, 12.5, 12.5], [1.25, 1.25, 2.2], color=MUTED, lw=1.2)              # prompt -> LLM, left of the note
arrow(ax, (12.5, 2.2), (12.5, 3.12), MUTED)

# heads
box(ax, 15.95, 7.0, 3.7, 1.6, PANEL)
ax.text(16.1, 8.35, "QA", fontsize=10, color=INK, weight="semibold", va="center")
ax.text(16.1, 7.85, "LLM's own output layer (frozen)", fontsize=8, color=MUTED, va="center")
ax.text(16.1, 7.35, "→ answer text, e.g. “yes”", fontsize=9, color=INK, va="center")
arrow(ax, (15.45, 7.8), (15.9, 7.8), INK)
box(ax, 15.95, 4.3, 3.7, 2.2, PANEL)
ax.text(16.1, 6.25, "EE action", fontsize=10, color=INK, weight="semibold", va="center")
box(ax, 16.1, 5.25, 3.4, 0.7, BLUE, r=0.08)
ax.text(17.8, 5.6, "action head: last hidden state\n→ LayerNorm → MLP → 4 numbers", fontsize=7.6, color="white", ha="center", va="center", linespacing=1.15)
ax.text(16.1, 4.75, "→ Δx, Δy, Δz (m) + gripper opening", fontsize=9, color=INK, va="center")
arrow(ax, (15.45, 5.6), (15.9, 5.6), INK)
box(ax, 15.95, 2.75, 3.7, 1.15, "white", ec=ORANGE, lw=1.2)
ax.text(16.1, 3.6, "Execution", fontsize=10, color=ORANGE, weight="semibold", va="center")
ax.text(16.1, 3.1, "same EE model drives the simulator\nfor 96 steps, re-observing each step", fontsize=7.6, color=MUTED, va="center", linespacing=1.15)
arrow(ax, (17.8, 4.25), (17.8, 3.95), ORANGE)

# training tracks
box(ax, 12.75, 0.35, 6.9, 1.25, PANEL)
ax.text(12.9, 1.33, "training tracks (separate checkpoints)", fontsize=8, color=MUTED, va="center")
ax.text(12.9, 0.95, "QA-only", fontsize=8.8, color=INK, weight="semibold", va="center"); ax.text(13.9, 0.95, "answer loss", fontsize=8, color=MUTED, va="center")
ax.text(15.6, 0.95, "Action-only", fontsize=8.8, color=INK, weight="semibold", va="center"); ax.text(17.15, 0.95, "EE loss", fontsize=8, color=MUTED, va="center")
ax.text(12.9, 0.6, "Joint-to-Action", fontsize=8.8, color=INK, weight="semibold", va="center")
ax.text(14.85, 0.6, "QA + EE together, then EE only", fontsize=8, color=MUTED, va="center")

# legend
for k, (c, ec, t) in enumerate(((BLUE, "none", "trained"), (INK, "none", "frozen / pretrained"))):
    x = 0.3 + k * 1.6; box(ax, x, 0.55, 0.3, 0.2, c, ec=ec, r=0.04); ax.text(x + 0.42, 0.65, t, fontsize=8, color=MUTED, va="center")
fig.savefig(os.path.join(OUT, "architecture_standard.png"), dpi=200, facecolor="white"); plt.close(fig)
print("wrote architecture_standard.png")
