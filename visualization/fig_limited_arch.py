"""Limited Track architecture, exactly as in multirep_robot.ipynb (cell 12/16/24) for the routed model
"ours (all 4, Q-Former, per-rep queries)", width 208, OmniBench cache (3_limited_track/architecture_limited.png).
Numbers from limited_track/results/runs/ours_all_4_Q_Former_per_rep_queries_s0.json.
python visualization/fig_limited_arch.py"""
import glob, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from common import HERE, out
OUT = out("3_limited_track")
for f in glob.glob(os.path.join(HERE, "fonts", "*.ttf")): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Inter"})
INK, MUTED, RULE, PANEL, BLUE, ORANGE = "#1F1E1C", "#5F5E5A", "#D9D7D2", "#F4F3F0", "#2A78D6", "#EB6834"
LBLUE = "#DCE9F8"

def box(ax, x, y, w, h, fc, ec="none", r=0.14, lw=1, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls))

def arrow(ax, a, b, color=MUTED, lw=1.2, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

fig = plt.figure(figsize=(16, 7.8)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 20); ax.set_ylim(0.2, 10.6); ax.axis("off")

# ---- column headers
for x, t in ((0.3, "Input (one moment)"), (3.1, "Encoder  ·  params"), (7.15, "Tokens"), (9.75, "Fusion"), (15.1, "Frozen LLM")):
    ax.text(x, 10.25, t, fontsize=10, color=MUTED, weight="semibold")

# ---- four representations: input -> encoder -> tokens -> its own query group
REPS = [("view", "3 cameras, 128 px\n(pooled to 64 px)", "CNN, 3 stride-2 convs,\nshared over cameras", "597k", 48, "4×4 per camera = 48"),
        ("point", "768 points\nxyz + rgb, table removed", "mini PointNet: point MLP,\nmax-pool into 32 groups", "90k", 32, "32 groups = 32"),
        ("proprio", "last 1 s: 12 steps × 11\n(joints, gripper, EE xyz)", "linear + 2 residual\ntemporal convs", "265k", 12, "1 per step = 12"),
        ("speech", "spoken instruction\nlog-mel 40 × 250", "3 stride-2 temporal\nconvs, pooled", "480k", 24, "24")]
QF = (9.75, 3.35, 2.75, 6.0)                                 # Q-Former box x, y, w, h
for k, (name, inp, enc, par, ntok, tok_note) in enumerate(REPS):
    y = 8.0 - k * 1.42                                         # row center
    box(ax, 0.3, y - 0.5, 2.45, 1.0, PANEL)
    ax.text(0.45, y + 0.28, name, fontsize=10.5, color=INK, weight="semibold", va="center")
    ax.text(0.45, y - 0.15, inp, fontsize=7.6, color=MUTED, va="center", linespacing=1.15)
    arrow(ax, (2.8, y), (3.05, y))
    box(ax, 3.1, y - 0.5, 3.0, 1.0, BLUE)
    ax.text(3.25, y + 0.05, enc, fontsize=8.2, color="white", va="center", linespacing=1.15)
    ax.text(5.98, y + 0.3, par, fontsize=8.2, color="white", ha="right", va="center", weight="semibold")
    arrow(ax, (6.15, y), (7.1, y))
    n = min(ntok, 12)                                          # token strip, to scale up to 12 squares
    for j in range(n): box(ax, 7.15 + j * 0.19, y - 0.08, 0.15, 0.16, BLUE if j < n - (ntok > 12) else LBLUE, r=0.03)
    ax.text(7.15, y - 0.25, tok_note + " tokens", fontsize=7.6, color=MUTED, va="top")
    arrow(ax, (9.5, y), (10.0, y), MUTED)
ax.text(7.15, 2.85, "+ LayerNorm and a type embedding\nper representation (width 208)", fontsize=7.6, color=MUTED, va="top", linespacing=1.2)

# ---- Q-Former with per-representation queries
box(ax, *QF, fc=LBLUE, r=0.2)
for k in range(4): box(ax, 9.95, 8.0 - k * 1.42 - 0.27, 2.4, 0.54, BLUE, r=0.1)
ax.text(QF[0] + 0.15, QF[1] + QF[3] - 0.25, "Q-Former, 1 layer", fontsize=9.5, color=INK, weight="semibold", va="top")
ax.text(QF[0] + 0.15, QF[1] + QF[3] - 0.62, "cross-attention: each group of 4 queries\nreads only its own representation",
        fontsize=7.2, color=INK, va="top", linespacing=1.15)
ax.text(11.12, 7.29, "self-attention over all 16 queries\n+ question: representations mix here",
        fontsize=7.2, color=BLUE, ha="center", va="center", weight="semibold", linespacing=1.15)
for k in range(3):                                             # the groups exchange information
    y0 = 8.0 - k * 1.42 - 0.3; y1 = 8.0 - (k + 1) * 1.42 + 0.3
    a, b = (11.12, y0), (11.12, y1)
    if k == 0: a, b = (11.12, y0), (11.12, 7.55)
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="<|-|>", mutation_scale=8, color=BLUE, lw=1.1, shrinkA=0, shrinkB=0))
    if k == 0: ax.add_patch(FancyArrowPatch((11.12, 7.03), (11.12, y1), arrowstyle="<|-|>", mutation_scale=8, color=BLUE, lw=1.1, shrinkA=0, shrinkB=0))
# redraw query squares on top of the group bands
for k in range(4):
    y = 8.0 - k * 1.42
    for j in range(4): box(ax, 10.1 + j * 0.3, y - 0.12, 0.22, 0.24, "white", r=0.04)
    ax.text(11.35, y, "4 queries", fontsize=7.8, color="white", va="center", weight="semibold")

# ---- output projection -> 16 soft tokens -> LLM
arrow(ax, (12.55, 6.2), (13.0, 6.2), INK)
box(ax, 13.05, 5.45, 1.6, 1.5, PANEL, ec=MUTED, lw=0.8)
ax.text(13.85, 6.45, "Linear\n208 → 896", fontsize=8.2, color=INK, ha="center", va="center", linespacing=1.15)
ax.text(13.85, 5.78, "RMS scale to\nLLM embeddings", fontsize=7, color=MUTED, ha="center", va="center", linespacing=1.1)
arrow(ax, (14.7, 6.2), (15.05, 6.2), INK)
ax.text(13.85, 7.05, "→ 16 soft tokens", fontsize=8.4, color=BLUE, ha="center", va="bottom", weight="semibold")
box(ax, 15.1, 3.35, 2.4, 6.0, INK, r=0.22)
ax.text(16.3, 6.75, "LLM", fontsize=17, color="white", ha="center", va="center", weight="semibold")
ax.text(16.3, 6.15, "Qwen2.5-0.5B-Instruct", fontsize=8, color="#BFBDB8", ha="center", va="center")
ax.text(16.3, 5.8, "frozen", fontsize=8, color="#BFBDB8", ha="center", va="center")
ax.text(16.3, 4.6, "[16 soft tokens]\n[Question: … Answer:]\n[answer]", fontsize=7.6, color="#D9D7D2", ha="center", va="center", linespacing=1.3)
arrow(ax, (17.55, 6.2), (17.95, 6.2), INK)
ax.text(18.05, 6.42, "“blue”", fontsize=12, color=INK, va="center", weight="semibold")
ax.text(18.05, 5.95, "loss on the answer\ntokens only", fontsize=7.6, color=MUTED, va="top", linespacing=1.15)

# ---- question path: frozen token embeddings -> (LLM text) / (Linear -> Q-Former) / (mean -> router)
box(ax, 9.75, 0.45, 5.6, 1.05, "white", ec=MUTED, lw=1)
ax.text(9.95, 1.15, "“Question: What color is the object the robot must handle? Answer:”", fontsize=8.2, color=INK, va="center", style="italic")
ax.text(9.95, 0.72, "frozen LLM token embeddings", fontsize=7.6, color=MUTED, va="center")
box(ax, 10.15, 2.05, 1.95, 0.8, PANEL, ec=MUTED, lw=0.8)
ax.text(11.12, 2.45, "Linear 896 → 208\n+ LayerNorm", fontsize=7.6, color=INK, ha="center", va="center", linespacing=1.1)
arrow(ax, (11.12, 1.55), (11.12, 2.0), MUTED); arrow(ax, (11.12, 2.9), (11.12, 3.3), MUTED)
arrow(ax, (15.4, 1.0), (16.3, 3.3), MUTED, rad=0.25)
# router (test time)
box(ax, 3.1, 0.45, 3.0, 1.05, "white", ec=ORANGE, lw=1.3)
ax.text(3.25, 1.15, "Router (test time)", fontsize=9, color=ORANGE, va="center", weight="semibold")
ax.text(3.25, 0.74, "mean question embedding → MLP\n→ one of 15 encoder subsets", fontsize=7.2, color=MUTED, va="center", linespacing=1.1)
arrow(ax, (9.7, 0.98), (6.15, 0.98), ORANGE)
ax.plot([6.35, 6.35], [1.5, 7.75 + 0.6], color=ORANGE, lw=1.2, ls=(0, (3, 2)))
for k in range(4): ax.plot([6.15, 6.35], [8.0 - k * 1.42 - 0.35] * 2, color=ORANGE, lw=1.2, ls=(0, (3, 2)))
ax.text(6.22, 1.75, "skipped encoders\nare not run", fontsize=7.4, color=ORANGE, ha="right", va="bottom", linespacing=1.1)
# variant (not in this model): relational fusion before the Q-Former
box(ax, 7.05, 1.45, 2.5, 0.95, "white", ec=BLUE, lw=1, ls=(0, (3, 2)))
ax.text(7.18, 2.22, "variant: + relational fusion", fontsize=7.6, color=BLUE, va="top", weight="semibold")
ax.text(7.18, 1.9, "2-layer joint attention over all\ntokens + question, before Q-Former", fontsize=6.8, color=MUTED, va="top", linespacing=1.1)

# ---- budget bracket
ax.plot([3.1, 3.1, 12.5, 12.5], [9.55, 9.7, 9.7, 9.55], color=BLUE, lw=1.2)
ax.text(7.8, 9.78, "trainable core = encoders + Q-Former = 1.96M   (budget 2M, same for every setting)",
        fontsize=8.8, color=BLUE, ha="center", va="bottom", weight="semibold")
ax.text(13.05, 5.25, "interface layers\n(0.37M, counted\nseparately)", fontsize=7, color=MUTED, va="top", linespacing=1.1)

# ---- legend
for k, (c, ec, t) in enumerate(((BLUE, "none", "trained"), (INK, "none", "frozen"), ("white", ORANGE, "router, test time"), (PANEL, "none", "input"))):
    x = 17.95; y = 3.2 - k * 0.42
    box(ax, x, y - 0.1, 0.3, 0.2, c, ec=ec, r=0.04, lw=1.2); ax.text(x + 0.42, y, t, fontsize=8, color=MUTED, va="center")
fig.savefig(os.path.join(OUT, "architecture_limited.png"), dpi=200, facecolor="white"); plt.close(fig)
print("wrote architecture_limited.png")
