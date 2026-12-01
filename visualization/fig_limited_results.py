"""Limited Track results (slide 17): per-question accuracy of the single representations (heatmap) and fusion vs. single
representation on the three test splits. Data: limited_track/results/runs/*.json.
python visualization/fig_limited_results.py"""
import glob, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from common import out, LIMITED_RESULTS

OUT = out("3_limited_track")
INK, MUTED, RULE, BLUE, ORANGE, GRAY = "#1F1E1C", "#5F5E5A", "#D9D7D2", "#2A78D6", "#EB6834", "#8F8D87"
plt.rcParams.update({"font.family": "Inter", "font.size": 9, "axes.edgecolor": RULE, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
runs = {r["setting"]: r for r in (json.load(open(f, encoding="utf8")) for f in glob.glob(os.path.join(LIMITED_RESULTS, "runs", "*.json")))}
Q = ["task", "color", "motion", "next_action", "goal_side", "goal_dist"]
SINGLE = [("blind (no inputs)", "blind"), ("view only", "view"), ("speech only", "speech"), ("proprio only", "proprio"),
          ("point only", "point"), ("view only (view v2)", "view (v2 encoder)")]
FUSION = [("ours (all 4, MLP)", "fusion: MLP"), ("ours (all 4, Q-Former)", "fusion: Q-Former"),
          ("ours (all 4, Q-Former, per-rep queries)", "fusion: per-rep queries"),
          ("ours (all 4, Q-Former) + relational fusion", "fusion: + relational")]

# single representations x questions, test IID
fig, ax = plt.subplots(figsize=(6.4, 3.0))
rows = SINGLE[:5]; M = np.array([[runs[s][q] for q in Q] for s, _ in rows])
ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if M[i, j] > 0.6 else INK)
ax.set_xticks(range(len(Q)), Q, fontsize=8); ax.set_yticks(range(len(rows)), [n for _, n in rows], fontsize=8)
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
ax.set_title("Single representation, same 2M budget: each answers only some questions (test IID)", fontsize=9, loc="left", color=INK)
fig.savefig(os.path.join(OUT, "single_rep_per_question.png"), dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)

# fusion vs. single representation: bars = test IID, markers = compositional / visual OOD
items = [(n, s, GRAY) for s, n in SINGLE] + [(n, s, BLUE) for s, n in FUSION]
fig, ax = plt.subplots(figsize=(7.2, 3.9)); y = np.arange(len(items))[::-1]
for yi, (n, s, c) in zip(y, items):
    r = runs[s]; iid, co, oo = r["avg"], r["ood"]["test_compositional"]["avg"], r["ood"]["test_visual_ood"]["avg"]
    ax.barh(yi, iid, height=0.62, color=c, zorder=2)
    ax.scatter(co, yi, s=34, marker="o", facecolor="white", edgecolor=ORANGE, lw=1.6, zorder=4)
    ax.scatter(oo, yi, s=34, marker="D", facecolor="white", edgecolor=INK, lw=1.2, zorder=4)
    ax.text(1.01, yi, f"{iid:.2f}", va="center", fontsize=8, color=INK)
ax.set_yticks(y, [n for n, _, _ in items], fontsize=8.5); ax.set_xlim(0, 1.0)
ax.grid(axis="x", color="#ECEBE7", lw=0.8); ax.set_axisbelow(True)
ax.axhline(len(FUSION) - 0.5, color=RULE, lw=0.8)
ax.set_xlabel("exact-match accuracy, 6 frame questions (2M trainable params each, frozen Qwen2.5-0.5B)", fontsize=8)
ax.legend(handles=[Patch(color=GRAY, label="single representation / blind, test IID"), Patch(color=BLUE, label="fusion, test IID"),
                   Line2D([], [], marker="o", ls="", mfc="white", mec=ORANGE, mew=1.6, label="compositional"),
                   Line2D([], [], marker="D", ls="", mfc="white", mec=INK, mew=1.2, label="visual OOD")],
          fontsize=7.5, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False)
fig.savefig(os.path.join(OUT, "results_fusion_vs_single.png"), dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("wrote single_rep_per_question.png, results_fusion_vs_single.png")
