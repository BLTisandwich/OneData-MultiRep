"""Standard Track result figures, plain grouped bars (4_standard_track/):
  qa_by_split.png         QA-only encoder-category macro accuracy per test split, episode-bootstrap 95% CI (from the JSON)
  execution_by_split.png  assisted execution success per test split, Wilson 95% CI (computed from the counts, all models alike)
  qa_by_branch.png        QA-only accuracy per encoder category (test IID), categories with n >= 13 questions
Bars are always in size order (0.5B, 1B, 2B, 3B, 4B); color = model family only; no highlighting.
python visualization/fig_standard_results.py"""
import glob, json, math, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

from common import HERE, out, STANDARD_RESULTS
OUT = out("4_standard_track")
RES = STANDARD_RESULTS
for f in glob.glob(os.path.join(HERE, "fonts", "*.ttf")): fm.fontManager.addfont(f)
INK, MUTED, RULE = "#1F1E1C", "#5F5E5A", "#D9D7D2"
plt.rcParams.update({"font.family": "Inter", "axes.edgecolor": RULE, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": MUTED, "axes.spines.top": False, "axes.spines.right": False})

sel = json.load(open(os.path.join(RES, "selected_results.json"), encoding="utf8"))
tm = json.load(open(os.path.join(RES, "qwen25_05b_teammate.json"), encoding="utf8"))
prof = {(p["model"], p["execution_track"]): p for p in sel["profiles"]}
# (label, family, color, QA-only dict, execution dict, execution track shown)
M = [("Qwen2.5-0.5B", "Qwen", "#9CC3EE", tm["qa_only"]["qa"], tm["joint_to_action"]["execution"], "Joint-to-Action"),
     ("Llama-3.2-1B", "Llama", "#CFCDC8", prof[("Llama-3.2-1B-Instruct", "joint_action")]["qa"], prof[("Llama-3.2-1B-Instruct", "joint_action")]["execution"], "Joint-to-Action"),
     ("Qwen3.5-2B", "Qwen", "#4A8FDB", prof[("Qwen3.5-2B", "joint_action")]["qa"], prof[("Qwen3.5-2B", "joint_action")]["execution"], "Joint-to-Action"),
     ("Llama-3.2-3B", "Llama", "#77756F", prof[("Llama-3.2-3B-Instruct", "action")]["qa"], prof[("Llama-3.2-3B-Instruct", "action")]["execution"], "Action-only"),
     ("Qwen3.5-4B", "Qwen", "#1D5BA6", prof[("Qwen3.5-4B", "joint_action")]["qa"], prof[("Qwen3.5-4B", "joint_action")]["execution"], "Joint-to-Action")]
SPLITS = [("test_iid", "IID"), ("test_compositional", "Compositional"), ("test_visual_ood", "Visual OOD")]

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def grouped(ax, groups, vals, los, his, fmt, labels_n=None):
    W = 0.15; x0 = np.arange(len(groups))
    for i, (lab, fam, col, *_r) in enumerate(M):
        x = x0 + (i - 2) * W
        v = np.array([vals[g][i] for g in range(len(groups))])
        lo = np.array([los[g][i] for g in range(len(groups))]); hi = np.array([his[g][i] for g in range(len(groups))])
        ax.bar(x, v, W * 0.9, color=col, label=lab, zorder=2)
        ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.2, zorder=3)
        for xi, vi, hii in zip(x, v, hi): ax.text(xi, hii + 1.2, fmt(vi), ha="center", va="bottom", fontsize=7.2, color=MUTED)
    ax.set_xticks(x0); ax.set_xticklabels(groups if labels_n is None else [f"{g}\n" + labels_n[k] for k, g in enumerate(groups)], fontsize=10.5, color=INK)
    ax.tick_params(axis="x", length=0); ax.grid(axis="y", color="#EEEDEA", lw=0.8, zorder=0); ax.set_axisbelow(True)

def legend(fig, extra=None):
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c, *_ in M]
    labs = [l if extra is None else f"{l}  ({extra[i]})" for i, (l, *_r) in enumerate(M)]
    fig.legend(h, labs, loc="upper center", ncol=5 if extra is None else 3, frameon=False, fontsize=9.2, bbox_to_anchor=(0.5, 0.985))

# ---- 1. QA by split
vals, los, his = [], [], []
for sp, _ in SPLITS:
    r = [m[3][f"{sp}/full_matched/all"] for m in M]
    vals.append([x["encoder_macro_accuracy"] * 100 for x in r])
    los.append([x["encoder_macro_episode_bootstrap_ci95"][0] * 100 for x in r]); his.append([x["encoder_macro_episode_bootstrap_ci95"][1] * 100 for x in r])
fig, ax = plt.subplots(figsize=(11, 4.6)); fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.13)
grouped(ax, [s[1] for s in SPLITS], vals, los, his, lambda v: f"{v:.1f}")
ax.set_ylim(0, 90); ax.set_ylabel("QA accuracy (%)\nencoder-category macro", fontsize=9.5)
legend(fig)
fig.text(0.07, 0.015, "QA-only checkpoints, full observation. Error bars: episode-bootstrap 95% interval. One seed per model.", fontsize=8, color=MUTED)
fig.savefig(os.path.join(OUT, "qa_by_split.png"), dpi=200, facecolor="white"); plt.close(fig)

# ---- 2. Execution by split
vals, los, his, ns = [], [], [], []
for sp, _ in SPLITS:
    e = [m[4][sp] for m in M]; n = e[0]["episodes"]; ns.append(f"n = {n} scenes")
    vals.append([x["successes"] / x["episodes"] * 100 for x in e])
    ci = [wilson(x["successes"], x["episodes"]) for x in e]
    los.append([c[0] * 100 for c in ci]); his.append([c[1] * 100 for c in ci])
fig, ax = plt.subplots(figsize=(11, 4.9)); fig.subplots_adjust(left=0.07, right=0.99, top=0.83, bottom=0.15)
grouped(ax, [s[1] for s in SPLITS], vals, los, his, lambda v: f"{v:.0f}", labels_n=ns)
ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("execution success (%)", fontsize=9.5)
legend(fig, extra=[m[5] for m in M])
fig.text(0.07, 0.015, "Assisted simulation, 96 model-driven steps per scene; the completed track per model is shown. Error bars: Wilson 95% interval. One seed.",
         fontsize=8, color=MUTED)
fig.savefig(os.path.join(OUT, "execution_by_split.png"), dpi=200, facecolor="white"); plt.close(fig)

# ---- 2b. Offline EE target error by split (same checkpoints as the execution figure)
EE = [tm["joint_to_action"]["offline_ee"]] + [prof[k]["ee"] for k in
      (("Llama-3.2-1B-Instruct", "joint_action"), ("Qwen3.5-2B", "joint_action"), ("Llama-3.2-3B-Instruct", "action"), ("Qwen3.5-4B", "joint_action"))]
def ee_get(e, sp): return e.get(sp) or e[f"{sp}/full/all"]
vals, los, his, ns = [], [], [], []
for sp, _ in SPLITS:
    r = [ee_get(e, sp) for e in EE]; ns.append(f"n = {r[0]['episodes']} episodes × 95 steps")
    vals.append([x["absolute_target_mae_cm"] * 10 for x in r])                       # cm -> mm
    los.append([x["delta_mae_episode_bootstrap_ci95_cm"][0] * 10 for x in r]); his.append([x["delta_mae_episode_bootstrap_ci95_cm"][1] * 10 for x in r])
fig, ax = plt.subplots(figsize=(11, 4.9)); fig.subplots_adjust(left=0.07, right=0.99, top=0.83, bottom=0.15)
grouped(ax, [s[1] for s in SPLITS], vals, los, his, lambda v: f"{v:.2f}", labels_n=ns)
for t in ax.texts: t.set_y(t.get_position()[1] - 1.2 + 0.03)                         # value labels: closer offset for the mm scale
ax.set_ylim(0, 2.6); ax.set_ylabel("EE target error (mm)\nlower is better", fontsize=9.5)
legend(fig, extra=[m[5] for m in M])
fig.text(0.07, 0.015, "Offline: every step of the held-out reference episodes, scored against the expert command. "
         "Same checkpoints as the execution figure. Error bars: episode-bootstrap 95% interval. One seed.", fontsize=8, color=MUTED)
fig.savefig(os.path.join(OUT, "ee_by_split.png"), dpi=200, facecolor="white"); plt.close(fig)

# ---- 3. QA by encoder category (test IID), categories with enough questions
CATS = ["vision", "depth", "points", "mesh", "speech", "impact", "timeseries", "force", "tactile", "proprio"]   # architecture order
cnt = M[0][3]["test_iid/full_matched/all"]["per_encoder_count"]
CATS = [c for c in CATS if cnt.get(c, 0) >= 13]
fig, ax = plt.subplots(figsize=(13, 4.6)); fig.subplots_adjust(left=0.06, right=0.995, top=0.86, bottom=0.16)
W = 0.15; x0 = np.arange(len(CATS))
for i, (lab, fam, col, qa, *_r) in enumerate(M):
    acc = qa["test_iid/full_matched/all"]["per_encoder_accuracy"]
    ax.bar(x0 + (i - 2) * W, [acc.get(c, np.nan) * 100 for c in CATS], W * 0.9, color=col, label=lab, zorder=2)
ax.set_xticks(x0); ax.set_xticklabels([f"{c}\nn = {cnt[c]}" for c in CATS], fontsize=10, color=INK); ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 105); ax.set_ylabel("QA accuracy (%), test IID", fontsize=9.5)
ax.grid(axis="y", color="#EEEDEA", lw=0.8, zorder=0); ax.set_axisbelow(True)
legend(fig)
fig.text(0.06, 0.015, "QA-only checkpoints. Questions grouped by the encoder branch that carries the answer; n = questions per branch "
         "(flow and cross-modal omitted, n < 5). Small n: read the pattern, not single bars.", fontsize=8, color=MUTED)
fig.savefig(os.path.join(OUT, "qa_by_branch.png"), dpi=200, facecolor="white"); plt.close(fig)
print("wrote qa_by_split.png, execution_by_split.png, qa_by_branch.png")
