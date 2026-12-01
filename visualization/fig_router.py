"""Router savings (3_limited_track/router_savings.png): accuracy vs. encoder cost for the 15 fixed subsets of the routed
model, the router's lambda sweep, oracle routing; plus which representations the router runs per question.
Data: limited_track/results/router_stages.json (test IID, 900 questions).
python visualization/fig_router.py"""
import glob, json, os
from itertools import combinations
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

from common import HERE, out, LIMITED_RESULTS
OUT = out("3_limited_track")
ST = os.path.join(LIMITED_RESULTS, "router_stages.json")
for f in glob.glob(os.path.join(HERE, "fonts", "*.ttf")): fm.fontManager.addfont(f)
INK, MUTED, RULE, PANEL, BLUE, ORANGE, GRAY = "#1F1E1C", "#5F5E5A", "#D9D7D2", "#F4F3F0", "#2A78D6", "#EB6834", "#9A9893"
plt.rcParams.update({"font.family": "Inter", "axes.edgecolor": RULE, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": MUTED, "axes.spines.top": False, "axes.spines.right": False})

d = json.load(open(ST, encoding="utf8"))
REPS = ["view", "point", "proprio", "speech"]
PAR = dict(view=597376, point=89856, proprio=264992, speech=479856)     # encoder params of the routed model
SUBS = [s for k in range(1, 5) for s in combinations(REPS, k)]
C = np.array(d["subsets"]["C_test"], bool)
cost = np.array([sum(PAR[r] for r in s) for s in SUBS]) / sum(PAR.values()); acc = C.mean(0)   # balanced: mean = avg over questions
lam = {float(k): v["test"] for k, v in d["router"].items()}; lstar = float(d["lambda_star"])
orc = json.loads(json.dumps(d["final"]["oracle routing (upper bound)"])) if isinstance(d["final"]["oracle routing (upper bound)"], dict) else None

fig = plt.figure(figsize=(13, 5.6))
ax = fig.add_axes([0.065, 0.12, 0.56, 0.76])
ax.grid(True, color="#EEEDEA", lw=0.8); ax.set_axisbelow(True)
ax.scatter(cost, acc, s=46, color=GRAY, zorder=2, label="fixed subset of encoders")
lab = {("view",): "view", ("point",): "point", ("proprio",): "proprio", ("speech",): "speech",
       tuple(REPS): "all 4", ("point", "proprio", "speech"): "point + proprio + speech"}
off = {"view": (8, -3), "point": (8, -3), "proprio": (8, -3), "speech": (8, -3), "all 4": (-8, -16), "point + proprio + speech": (0, -18)}
for s, c, a in zip(SUBS, cost, acc):
    if s in lab:
        t = lab[s]; ha = "right" if t == "all 4" else ("center" if t.startswith("point +") else "left")
        ax.annotate(t, (c, a), xytext=off[t], textcoords="offset points", fontsize=9, color=MUTED, ha=ha)
xs = sorted(lam); rc = [lam[l]["cost"] for l in xs]; ra = [lam[l]["avg"] for l in xs]
ax.plot(rc, ra, color=BLUE, lw=2, zorder=3); ax.scatter(rc, ra, s=40, color=BLUE, zorder=4, label="router, λ = 0 … 3")
for l, xy, ha in ((0.0, (6, 6), "left"), (1.0, (-9, -2), "right"), (3.0, (0, -15), "center")):
    ax.annotate(f"λ = {l:g}", (lam[l]["cost"], lam[l]["avg"]), xytext=xy, textcoords="offset points",
                fontsize=8.5, color=BLUE, ha=ha, va="center" if l == 1.0 else "baseline")
ax.scatter([lam[lstar]["cost"]], [lam[lstar]["avg"]], s=170, color=BLUE, edgecolor="white", lw=2, zorder=5)
ax.annotate(f"λ* = {lstar:g}\n{lam[lstar]['avg']:.3f} at {lam[lstar]['cost'] * 100:.0f}% cost", (lam[lstar]["cost"], lam[lstar]["avg"]),
            xytext=(10, -42), textcoords="offset points", fontsize=10, color=BLUE, weight="semibold", linespacing=1.15)
o = d["final"]["oracle routing (upper bound)"]; o = json.loads(o.replace("'", '"')) if isinstance(o, str) else o
ax.scatter([o["cost"]], [o["avg"]], marker="*", s=180, color="white", edgecolor=MUTED, lw=1.2, zorder=4, label="oracle routing (upper bound)")
# saving arrow: all 4 -> router at lambda*
a4 = acc[SUBS.index(tuple(REPS))]
ax.annotate("", xy=(lam[lstar]["cost"] + 0.03, 1.035), xytext=(1.0, 1.035),
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3, mutation_scale=12))
ax.text((1.0 + lam[lstar]["cost"]) / 2 + 0.015, 1.045, f"{(1 - lam[lstar]['cost']) * 100:.0f}% less encoder compute,  same accuracy ({lam[lstar]['avg']:.3f} vs {a4:.3f})",
        fontsize=10, color=INK, ha="center", va="bottom", weight="semibold")
ax.set_xlim(0, 1.06); ax.set_ylim(0.25, 1.1); ax.set_yticks(np.arange(0.3, 1.01, 0.1))
ax.set_xlabel("encoder cost per question  (share of encoder parameters run)", fontsize=10)
ax.set_ylabel("accuracy, test IID", fontsize=10)
ax.legend(loc="lower right", frameon=False, fontsize=9)

# ---- right: which representations the router runs per question (lambda*)
QS = ["task", "color", "motion", "next_action", "goal_side", "goal_dist"]
CH = {"task": ["speech"], "color": ["speech"], "motion": ["point", "proprio"], "next_action": ["point", "proprio", "speech"],
      "goal_side": ["point"], "goal_dist": ["point"]}           # router_choices.md: every question routed 100% to one subset
bx = fig.add_axes([0.69, 0.12, 0.29, 0.76]); bx.set_xlim(-1.6, 4); bx.set_ylim(-1.3, len(QS) + 0.4); bx.axis("off")
bx.text(-1.6, len(QS) + 0.25, f"What the router runs (λ* = {lstar:g})", fontsize=11, color=INK, weight="semibold")
for j, r in enumerate(REPS):
    bx.text(j + 0.5, len(QS) - 0.35, r, fontsize=9, color=MUTED if r != "view" else GRAY, ha="center")
for i, q in enumerate(QS):
    y = len(QS) - 1 - i
    bx.text(-1.6, y, q, fontsize=10, color=INK, va="center")
    for j, r in enumerate(REPS):
        on = r in CH[q]
        bx.scatter([j + 0.5], [y], s=190 if on else 60, color=BLUE if on else "white", edgecolor=BLUE if on else RULE, lw=1.2)
bx.text(-1.6, -1.25, "view is never chosen; each question gets the\nrepresentation(s) it was designed to need", fontsize=8.5, color=MUTED, va="bottom", linespacing=1.2)
fig.savefig(os.path.join(OUT, "router_savings.png"), dpi=200, facecolor="white"); plt.close(fig)
print("wrote router_savings.png", dict(lstar=lstar, cost=round(lam[lstar]["cost"], 3), acc=round(lam[lstar]["avg"], 3), all4=round(float(a4), 3)))
