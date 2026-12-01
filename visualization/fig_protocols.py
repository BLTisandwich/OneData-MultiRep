"""Concept diagrams of the four evaluation protocols (2_benchmark/protocols/).
Same grammar in every panel: episode timeline (which frames are used) -> sensor + text tokens -> LLM -> output -> metric.
The episode is drawn as 24 cells of 4 frames each (96 frames, 8 s), so the windows are to scale.
python visualization/fig_protocols.py"""
import glob, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

from common import HERE, out
OUT = out("2_benchmark/protocols")
for f in glob.glob(os.path.join(HERE, "fonts", "*.ttf")): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Inter"})
INK, MUTED, RULE, PANEL, BLUE, ORANGE = "#1F1E1C", "#5F5E5A", "#D9D7D2", "#F4F3F0", "#2A78D6", "#EB6834"
LBLUE = "#A9C9EF"; NCELL, CW, CG, X0, TY = 24, 0.25, 0.05, 0.4, 4.35        # timeline cells

def arrow(ax, a, b, color=MUTED, rad=0.0, lw=1.3, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

def cell_x(i): return X0 + i * (CW + CG)

def timeline(ax, style, note):
    """style(i) -> 'off' | 'light' | 'on' | 'future'"""
    ax.text(X0, TY + 0.55, "episode  0 → 8 s", fontsize=8.5, color=MUTED)
    for i in range(NCELL):
        s = style(i)
        fc, ec, ls = {"off": (PANEL, "none", "-"), "light": (LBLUE, "none", "-"), "on": (BLUE, "none", "-"),
                      "future": ("white", RULE, "-")}[s]
        ax.add_patch(Rectangle((cell_x(i), TY), CW, 0.36, fc=fc, ec=ec, lw=0.9, ls=ls))
    ax.text(X0, TY - 0.32, note, fontsize=9, color=INK, va="top")

def tokens(ax, n_sensor, prompt, sensor_note):
    y, s, g = 2.05, 0.34, 0.07; x = X0
    for k in range(n_sensor):
        ax.add_patch(FancyBboxPatch((x, y), s, s, boxstyle="round,pad=0,rounding_size=0.06", fc=BLUE, ec="none")); x += s + g
    xs_end = x; x += 0.22
    for k in range(5):
        ax.add_patch(FancyBboxPatch((x, y), s, s, boxstyle="round,pad=0,rounding_size=0.06", fc="white", ec=MUTED, lw=1)); x += s + g
    ax.text(X0, y - 0.18, "sensor tokens", fontsize=8.5, color=BLUE, va="top", weight="semibold")
    ax.text(X0, y - 0.5, sensor_note, fontsize=8, color=MUTED, va="top")
    ax.text(xs_end + 0.22, y - 0.18, "text tokens", fontsize=8.5, color=MUTED, va="top", weight="semibold")
    ax.text(X0, 1.05, prompt, fontsize=9, color=INK, va="top", style="italic", wrap=True)
    return x - g                                                # right end of the token strip

def llm(ax, sub):
    ax.add_patch(FancyBboxPatch((8.0, 1.75), 1.5, 3.1, boxstyle="round,pad=0,rounding_size=0.18", fc=INK, ec="none"))
    ax.text(8.75, 3.42, "LLM", fontsize=14, color="white", ha="center", va="center", weight="semibold")
    ax.text(8.75, 2.98, sub, fontsize=8, color="#BFBDB8", ha="center", va="center")

def answer_bubble(ax, text, label):
    ax.add_patch(FancyBboxPatch((10.35, 2.95), 2.6, 0.95, boxstyle="round,pad=0,rounding_size=0.3", fc=PANEL, ec="none"))
    ax.text(11.65, 3.42, text, fontsize=13, color=INK, ha="center", va="center", weight="semibold")
    ax.text(10.35, 2.72, label, fontsize=8.5, color=MUTED, va="top")
    arrow(ax, (9.55, 3.42), (10.3, 3.42), INK)

def frame(ax, title, track, metric, detail=""):
    ax.set_xlim(0, 14); ax.set_ylim(0, 6.4); ax.axis("off")
    ax.text(X0, 5.85, title, fontsize=15, color=INK, weight="semibold", va="center")
    ax.text(13.6, 5.85, track, fontsize=9.5, color=MUTED, ha="right", va="center")
    ax.plot([X0, 13.6], [5.45, 5.45], color=RULE, lw=1)
    ax.text(10.35, 1.4, "metric", fontsize=8.5, color=MUTED, va="top")
    ax.text(10.35, 1.07, metric, fontsize=10.5, color=INK, va="top", weight="semibold")
    ax.text(10.35, 0.62, detail, fontsize=8, color=MUTED, va="top")

def feed(ax, x_tok_end, i0, i1):
    """arrows: used cells -> sensor tokens, token strip -> LLM"""
    arrow(ax, (1.2, 3.62), (1.2, 2.5), MUTED)
    ax.text(1.35, 3.06, "encoders", fontsize=8.5, color=MUTED, va="center")
    arrow(ax, (x_tok_end + 0.12, 2.22), (7.95, 2.22), INK)

def panel_frame_qa(ax):
    frame(ax, "Frame QA", "Limited Track", "accuracy", "6 question types, answer-balanced")
    now = 12
    timeline(ax, lambda i: "on" if i == now else ("light" if now - 3 <= i < now else "off"),
             "one moment  (proprio: the 1 s before it)")
    x = tokens(ax, 6, "“What color is the object the robot must handle?”", "per representation, this frame")
    feed(ax, x, now - 3, now); llm(ax, "frozen"); answer_bubble(ax, "blue", "short answer, generated")

def panel_episode_qa(ax):
    frame(ax, "Episode QA", "Standard Track", "macro accuracy", "averaged over encoder categories")
    timeline(ax, lambda i: "on", "the whole episode")
    x = tokens(ax, 9, "“Does the end-effector finish higher than it starts?”", "16 per branch, whole episode")
    feed(ax, x, 0, NCELL - 1); llm(ax, "LoRA"); answer_bubble(ax, "yes", "short answer, generated")

def ee_output(ax):
    ax.add_patch(FancyBboxPatch((10.35, 2.6), 2.6, 1.65, boxstyle="round,pad=0,rounding_size=0.3", fc=PANEL, ec="none"))
    o = (10.95, 3.0)                                            # small xyz glyph
    for d in ((0.55, 0), (0, 0.55), (-0.32, -0.22)): ax.plot([o[0], o[0] + d[0]], [o[1], o[1] + d[1]], color=RULE, lw=1.2)
    arrow(ax, o, (o[0] + 0.42, o[1] + 0.82), ORANGE, lw=2)
    ax.text(11.65, 3.75, "Δx  Δy  Δz", fontsize=11, color=INK, weight="semibold")
    ax.text(11.65, 3.3, "+ gripper", fontsize=10, color=INK)
    ax.text(10.35, 2.38, "action head, not text", fontsize=8.5, color=MUTED, va="top")
    arrow(ax, (9.55, 3.42), (10.3, 3.42), INK)

def panel_ee(ax):
    frame(ax, "EE Action", "Standard Track", "target error (cm)", "end-effector position, every step")
    now = 15
    timeline(ax, lambda i: "on" if i == now else ("light" if now - 3 <= i < now else "off"),
             "now + the 15 frames before it  (offline, every step)")
    ax.text(cell_x(now) + CW / 2, TY + 0.55, "now", fontsize=8.5, color=BLUE, ha="center", weight="semibold")
    x = tokens(ax, 5, "“Predict the next end-effector XYZ delta … Instruction: …”", "1 per branch")
    feed(ax, x, now - 3, now); llm(ax, "LoRA"); ee_output(ax)

def panel_exec(ax):
    frame(ax, "Execution", "Standard Track", "success rate", "209 scenarios, simulator-assisted")
    now = 10
    timeline(ax, lambda i: "on" if i == now else ("light" if now - 3 <= i < now else ("future" if i > now else "off")),
             "frames rendered live from the robot's own moves")
    x = tokens(ax, 5, "same model and prompt as EE Action", "1 per branch")
    feed(ax, x, now - 3, now); llm(ax, "LoRA")
    ax.add_patch(FancyBboxPatch((10.35, 2.95), 2.6, 0.95, boxstyle="round,pad=0,rounding_size=0.3", fc=PANEL, ec="none"))
    ax.text(11.65, 3.42, "simulator", fontsize=12, color=INK, ha="center", va="center", weight="semibold")
    ax.text(10.35, 2.72, "move, re-render, repeat × 96", fontsize=8.5, color=MUTED, va="top")
    arrow(ax, (9.55, 3.42), (10.3, 3.42), INK)
    arrow(ax, (11.65, 3.95), (cell_x(now + 1) + CW / 2, TY + 0.42), ORANGE, rad=0.2, lw=1.6)
    ax.text(12.6, 4.6, "next frame", fontsize=8.5, color=ORANGE, ha="center")

PANELS = [("frame_qa", panel_frame_qa), ("episode_qa", panel_episode_qa), ("ee_action", panel_ee), ("execution", panel_exec)]
for name, fn in PANELS:
    fig = plt.figure(figsize=(7, 3.2)); ax = fig.add_axes([0, 0, 1, 1]); fn(ax)
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=220, facecolor="white"); plt.close(fig)
fig = plt.figure(figsize=(14, 6.6))
for k, (name, fn) in enumerate(PANELS):
    ax = fig.add_axes([0.005 + (k % 2) * 0.5, 0.505 - (k // 2) * 0.5, 0.49, 0.485]); fn(ax)
fig.add_artist(plt.Line2D([0.5, 0.5], [0.04, 0.96], color=RULE, lw=1)); fig.add_artist(plt.Line2D([0.03, 0.97], [0.5, 0.5], color=RULE, lw=1))
fig.savefig(os.path.join(out("2_benchmark"), "protocols_overview.png"), dpi=200, facecolor="white"); plt.close(fig)
print("wrote", sorted(os.listdir(OUT)), "+ protocols_overview.png")
