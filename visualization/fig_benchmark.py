"""Benchmark slides (7-9): task grid (8 tasks), available representations of one raw episode, the three test splits.
python visualization/fig_benchmark.py      (raw episodes T1_0000 and T7_0001 are read from $DATA_ROOT/raw when present)"""
import glob, json, os, subprocess, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image
from scipy.io import wavfile

from common import HERE, out, raw_episode, ffmpeg, LIMITED_VIDEOS
OUT = out("2_benchmark")
EP = raw_episode("Lee", "T1_0000")          # slide 8
T7 = raw_episode("Lazizbek", "T7_0001")     # slide 7: the train-only task has no demo video
for f in glob.glob(os.path.join(HERE, "fonts", "*.ttf")): fm.fontManager.addfont(f)
INK, MUTED, RULE, PANEL, BLUE, ORANGE = "#1F1E1C", "#5F5E5A", "#D9D7D2", "#F4F3F0", "#2A78D6", "#EB6834"
plt.rcParams.update({"font.family": "Inter", "font.size": 9, "axes.edgecolor": RULE, "xtick.color": MUTED, "ytick.color": MUTED})

def title(ax, t, sub=None):
    ax.set_title(t, fontsize=11, color=INK, weight="semibold", loc="left", pad=19 if sub else 6)
    if sub: ax.annotate(sub, (0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", fontsize=8.5, color=MUTED, va="bottom")
def panel(a):                                                  # white sky / background -> panel gray, so the frame edge is visible
    a = np.array(a, copy=True); a[a.min(-1) >= 250] = (244, 243, 240); return a


# ------------------------------------------------------------- 1. available representations (one raw episode, one moment)
if EP:
    K = 40                                                         # frame index (lift phase)
    mv = np.load(os.path.join(EP, "multiview_rgb_depth_seg_flow.npz")); pc = np.load(os.path.join(EP, "pointcloud_world.npz"))
    st = np.load(os.path.join(EP, "robot_object_state.npz")); tac = np.load(os.path.join(EP, "tactile_proxy.npz"))["pressure_2pads_PROXY"]
    fig = plt.figure(figsize=(13.5, 8.6))
    gs = fig.add_gridspec(3, 4, hspace=0.42, wspace=0.16, left=0.035, right=0.99, top=0.95, bottom=0.06)
    for c, cam in enumerate(("front", "overhead", "side")):
        ax = fig.add_subplot(gs[0, c]); ax.imshow(panel(mv[f"{cam}_rgb"][K])); ax.axis("off"); title(ax, f"RGB · {cam}")
    ax = fig.add_subplot(gs[0, 3]); d = mv["front_depth_mm"][K].astype(float) / 1000
    ax.imshow(np.where(d > 2.9, np.nan, d), cmap="Blues_r"); ax.axis("off"); title(ax, "Depth")
    ax = fig.add_subplot(gs[1, 0]); seg = mv["front_segmentation_int32"][K]; body = np.where(seg < 0, -1, seg & ((1 << 24) - 1))
    cmap = {-1: (0.957, 0.953, 0.941), 0: (0.93, 0.92, 0.9), 1: (0.62, 0.62, 0.6), 2: matplotlib.colors.to_rgb(BLUE), 3: matplotlib.colors.to_rgb("#1BAF7A")}
    ax.imshow(np.array([[cmap.get(int(b), (0.4, 0.4, 0.4)) for b in row] for row in body])); ax.axis("off"); title(ax, "Instance segmentation")
    ax = fig.add_subplot(gs[1, 1]); fl = mv["front_optical_flow_rgb_estimated_px"][K].astype(float)
    mag, ang = np.hypot(fl[..., 0], fl[..., 1]), np.arctan2(fl[..., 1], fl[..., 0])
    hsv = np.dstack([(ang + np.pi) / (2 * np.pi), np.clip(mag / max(mag.max(), 1e-6), 0, 1), np.ones_like(mag)])
    ax.imshow(matplotlib.colors.hsv_to_rgb(hsv)); ax.axis("off"); title(ax, "Optical flow")
    ax = fig.add_subplot(gs[1, 2], projection="3d"); P = np.concatenate([pc[f"{c}_world_xyz_m"][K] for c in ("front", "overhead", "side")])
    up = P[:, 2] > 0.004; c0 = np.median(P[up, :2], 0)               # center on the robot + objects
    near = np.all(np.abs(P[:, :2] - c0) < 0.6, 1)
    ax.scatter(*P[near & ~up].T, s=3, c=RULE, depthshade=False)
    ax.scatter(*P[near & up].T, s=9, c=P[near & up, 2], cmap="Blues", vmin=-0.15, vmax=0.45, depthshade=False)
    ax.set_axis_off(); ax.view_init(24, -60); ax.set_box_aspect((1, 1, 0.6))
    ax.set_title("Point cloud (world xyz)", fontsize=11, color=INK, weight="semibold", loc="left")
    ax.text2D(0, 0.02, "3 cameras × 256 points", transform=ax.transAxes, fontsize=8, color=MUTED)
    ax = fig.add_subplot(gs[1, 3]); t = np.arange(tac.shape[0]) / 12
    ax.imshow(np.hstack([tac[K, 0], np.full((16, 2), np.nan), tac[K, 1]]), cmap="Oranges", vmin=0, vmax=max(float(tac.max()), 1e-3))
    ax.axis("off"); title(ax, "Tactile (2 finger pads)", "proxy")
    def logmel(x, sr):
        from scipy.signal import stft
        f, tt, Z = stft(x, sr, nperseg=400, noverlap=240); return f, tt, 20 * np.log10(np.abs(Z) + 1e-6)
    ax = fig.add_subplot(gs[2, 0]); sr, x = wavfile.read(os.path.join(EP, "spoken_instruction.wav")); x = x.astype(float) / 32768
    f, tt, S = logmel(x, sr); ax.pcolormesh(tt, f / 1000, S, cmap="magma", shading="auto", vmin=S.max() - 70)
    ax.set_ylim(0, 6); ax.set_xlabel("s", fontsize=8); ax.set_ylabel("kHz", fontsize=8); ax.tick_params(labelsize=7)
    title(ax, "Speech (instruction)")
    task = json.load(open(os.path.join(EP, "task.json"))); ax.text(0, -0.42, f"“{task['instruction']}”", transform=ax.transAxes, fontsize=7.5, color=MUTED)
    ax = fig.add_subplot(gs[2, 1]); sr2, y = wavfile.read(os.path.join(EP, "impact_audio_SYNTHETIC.wav")); y = y.astype(float) / 32768
    ax.plot(np.arange(len(y)) / sr2, y, color=INK, lw=0.4); ax.axvline(K / 12, color=ORANGE, lw=1); ax.set_xlabel("s", fontsize=8)
    ax.tick_params(labelsize=7); ax.set_yticks([]); title(ax, "Impact audio", "proxy")
    ax = fig.add_subplot(gs[2, 2]); ee = st["ee_position_world_m"]; tt = np.arange(len(ee)) / 12
    for i, (lb, c) in enumerate(zip("xyz", (BLUE, ORANGE, "#1BAF7A"))): ax.plot(tt, ee[:, i], color=c, lw=1.2, label=f"EE {lb}")
    ax.plot(tt, st["finger_position_m"].mean(1) * 5, color=MUTED, lw=1, ls="--", label="gripper x5"); ax.axvline(K / 12, color=INK, lw=0.8)
    ax.legend(fontsize=6.5, ncol=2, frameon=False, loc="upper right"); ax.tick_params(labelsize=7); ax.set_xlabel("s", fontsize=8)
    title(ax, "Proprioception")
    ax = fig.add_subplot(gs[2, 3]); q = st["joint_position_rad"]
    for j in range(q.shape[1]): ax.plot(tt, q[:, j], lw=0.9, color=plt.cm.Greys(0.35 + 0.08 * j))
    ax.axvline(K / 12, color=INK, lw=0.8); ax.tick_params(labelsize=7); ax.set_xlabel("s", fontsize=8); title(ax, "Joint angles (7)")
    fig.savefig(os.path.join(OUT, "available_representations.png"), dpi=200, facecolor="white"); plt.close(fig)

    print("wrote available_representations.png")
else:
    print("no $DATA_ROOT/raw/Lee/episodes/T1_0000: skipped available_representations.png")

# ------------------------------------------------------------- 2. three test splits, same task (T1), before the robot moves
FF = ffmpeg(); V = LIMITED_VIDEOS
cases = [("test_iid", "demo_T1_0070.mp4", "IID", "same distribution as training"),
         ("test_compositional", "demo_T1_0080.mp4", "Compositional", "goal moved to an unseen side"),
         ("test_visual_ood", "demo_T1_0090.mp4", "Visual OOD", "unseen colors and background")]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, (sp, fn, name, sub) in zip(axs, cases):
    tmp = os.path.join(OUT, "_s.png")
    subprocess.run([FF, "-y", "-loglevel", "error", "-ss", "0.5", "-i", os.path.join(V, sp, fn), "-frames:v", "1", tmp], check=True)
    im = Image.open(tmp).convert("RGB"); W0, H0 = im.size; os.remove(tmp)
    a = np.asarray(im.crop((int(0.05 * W0), int(0.17 * H0), int(0.33 * W0), int(0.55 * H0)))).copy()
    a[a.min(-1) >= 250] = (244, 243, 240)
    ax.imshow(a); ax.axis("off"); title(ax, name, sub)
fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.82, wspace=0.04); fig.savefig(os.path.join(OUT, "test_splits_T1.png"), dpi=200, facecolor="white"); plt.close(fig)
print("wrote test_splits_T1.png")

# ------------------------------------------------------------- 3. task grid: front camera at t = 4.0 s (IID demo videos; T7 from a raw episode)
names = {"T1": "Pick & Place", "T2": "Push & Slide", "T3": "Stack", "T4": "Place in Container", "T5": "Press Button",
         "T6": "Tap & Knock", "T7": "Select & Sort", "T8": "Drag & Pull"}
td = os.path.join(OUT, "tasks"); os.makedirs(td, exist_ok=True); tiles = []
for v in sorted(glob.glob(os.path.join(V, "test_iid", "*.mp4"))):
    tmp = os.path.join(OUT, "_f.png")
    subprocess.run([FF, "-y", "-loglevel", "error", "-ss", "4.0", "-i", v, "-frames:v", "1", tmp], check=True)
    im = Image.open(tmp).convert("RGB"); W0, H0 = im.size; os.remove(tmp)
    a = np.asarray(im.crop((int(0.05 * W0), int(0.17 * H0), int(0.33 * W0), int(0.55 * H0)))).copy()
    a[a.min(-1) >= 250] = (244, 243, 240)              # white render background -> panel gray
    tiles.append((os.path.basename(v)[5:7], Image.fromarray(a)))
if T7:                                                 # raw front camera, same crop and size as the demo tiles
    a = np.load(os.path.join(T7, "multiview_rgb_depth_seg_flow.npz"))["front_rgb"][48]
    tiles.append(("T7", Image.fromarray(panel(a)).crop((16, 12, 146, 111.5)).resize(tiles[0][1].size, Image.BICUBIC)))
else:
    print("no $DATA_ROOT/raw/Lazizbek/episodes/T7_0001: task grid without T7")
for tid, im in tiles: im.save(os.path.join(td, f"{tid}_{names[tid].lower().replace(' & ', '_').replace(' ', '_')}.png"))
FW, FH = 10, 4.9; gw, padx, labh, gapy = 0.235, 0.02, 0.075, 0.03
th, tw = tiles[0][1].height, tiles[0][1].width; gh = gw * (th / tw) * (FW / FH)   # keep the camera aspect ratio
fig = plt.figure(figsize=(FW, FH))
ORDER = [t for t in ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"] if t in dict(tiles)]
for k, tid in enumerate(ORDER):
    r, c = k // 4, k % 4; x0 = 0.01 + (0 if r == 0 or len(ORDER) == 8 else (gw + padx) / 2)
    x = x0 + c * (gw + padx); y = 1 - gh - r * (gh + labh + gapy) - 0.01
    ax = fig.add_axes([x, y, gw, gh]); ax.axis("off")
    ax.imshow(dict(tiles)[tid], aspect="auto", extent=(0, 1, 0, 1)); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.text(x, y - 0.012, tid, fontsize=10.5, color=BLUE, weight="semibold", va="top")
    fig.text(x + 0.032, y - 0.012, names[tid], fontsize=12, color=INK, weight="semibold", va="top")
    if tid == "T7": fig.text(x + gw, y - 0.016, "train only", fontsize=9, color=MUTED, ha="right", va="top")
fig.savefig(os.path.join(OUT, "tasks_front_camera.png"), dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("wrote tasks_front_camera.png")
