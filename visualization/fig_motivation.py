"""Generic motivation figures (no project data): a procedural mug shown as multi-view images, a point cloud and a mesh;
and two mugs with identical geometry but different appearance (obvious in images, invisible in an xyz point cloud).
python visualization/fig_motivation.py"""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

from common import out
OUT = out("1_motivation")
INK, MUTED, FAINT, BLUE, ORANGE = "#1F1E1C", "#5F5E5A", "#9A9893", "#2A78D6", "#EB6834"
import glob
from matplotlib import font_manager as _fm
for _f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "*.ttf")): _fm.fontManager.addfont(_f)
plt.rcParams.update({"font.family": "Inter"})

def grid_quads(P):                                    # P: (n, m, 3) grid -> quads (k, 4, 3) and their (i, j) index
    n, m = P.shape[:2]
    q = [[P[i, j], P[(i + 1) % n, j], P[(i + 1) % n, j + 1], P[i, j + 1]] for i in range(n) for j in range(m - 1)]
    idx = [(i, j) for i in range(n) for j in range(m - 1)]
    return np.array(q), idx

def mug(nt=56, nz=14, band=None, relief=None):
    """Quads + per-quad part label. band=(z0, z1): quads of the outer wall inside this height range are 'band'.
    relief(theta, z) -> radial displacement of the outer wall (embossed pattern)."""
    quads, part = [], []
    t = np.linspace(0, 2 * np.pi, nt, endpoint=False); z = np.linspace(0, 2.0, nz)
    rad = 1.0 + (relief(*np.meshgrid(t, z, indexing="ij")) if relief else 0.0)
    O = np.dstack([(rad * np.cos(t)[:, None]) * np.ones((1, nz)), (rad * np.sin(t)[:, None]) * np.ones((1, nz)), z[None].repeat(nt, 0)])
    q, idx = grid_quads(O); quads += list(q)
    part += ["band" if band and band[0] <= (z[j] + z[j + 1]) / 2 <= band[1] else "body" for _, j in idx]
    I = O.copy(); I[..., :2] *= 0.9; I[..., 2] = np.clip(I[..., 2], 0.12, None)
    q, _ = grid_quads(I[:, ::-1]); quads += list(q); part += ["inner"] * len(q)
    rim = np.stack([O[:, -1], I[:, -1]], 1); q, _ = grid_quads(rim); quads += list(q); part += ["body"] * len(q)
    for zz, r in ((0.0, 1.0), (0.12, 0.9)):           # bottom outside, bottom inside
        ring = np.stack([np.stack([r * np.cos(t), r * np.sin(t), np.full(nt, zz)], -1), np.zeros((nt, 3)) + [0, 0, zz]], 1)
        q, _ = grid_quads(ring); quads += list(q); part += ["body" if zz == 0 else "inner"] * len(q)
    ph = np.linspace(-np.pi / 2, np.pi / 2, 18); ps = np.linspace(0, 2 * np.pi, 12)
    c = np.array([1.0, 0, 1.0]); R, r = 0.55, 0.11
    H = np.array([[c + R * np.array([np.cos(a), 0, np.sin(a)]) + r * (np.cos(b) * np.array([np.cos(a), 0, np.sin(a)]) + np.sin(b) * np.array([0, 1, 0]))
                   for a in ph] for b in ps])          # (ps, ph, 3): ring around the tube x along the tube
    q, _ = grid_quads(H); quads += list(q); part += ["body"] * len(q)
    return np.array(quads), part

def shade(quads, colors, view_dir):
    n = np.cross(quads[:, 1] - quads[:, 0], quads[:, 3] - quads[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    light = np.array([0.4, -0.6, 0.8]); light /= np.linalg.norm(light)
    lam = np.abs(n @ light)
    return [tuple(np.clip(np.array(matplotlib.colors.to_rgb(c)) * (0.42 + 0.58 * l), 0, 1)) for c, l in zip(colors, lam)]

def sample_points(quads, n=2200, seed=0):
    rng = np.random.default_rng(seed)
    tri = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    k = rng.choice(len(tri), n, p=area / area.sum()); u, v = rng.random(n), rng.random(n); s = u + v > 1
    u[s], v[s] = 1 - u[s], 1 - v[s]
    T = tri[k]; return T[:, 0] + u[:, None] * (T[:, 1] - T[:, 0]) + v[:, None] * (T[:, 2] - T[:, 0])

def setup(ax, azim, elev=22):
    ax.view_init(elev=elev, azim=azim); ax.set_box_aspect((1, 1, 0.85)); ax.set_axis_off()
    ax.set_xlim(-1.2, 1.7); ax.set_ylim(-1.45, 1.45); ax.set_zlim(-0.1, 2.2)

def render(ax, quads, part, palette, azim):
    setup(ax, azim)
    fc = shade(quads, [palette[p] for p in part], None)
    pc = Poly3DCollection(quads, facecolors=fc, edgecolors=fc, linewidths=0.35)   # same-color edges hide the seams
    ax.add_collection3d(pc)

def cloud(ax, pts, azim, color=INK):
    setup(ax, azim); ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1.2, c=color, depthshade=True, linewidths=0)

def wire(ax, quads, azim):
    setup(ax, azim)
    edges = np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]]])
    ax.add_collection3d(Line3DCollection(edges, colors=MUTED, linewidths=0.35))

# ---- figure 1: one object, three representations
q_hi, part_hi = mug(); q_lo, _ = mug(nt=24, nz=6)
pal = {"body": BLUE, "band": BLUE, "inner": "#9DC0EA"}
fig = plt.figure(figsize=(12, 3.3))
for k, az in enumerate((-60, 30, 150)):
    ax = fig.add_subplot(1, 5, k + 1, projection="3d"); render(ax, q_hi, part_hi, pal, az)
ax = fig.add_subplot(1, 5, 4, projection="3d"); cloud(ax, sample_points(q_hi), -60)
ax = fig.add_subplot(1, 5, 5, projection="3d"); wire(ax, q_lo, -60)
for x, lab, sub in ((0.30, "Multi-view images", "appearance: color, texture, print"), (0.70, "Point cloud", "metric 3D positions"),
                    (0.895, "Mesh", "surfaces and connectivity")):
    fig.text(x, 0.94, lab, ha="center", fontsize=12, color=INK, weight="semibold"); fig.text(x, 0.87, sub, ha="center", fontsize=9, color=MUTED)
fig.subplots_adjust(left=0, right=1, bottom=0, top=0.86, wspace=-0.05)
fig.savefig(os.path.join(OUT, "one_object_three_representations.png"), dpi=220, facecolor="white"); plt.close(fig)

# ---- figure 2: same mug, one with shallow embossed text (geometry, so it IS in the point cloud, but hard to see there)
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager
TH0, TH1, Z0, Z1, DEPTH = np.deg2rad(-108), np.deg2rad(-32), 0.62, 1.38, 0.05   # text patch facing azimuth -70 deg
txt = Image.new("L", (380, 150), 0); dr = ImageDraw.Draw(txt)
font = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), 128)
bx = dr.textbbox((0, 0), "LLM", font=font); dr.text(((380 - bx[2] - bx[0]) / 2, (150 - bx[3] - bx[1]) / 2), "LLM", fill=255, font=font)
MASK = np.asarray(txt) > 127
def emboss(T, Z):
    T = np.where(T > np.pi, T - 2 * np.pi, T)               # theta in (-pi, pi]
    u = (T - TH0) / (TH1 - TH0); v = (Z1 - Z) / (Z1 - Z0)    # text left -> right = increasing theta; top = high z
    inside = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    px = np.clip((u * MASK.shape[1]).astype(int), 0, MASK.shape[1] - 1); py = np.clip((v * MASK.shape[0]).astype(int), 0, MASK.shape[0] - 1)
    return np.where(inside & MASK[py, px], DEPTH, 0.0)
qa, pa = mug(nt=360, nz=90); qb, pb = mug(nt=360, nz=90, relief=emboss)
pal = {"body": "#E4E2DC", "band": "#E4E2DC", "inner": "#F1F0EC"}
fig = plt.figure(figsize=(8.2, 5.4))
for row, (q, p, name) in enumerate(((qa, pa, "Mug A"), (qb, pb, "Mug B"))):
    for col, az in enumerate((-70, -38)):
        ax = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d"); render(ax, q, p, pal, az)
    ax = fig.add_subplot(2, 3, row * 3 + 3, projection="3d"); cloud(ax, sample_points(q, n=3000, seed=1), -70)
    fig.text(0.01, 0.73 - row * 0.46, name, fontsize=11, color=INK, weight="semibold")
    fig.text(0.01, 0.69 - row * 0.46, ("plain", "embossed text,\n5% of radius")[row], fontsize=8.5, color=MUTED, va="top")
fig.text(0.37, 0.955, "Multi-view images: the text is obvious", ha="center", fontsize=11.5, color=INK, weight="semibold")
fig.text(0.83, 0.985, "Point cloud (xyz):\nthere, but hard to see", ha="center", va="top", fontsize=11.5, color=INK, weight="semibold", linespacing=1.15)
fig.add_artist(plt.Line2D([0.665, 0.665], [0.06, 0.92], color="#D9D7D2", lw=1))
fig.subplots_adjust(left=0.08, right=1, bottom=0.02, top=0.92, wspace=-0.25, hspace=0.02)
fig.savefig(os.path.join(OUT, "same_shape_hidden_detail.png"), dpi=220, facecolor="white"); plt.close(fig)
print("wrote", sorted(os.listdir(OUT)))
