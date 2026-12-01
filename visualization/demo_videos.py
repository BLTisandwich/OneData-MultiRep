"""Demo clips of the slides.

Slide 16, Limited Track real-time QA: the compositional T6_0080 demo at half speed, plus its last frame for the PDF.
  Source: limited_track/videos/test_compositional/demo_T6_0080.mp4 (made by scripts/limited_demo.sh).
Slide 23, Standard Track execution: Qwen2.5-0.5B Joint-to-Action on T8 Drag & Pull, IID success (T8_0070) next to the
  visual OOD failure (T8_0090), 3x upscaled with a label banner, plus a still for the PDF.
  Source: rollouts written by scripts/standard_run.sh, found under $DATA_ROOT/results/standard_track (or set ROLLOUTS to
  the folder that holds .../rollouts/<episode>/model_execution.mp4 of the Joint-to-Action run). Skipped when missing.
python visualization/demo_videos.py"""
import glob, os, subprocess
from PIL import Image, ImageDraw, ImageFont
from common import HERE, DATA_ROOT, LIMITED_VIDEOS, out, ffmpeg

FF = ffmpeg()
run = lambda *a: subprocess.run([FF, "-y", "-loglevel", "error", *a], check=True)

# ---- slide 16: Limited Track demo, half speed + last frame
o = out("3_limited_track"); src = os.path.join(LIMITED_VIDEOS, "test_compositional", "demo_T6_0080.mp4")
run("-i", src, "-vf", "setpts=2.0*PTS", "-r", "12", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    os.path.join(o, "demo_T6_0080_compositional_half_speed.mp4"))
run("-sseof", "-0.1", "-i", src, "-frames:v", "1", os.path.join(o, "demo_T6_0080_compositional_last_frame.png"))
print("wrote 3_limited_track/demo_T6_0080_compositional_half_speed.mp4 and _last_frame.png")

# ---- slide 23: Standard Track execution, IID success vs. visual OOD failure
root = os.environ.get("ROLLOUTS") or os.path.join(DATA_ROOT, "results", "standard_track")
def clip(eid):
    hits = sorted(glob.glob(os.path.join(root, "**", "rollouts", eid, "model_execution.mp4"), recursive=True))
    hits = [h for h in hits if "joint" in h.replace("\\", "/").lower() or os.environ.get("ROLLOUTS")] or hits
    return hits[0] if hits else None
a, b = clip("T8_0070"), clip("T8_0090")
if not (DATA_ROOT or os.environ.get("ROLLOUTS")) or not (a and b):
    print("no Standard Track rollouts for T8_0070 / T8_0090 found: skipped the execution demo (set DATA_ROOT or ROLLOUTS)")
    raise SystemExit
o = out("4_standard_track")
W, H, GAP, TOP = 576, 432, 24, 118                               # each panel: 192 x 144 upscaled 3x
MUTED, GREEN, RED = (95, 94, 90), (27, 140, 90), (200, 60, 40)
fb = ImageFont.truetype(os.path.join(HERE, "fonts", "Inter-SemiBold.ttf"), 26)
fr = ImageFont.truetype(os.path.join(HERE, "fonts", "Inter-Regular.ttf"), 19)
ban = Image.new("RGB", (2 * W + GAP, TOP), "white"); d = ImageDraw.Draw(ban)
d.text((0, 6), "Qwen2.5-0.5B (Joint-to-Action)  ·  T8 Drag & Pull  ·  model drives the robot, 96 steps", font=fr, fill=MUTED)
for k, (title, subt, col) in enumerate((("IID  —  success", "seen colors and background", GREEN),
                                        ("Visual OOD  —  failure", "unseen colors and background", RED))):
    x = k * (W + GAP); d.text((x, 44), title, font=fb, fill=col); d.text((x, 80), subt, font=fr, fill=MUTED)
bp = os.path.join(o, "_banner.png"); ban.save(bp)
dst = os.path.join(o, "demo_T8_iid_vs_visual_ood.mp4")
filt = (f"[0:v]scale={W}:{H}:flags=neighbor[a];[1:v]scale={W}:{H}:flags=neighbor,"
        f"pad={W + GAP}:{H}:{GAP}:0:white[b];[a][b]hstack=inputs=2[v];[2:v][v]vstack=inputs=2,format=yuv420p[o]")
run("-i", a, "-i", b, "-loop", "1", "-i", bp, "-filter_complex", filt, "-map", "[o]", "-r", "12", "-t", "8",
    "-c:v", "libx264", "-crf", "18", "-movflags", "+faststart", dst)
run("-ss", "5.5", "-i", dst, "-frames:v", "1", os.path.join(o, "demo_T8_iid_vs_visual_ood_still.png"))
os.remove(bp); print("wrote 4_standard_track/demo_T8_iid_vs_visual_ood.mp4 and _still.png")
