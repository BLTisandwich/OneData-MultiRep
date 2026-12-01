"""Shared paths and style for the presentation figures (imported by every script in this folder).

Inputs: result files committed in this repository; raw episodes and Standard Track rollouts from DATA_ROOT where a
figure needs them. Outputs: visualization/figures/<section>/ (override with FIG_OUT).
"""
import glob, os, shutil
import matplotlib; matplotlib.use("Agg")
from matplotlib import font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))                  # fonts/ lives here
REPO = os.path.dirname(HERE)
FIG = os.environ.get("FIG_OUT", os.path.join(HERE, "figures"))
DATA_ROOT = os.environ.get("DATA_ROOT", "")
LIMITED_RESULTS = os.path.join(REPO, "limited_track", "results")
LIMITED_VIDEOS = os.path.join(REPO, "limited_track", "videos")
STANDARD_RESULTS = os.path.join(REPO, "standard_track", "results")
for _f in glob.glob(os.path.join(HERE, "fonts", "*.ttf")): fm.fontManager.addfont(_f)


def out(section):
    d = os.path.join(FIG, section); os.makedirs(d, exist_ok=True); return d


def raw_episode(owner, eid):
    """A raw OmniBench episode folder under DATA_ROOT, or None when it is not there."""
    p = os.path.join(DATA_ROOT, "raw", owner, "episodes", eid)
    return p if DATA_ROOT and os.path.isdir(p) else None


def ffmpeg():
    exe = os.environ.get("FFMPEG_BINARY")
    if exe: return exe
    try:
        import imageio_ffmpeg; return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
        if not exe: raise SystemExit("ffmpeg not found: pip install imageio-ffmpeg, or set FFMPEG_BINARY")
        return exe
