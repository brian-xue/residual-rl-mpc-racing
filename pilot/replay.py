"""Draw saved laps: an animation, or one still frame. Needs the telemetry files and the track map, not the policy.

    uv run python -m pilot.replay runs/A.csv.gz runs/B.csv.gz --out runs/replay.gif
    uv run python -m pilot.replay runs/A.csv.gz runs/B.csv.gz --t0 4 --t1 9 --rate 0.5 --out runs/corner.gif
    uv run python -m pilot.replay runs/A.csv.gz runs/B.csv.gz --still 7.9 --out runs/frame.png

Laps are synchronised by simulation time. Positions are the logged ones (every 50 ms), interpolated linearly between
rows; a car that crashed stays where it hit. GIF needs nothing extra; .mp4 needs ffmpeg.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.patches import Polygon

from . import telemetry
from .drawing import draw_track

LABELS = {"slip-mpc": "SlipMPC", "slip-rl": "SlipMPC + steering residual"}
COLORS = {"slip-mpc": "#eb6834", "slip-rl": "#2a78d6"}  # fixed per controller
OTHER = ("#1baf7a", "#eda100", "#e87ba4")
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e1"
ENDED = {"completed": ("FINISHED", "#0b7a3b"), "wall_collision": ("HIT THE WALL", "#b3261e"), "spin": ("SPUN", "#b3261e"), "timeout": ("TIMEOUT", "#b3261e")}


class _Car:
    """Interpolated pose and signals of one lap, with the end-of-lap state appended."""

    def __init__(self, tel, i, used):
        d, m, end = tel.data, tel.meta, tel.meta["end"]
        c = m["controller"]
        self.name, self.meta, self.outcome = LABELS.get(c, c), m, end["outcome"]
        ck = m.get("checkpoint") or {}
        if ck.get("phase1_seed") is not None:
            self.name += f" (seed {ck['phase1_seed']})"
        self.color = COLORS.get(c, OTHER[i % len(OTHER)])
        if self.color in used:
            self.color = next(k for k in OTHER if k not in used)
        self.t = np.r_[d.t, end["t"]]
        self.x, self.y = np.r_[d.x, end["x"]], np.r_[d.y, end["y"]]
        self.yaw = np.unwrap(np.r_[d.yaw, end["yaw"]])
        self.delta, self.v, self.e_y = np.r_[d.delta, end["delta"]], np.r_[d.v, end["v"]], np.r_[d.e_y, end["e_y"]]
        self.res = np.r_[d.delta_res, d.delta_res.iloc[-1]] if "delta_res" in d else np.zeros(len(self.t))
        self.learned = m.get("checkpoint") is not None

    def at(self, t):
        return {k: float(np.interp(t, self.t, getattr(self, k))) for k in ("x", "y", "yaw", "delta", "v", "e_y", "res")}

    def body(self, p):
        w = self.meta["vehicle"]
        c, s, h, b = np.cos(p["yaw"]), np.sin(p["yaw"]), w["length"] / 2, w["width"] / 2
        q = np.array([[h, b], [h, -b], [-h, -b], [-h, b]])
        return q @ np.array([[c, s], [-s, c]]) + (p["x"], p["y"])


def load_track(meta):
    from .closedloop import Track

    return Track(meta["config"])


def render(tels, path, track=None, t0=0.0, t1=None, rate=4.0, fps=12.5, window=9.0, still=None, dpi=80):
    """``rate``: simulated seconds per second of video. ``window``: width of the follow view [m]. Returns the path."""
    path = pathlib.Path(path)
    if len({t.meta["scenario"]["track"] for t in tels}) != 1:
        raise ValueError("the laps are on different tracks")
    if path.suffix == ".mp4" and still is None and not FFMpegWriter.isAvailable():
        raise ValueError(".mp4 needs ffmpeg, which is not installed; use .gif")
    if path.suffix == ".gif":  # GIF frame times are whole 1/100 s; keep the stated playback speed exact
        fps = 100 / max(round(100 / fps), 2)
    track = track or load_track(tels[0].meta)
    cars = []
    for i, tel in enumerate(tels):
        cars.append(_Car(tel, i, {c.color for c in cars}))
    n, t_last = len(cars), max(c.t[-1] for c in cars)
    t1 = min(t1 or t_last, t_last)
    if not 0 <= t0 < t1:
        raise ValueError(f"need 0 <= t0 < t1 (the laps end at {t_last:.2f} s)")

    fig = plt.figure(figsize=(5.4 * max(n, 2), 7.6), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.75, 1], left=0.045, right=0.985, top=0.885, bottom=0.075, hspace=0.12)
    top = gs[0].subgridspec(1, n, wspace=0.03)
    low = gs[1].subgridspec(2, 2, width_ratios=[1, 2.1], wspace=0.14, hspace=0.3)
    sc = tels[0].meta["scenario"]
    mus = {t.meta["scenario"]["mu_scale"] for t in tels}
    mu = f"friction {sc['mu_scale']:g} of nominal" if len(mus) == 1 else "different friction"
    fig.text(0.045, 0.955, f"{sc['track']}, {mu}", fontsize=15, color=INK, weight="bold", va="center")
    clock = fig.text(0.985, 0.955, "", fontsize=15, color=INK, ha="right", va="center", family="monospace")

    views = []
    for i, c in enumerate(cars):
        ax = fig.add_subplot(top[i])
        draw_track(ax, track, lw_scale=2.5)
        ax.set_title(c.name, fontsize=11.5, color=INK, loc="left", pad=5)
        trail, = ax.plot([], [], color=c.color, lw=2.5, zorder=6)
        body = ax.add_patch(Polygon(np.zeros((4, 2)), fc=c.color, ec="white", lw=1.5, zorder=8))
        nose, = ax.plot([], [], color="white", lw=2.5, zorder=9)
        info = ax.text(0.025, 0.035, "", transform=ax.transAxes, va="bottom", fontsize=10.5, family="monospace", color="white",
                       bbox=dict(fc="black", alpha=0.65, lw=0, pad=5), zorder=10)
        flag = ax.text(0.5, 0.88, "", transform=ax.transAxes, ha="center", va="center", fontsize=14, weight="bold", color="white",
                       bbox=dict(fc="k", lw=0, boxstyle="round,pad=0.4"), zorder=11, visible=False)
        views.append((ax, trail, body, nose, info, flag))
    mp = fig.add_subplot(low[:, 0])
    mp.plot(np.r_[track.ref.x, track.ref.x[0]], np.r_[track.ref.y, track.ref.y[0]], color="#9a9a96", lw=2.5)
    mp.set_aspect("equal")
    mp.axis("off")
    dots = [mp.plot([], [], "o", ms=10, color=c.color, mec="white", mew=1.5, zorder=5 + i)[0] for i, c in enumerate(cars)]
    axv, axr = fig.add_subplot(low[0, 1]), fig.add_subplot(low[1, 1])
    lines, cursors = [], []
    for ax, key, k, title in ((axv, "v", 1.0, "speed [m/s]"), (axr, "res", 180 / np.pi, "learned steering correction [deg]")):
        for c in cars:
            if key == "res" and not c.learned:
                continue
            m = (c.t >= t0) & (c.t <= t1)
            ax.plot(c.t[m], k * getattr(c, key)[m], color=c.color, lw=1, alpha=0.25)
            lines.append((ax.plot([], [], color=c.color, lw=2, label=c.name)[0], c, key, k))
            if c.outcome != "completed" and t0 <= c.t[-1] <= t1:
                ax.plot(c.t[-1], k * getattr(c, key)[-1], "X", ms=8, color=c.color, mec="white", zorder=6)
        cursors.append(ax.axvline(t0, color=MUTED, lw=1))
        ax.set_xlim(t0, t1)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left", pad=3)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        ax.tick_params(length=0, labelsize=8.5, colors=MUTED)
    axv.tick_params(labelbottom=False)
    axr.set_xlabel("simulation time [s]", fontsize=9, color=MUTED, labelpad=2)
    if n > 1:
        axv.legend(loc="lower right", bbox_to_anchor=(1, 0.98), ncol=n, fontsize=8.5, frameon=False, labelcolor=INK, borderaxespad=0.1)

    def update(t):
        for c, (ax, trail, body, nose, info, flag), dot in zip(cars, views, dots):
            p, over = c.at(t), t >= c.t[-1]
            tc = min(t, c.t[-1])  # a finished car keeps its trail
            m = (c.t >= tc - 2.5) & (c.t <= tc)
            trail.set_data(np.r_[c.x[m], p["x"]], np.r_[c.y[m], p["y"]])
            b = c.body(p)
            body.set_xy(b)
            nose.set_data(*np.array([b[0] * 0.8 + b[3] * 0.2, b[1] * 0.8 + b[2] * 0.2]).T)
            bb = ax.get_window_extent()
            ax.set_xlim(p["x"] - window / 2, p["x"] + window / 2)
            ax.set_ylim(p["y"] - window / 2 * bb.height / bb.width, p["y"] + window / 2 * bb.height / bb.width)
            info.set_text(f"{p['v']:4.1f} m/s   {100 * p['e_y']:+4.0f} cm from line\nsteering {np.rad2deg(p['delta']):+5.1f} deg" + (f", learned {np.rad2deg(p['res']):+5.1f}" if c.learned else ""))
            flag.set_visible(over)
            if over:
                text, col = ENDED.get(c.outcome, (str(c.outcome).upper(), "#444444"))
                flag.set_text(f"{text}  {c.t[-1]:.2f} s")
                flag.get_bbox_patch().set_facecolor(col)
            dot.set_data([p["x"]], [p["y"]])
        for ln, c, key, k in lines:
            m = (c.t >= t0) & (c.t <= t)
            ln.set_data(c.t[m], k * getattr(c, key)[m])
        for cur in cursors:
            cur.set_xdata([t, t])
        clock.set_text(f"{t:5.2f} s" + ("" if still is not None else f"   {rate:g}x speed"))

    path.parent.mkdir(parents=True, exist_ok=True)
    if still is not None:
        update(min(max(still, t0), t1))
        fig.savefig(path, dpi=dpi)
    else:
        ts = np.append(np.arange(t0, t1, rate / fps), t1)
        ts = np.r_[ts, np.full(int(1.5 * fps), t1)]  # hold the last frame
        writer = FFMpegWriter(fps=fps, bitrate=4000) if path.suffix == ".mp4" else PillowWriter(fps=fps)
        FuncAnimation(fig, update, frames=ts, blit=False, cache_frame_data=False).save(path, writer=writer, dpi=dpi)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(prog="python -m pilot.replay", description="Draw laps saved by pilot.demo or pilot.compare --telemetry.")
    ap.add_argument("laps", nargs="+", help="telemetry files (.csv.gz, with the .json next to it), one panel each")
    ap.add_argument("--out", default="runs/replay.gif", help=".gif, or .mp4 with ffmpeg; .png with --still (default: %(default)s)")
    ap.add_argument("--t0", type=float, default=0.0, help="start [s of simulation time]")
    ap.add_argument("--t1", type=float, help="end [s] (default: end of the longest lap)")
    ap.add_argument("--rate", type=float, default=4.0, help="playback speed, 1 = real time (default: %(default)s)")
    ap.add_argument("--fps", type=float, default=12.5, help="frames per second (default: %(default)s)")
    ap.add_argument("--window", type=float, default=9.0, help="width of the follow view [m] (default: %(default)s)")
    ap.add_argument("--still", type=float, metavar="T", help="save one frame at time T instead of an animation")
    a = ap.parse_args()
    try:
        print(render([telemetry.load(p) for p in a.laps], a.out, t0=a.t0, t1=a.t1, rate=a.rate, fps=a.fps, window=a.window, still=a.still))
    except (ValueError, OSError) as err:
        sys.exit(f"error: {err}")


if __name__ == "__main__":
    main()
