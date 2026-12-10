"""Draw plays like a printed playbook: O offense, X defense, square center,
dashed line of scrimmage, arrows for routes, T-bars for blocks."""
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from .names import name_play, roles, run_scheme, simplify

INK = "black"
FONT = {"family": "DejaVu Sans", "weight": "bold"}


def _line(ax, pts, end="arrow", lw=1.6, ls="-"):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=INK, lw=lw, ls=ls, solid_capstyle="round", zorder=2)
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    if end == "arrow":  # just the head, so a dashed line stays dashed
        L = math.hypot(x2 - x1, y2 - y1) or 1
        x1, y1 = x2 - (x2 - x1) / L * 0.9, y2 - (y2 - y1) / L * 0.9
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.35", color=INK, lw=lw), zorder=3)
    elif end == "block":  # T-bar across the end of the line
        a = math.atan2(y2 - y1, x2 - x1) + math.pi / 2
        dx, dy = 0.8 * math.cos(a), 0.8 * math.sin(a)
        ax.plot([x2 - dx, x2 + dx], [y2 - dy, y2 + dy], color=INK, lw=lw + 0.4, zorder=2)


def draw_play(ax, play, title, raw_ok=False):
    off = play["offense"]
    try:
        r = roles(off)
        is_run = play["is_run"] if "is_run" in play else run_scheme(off, r) is not None
    except (ValueError, StopIteration):  # a raw tracked play may not have a clean center/QB
        if not raw_ok:
            raise
        r, is_run = {"ol": [], "center": None, "backs": [], "qb": None}, False

    ax.set_xlim(-24, 24)
    ax.set_ylim(-9, 16)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(1.6)
    ax.axhline(0, color=INK, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.set_title(title.upper(), fontdict={**FONT, "size": 11}, pad=6)

    for x, y in play.get("defense", []):
        ax.text(x, y, "×", ha="center", va="center", fontsize=17, fontweight="bold", zorder=4)

    for i, p in enumerate(off):
        path = p.get("path")
        if path and len(path) > 1 and (is_run or i not in r["ol"]):  # pass sets aren't drawn
            carries = max(y for _, y in path) > 1 and i in r["backs"] + [r["qb"]]
            end = "block" if is_run and not carries else "arrow"
            _line(ax, simplify(path, 0.4), end)
        x, y = p["x"], p["y"]
        m = p.get("motion")
        if m and len(m) > 1:  # pre-snap motion: dashed arrow from where he lined up to the snap spot
            _line(ax, simplify(m, 0.5), "arrow", lw=1.6, ls=(0, (3, 2.5)))
            x, y = m[0]
        if i == r["center"]:
            ax.add_patch(Rectangle((x - 0.65, y - 0.65), 1.3, 1.3, fc="white", ec=INK, lw=1.8, zorder=5))
        else:
            ax.add_patch(Circle((x, y), 0.7, fc="white", ec=INK, lw=1.8, zorder=5))


def playbook_page(plays, out_path, cols=2):
    rows = math.ceil(len(plays) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 3.6 * rows))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]
    for n, (ax, play) in enumerate(zip(axes, plays), 1):
        title, _ = name_play(play)
        draw_play(ax, play, f"Play {n}: {title}")
    for ax in axes[len(plays):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def page(items, out_path, cols=2, raw_ok=False):
    """items: list of (title, play). One playbook page with a legend at the bottom."""
    rows = math.ceil(len(items) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 3.6 * rows + 0.4))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]
    for ax, (title, play) in zip(axes, items):
        draw_play(ax, play, title, raw_ok=raw_ok)
    for ax in axes[len(items):]:
        ax.axis("off")
    fig.text(0.5, 0.005, "O offense   \u25a1 center   \u00d7 defense   \u2192 route   \u22a5 block   - - \u2192 pre-snap motion",
             ha="center", va="bottom", fontsize=10, fontfamily="DejaVu Sans")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)
