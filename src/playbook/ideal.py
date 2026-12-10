"""Move a tracked play onto clean "textbook" spots, the way a coach would draw it.

Tracked positions are messy (linemen bunched, a receiver at 11.3 yd instead of a clean split).
Here every player gets the standard spot for his role, and his route / block / motion keeps its
real shape, shifted to start from that spot.

Spots (yards; ball at x=0, line of scrimmage y=0, offense below):
  linemen     y=-1, 1.6 apart: -3.2 -1.6 [C 0] 1.6 3.2. A lineman the tracker lost is filled in.
  QB          under center y=-2, pistol y=-4, shotgun y=-5
  backs       shotgun: beside the QB (x=+-1.6, y=-5); pistol: y=-7 behind him;
              under center: tailback y=-7, fullback y=-4.5 (straight behind, or offset 1.6)
  receivers   tight end 4.8 (on the line) or wing 6 (a step back); slots 9 and 13; wide 18
  defense     where they really stood, pushed apart so the X's don't overlap
"""
import copy
import math

from .names import formation, roles, run_scheme, simplify

OL_GAP = 1.6
WIDE = 18
SLOTS = {1: [10], 2: [9, 13], 3: [8, 11, 14]}


def _shift(path, dx, dy, tol=0.5):
    if not path:
        return None
    return [(round(x + dx, 2), round(y + dy, 2)) for x, y in simplify(path, tol)]


def _ol_spots(off, r):
    """Center at 0, the rest by side outward. Returns {index: x} and missing slots."""
    c = r["center"]
    cx = off[c]["x"]
    left = sorted((i for i in r["ol"] if i != c and off[i]["x"] < cx), key=lambda i: -off[i]["x"])
    right = sorted((i for i in r["ol"] if i != c and off[i]["x"] >= cx), key=lambda i: off[i]["x"])
    # a lineman the tracker put on the wrong side of the center: rebalance to 2 + 2
    while len(left) > 2 and len(right) < 2:
        right.insert(0, left.pop(0))
    while len(right) > 2 and len(left) < 2:
        left.insert(0, right.pop(0))
    spots = {c: 0.0}
    spots.update({i: -OL_GAP * (k + 1) for k, i in enumerate(left)})
    spots.update({i: OL_GAP * (k + 1) for k, i in enumerate(right)})
    missing = [-OL_GAP * (k + 1) for k in range(len(left), 2)] + [OL_GAP * (k + 1) for k in range(len(right), 2)]
    return spots, missing


def _receiver_spots(off, rec):
    spots = {}
    for sgn in (1, -1):
        side = sorted((i for i in rec if off[i]["x"] * sgn > 0), key=lambda i: abs(off[i]["x"]))
        tight = [i for i in side if abs(off[i]["x"]) < 6]
        wide = [i for i in side if abs(off[i]["x"]) >= 14]
        mid = [i for i in side if i not in tight and i not in wide]
        if not wide and mid and abs(off[mid[-1]]["x"]) >= 11:  # outermost at 11-14 still counts as wide
            wide = [mid.pop()]
        for k, i in enumerate(tight):
            on_line = off[i]["y"] > -1.7
            spots[i] = (sgn * (4.8 if on_line and k == 0 else 5.5 + 1.2 * k), -1 if on_line and k == 0 else -1.8)
        slots = SLOTS.get(len(mid), [9 + 2.5 * k for k in range(len(mid))])
        for x, i in zip(slots, mid):
            spots[i] = (sgn * x, -1 if off[i]["y"] > -1.7 else -1.8)
        for k, i in enumerate(sorted(wide, key=lambda i: -abs(off[i]["x"]))):
            spots[i] = (sgn * (WIDE - 3 * k), -1 if off[i]["y"] > -1.7 else -1.8)
    return spots


def _back_spots(off, r):
    qb = r["qb"]
    depth = -off[qb]["y"]
    backs = sorted(r["backs"], key=lambda i: off[i]["y"])  # deepest first
    side = lambda i: 1 if off[i]["x"] >= 0 else -1
    spots = {}
    if depth >= 3.5:
        pistol = any(abs(off[i]["x"]) < 1.2 and off[i]["y"] < off[qb]["y"] for i in backs)
        spots[qb] = (0, -4 if pistol else -5)
        for k, i in enumerate(backs):
            if pistol and abs(off[i]["x"]) < 1.2:
                spots[i] = (0, -7)
            else:
                spots[i] = (side(i) * OL_GAP * (1 + k), -5)
    else:
        spots[qb] = (0, -2)
        for k, i in enumerate(backs):
            straight = abs(off[i]["x"]) < 1.2
            if k == 0:   # tailback
                spots[i] = (0 if straight or len(backs) > 1 else side(i) * 1.8, -7 if len(backs) > 1 or straight else -5)
            else:        # fullback
                spots[i] = (0 if straight else side(i) * OL_GAP, -4.5)
        if len(backs) == 2 and all(abs(off[i]["x"]) >= 1.2 for i in backs) and side(backs[0]) != side(backs[1]):
            for i in backs:  # split backs
                spots[i] = (side(i) * 1.8, -5)
    return spots


def _spread_defense(defense, min_gap=1.8):
    pts = [[max(-23, min(23, x)), min(15, 1.0 if y < 2 else y)] for x, y in defense]
    for _ in range(50):
        moved = False
        for a in range(len(pts)):
            for b in range(a + 1, len(pts)):
                dx, dy = pts[b][0] - pts[a][0], pts[b][1] - pts[a][1]
                d = math.hypot(dx, dy)
                if d < min_gap:
                    push = (min_gap - d) / 2 + 0.01
                    ux, uy = (dx / d, dy / d) if d > 1e-6 else (1, 0)
                    if abs(pts[a][1] - 1) < 0.01 and abs(pts[b][1] - 1) < 0.01:
                        uy, ux = 0, (1 if dx >= 0 else -1)  # linemen slide along the line
                    pts[a][0] -= ux * push
                    pts[a][1] -= uy * push
                    pts[b][0] += ux * push
                    pts[b][1] += uy * push
                    moved = True
        if not moved:
            break
    return [(round(x, 2), round(y, 2)) for x, y in pts]


def idealize(play, tidy=True, premotion=True, is_run=None):
    off = copy.deepcopy(play["offense"])
    for p in off:  # a motion player belongs where he LINED UP: coaches name the formation before motion
        if premotion and p.get("motion"):
            p["x"], p["y"] = p["motion"][0]
    r = roles(off)
    spots = {}
    ol_x, missing = _ol_spots(off, r)
    spots.update({i: (x, -1) for i, x in ol_x.items()})
    spots.update(_back_spots(off, r))
    spots.update(_receiver_spots(off, r["receivers"]))

    out = []
    for i, p in enumerate(off):
        sx, sy = spots.get(i, (p["x"], p["y"]))
        dx, dy = sx - p["x"], sy - p["y"]
        q = {"id": p.get("id"), "x": sx, "y": sy, "path": _shift(p.get("path"), dx, dy)}
        if p.get("motion") and premotion:
            # motion starts at his clean spot and ends where he really was at the snap (the shift
            # fades out along the way); his route then starts from that real snap spot
            m = simplify(p["motion"], 0.6)
            n = max(len(m) - 1, 1)
            q["motion"] = [(round(x + dx * (1 - k / n), 2), round(y + dy * (1 - k / n), 2)) for k, (x, y) in enumerate(m)]
            q["path"] = _shift(p.get("path"), 0, 0)
        elif p.get("motion"):
            q["motion"] = _shift(p["motion"], dx, dy, tol=0.6)
        out.append(q)

    # fill in linemen the tracker lost: copy the nearest lineman's block, so the line looks whole
    for x in missing:
        near = min(ol_x, key=lambda i: abs(ol_x[i] - x))
        src = off[near]
        path = _shift(src.get("path"), x - src["x"], -1 - src["y"]) if src.get("path") else None
        out.append({"id": None, "x": x, "y": -1, "path": path, "filled": True})

    if tidy:
        _tidy_paths(out, is_run)
    # motion: the player is drawn where he started; the motion arrow ends where he was at the snap
    return {"clip": play.get("clip"), "offense": out, "defense": _spread_defense(play.get("defense", [])),
            "formation": formation(out), "motion": motion_name(out)}


def _straight(path, n, max_len=None):
    """Block: a short straight line from the start to where he is after n points (0.1 s each)."""
    if not path or len(path) < 2:
        return path
    (x0, y0), (x1, y1) = path[0], path[min(n, len(path) - 1)]
    L = math.hypot(x1 - x0, y1 - y0)
    if max_len and L > max_len:
        x1, y1 = x0 + (x1 - x0) * max_len / L, y0 + (y1 - y0) * max_len / L
    return [(x0, y0), (round(x1, 2), round(y1, 2))] if L > 0.3 else None


def _tidy_paths(off, is_run=None):
    """Draw what a coach draws: no QB drop on passes, short straight blocks on runs."""
    r = roles(off)
    run = is_run if is_run is not None else run_scheme(off, r)
    carriers = [i for i in r["backs"] + [r["qb"]] if off[i].get("path") and max(y for _, y in off[i]["path"]) > 1]
    for i, p in enumerate(off):
        if run:
            if i in carriers[:1]:
                continue
            if i == r["qb"]:
                p["path"] = None  # hands off
            elif i in r["ol"]:
                p["path"] = _straight(p["path"], 12, 2.5)
            else:
                p["path"] = _straight(p["path"], 18, 5)
        elif i == r["qb"]:
            p["path"] = None      # the dropback isn't drawn in a playbook


def motion_name(off):
    for p in off:
        m = p.get("motion")
        if not m:
            continue
        (x0, y0), (x1, y1) = m[0], m[-1]
        if x0 * x1 < 0 and abs(x0) > 2.5:  # came from one side across the ball
            return "Jet Motion" if y1 > -3 and abs(x1) > 1.5 else "Across Motion"
        return "Motion Out" if abs(x1) > abs(x0) else "Motion In"
    return None
