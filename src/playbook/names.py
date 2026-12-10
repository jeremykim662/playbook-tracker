"""Give a play the names football players use: formation, routes, concept, run scheme.

Coordinates are in yards. x = across the field (+ = right, ball at x=0).
y = downfield (line of scrimmage at y=0, offense lines up at y<0, defense at y>0).
Works only from positions and paths, so it can run on tracked data, not just hand-made plays.
"""
import math

# ---------- path helpers ----------

def _seg_dist(p, a, b):
    """Distance from point p to the segment a-b."""
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    L2 = dx * dx + dy * dy
    t = 0 if L2 == 0 else max(0, min(1, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
    return math.hypot(p[0] - ax - t * dx, p[1] - ay - t * dy)


def simplify(pts, tol=0.75):
    """Keep only the corners of a wobbly path (Ramer-Douglas-Peucker)."""
    pts = list(pts)
    if len(pts) < 3:
        return pts
    i, dmax = 0, 0.0
    for k in range(1, len(pts) - 1):
        d = _seg_dist(pts[k], pts[0], pts[-1])
        if d > dmax:
            i, dmax = k, d
    if dmax <= tol:
        return [pts[0], pts[-1]]
    return simplify(pts[: i + 1], tol)[:-1] + simplify(pts[i:], tol)


# ---------- who is who ----------

def roles(offense):
    """Split 11 offensive players into C, OL, QB, backs and receivers (by index)."""
    idx = list(range(len(offense)))
    pos = [(p["x"], p["y"]) for p in offense]
    on_line = [i for i in idx if pos[i][1] > -2.5]
    # center = the player over the ball closest to the line; a QB under center sits right behind him
    center = max((i for i in on_line if abs(pos[i][0]) < 0.8), key=lambda i: pos[i][1])
    others = [i for i in on_line if 0.8 <= abs(pos[i][0]) <= 4.2]  # linemen stay inside the tackle box
    ol = [center] + sorted(others, key=lambda i: abs(pos[i][0]))[:4]
    # someone right behind the center: a QB under center, or (on tracked film, where linemen hide
    # behind each other) a lineman a step back. If linemen are missing and there is a deeper
    # player over the ball (a shotgun QB), call him a lineman.
    behind = [i for i in on_line if i != center and abs(pos[i][0] - pos[center][0]) < 1.0]
    deep_qb = [i for i in idx if abs(pos[i][0]) < 1.5 and pos[i][1] <= -3.5]
    if len(ol) < 5 and behind and deep_qb:
        ol += behind[: 5 - len(ol)]
    rest = [i for i in idx if i not in ol]
    over_ball = [i for i in rest if abs(pos[i][0]) < 1.5]
    # tracked film can leave nobody exactly over the ball: then the QB is the backfield player nearest it
    qb = (min(over_ball, key=lambda i: -pos[i][1]) if over_ball
          else min((i for i in rest if pos[i][1] < -1.5), key=lambda i: abs(pos[i][0]), default=rest[0]))
    rest.remove(qb)
    # a back: in the backfield near the ball, or wider but too deep for a receiver
    backs = [i for i in rest if pos[i][1] < -2.5 and (abs(pos[i][0]) < 4.5 or (pos[i][1] <= -3.5 and abs(pos[i][0]) < 7))]
    receivers = [i for i in rest if i not in backs]
    return {"center": center, "ol": ol, "qb": qb, "backs": backs, "receivers": receivers}


def formation(offense, r=None):
    r = r or roles(offense)
    x = lambda i: offense[i]["x"]
    y = lambda i: offense[i]["y"]
    qb_depth = -y(r["qb"])
    backs = r["backs"]

    if qb_depth >= 3.5:
        behind = [b for b in backs if abs(x(b)) < 1.2 and y(b) < y(r["qb"])]
        prefix = "Pistol" if behind else "Gun"
    elif len(backs) >= 2 and all(abs(x(b)) < 1.2 for b in backs):
        prefix = "I-Form"
    elif len(backs) == 2 and abs(x(min(backs, key=y))) < 1.2 and abs(x(max(backs, key=y))) < 3.5:
        # tailback straight behind the QB, fullback offset a step to one side
        fb_side = 1 if x(max(backs, key=y)) > 0 else -1
        rec_side = 1 if sum(1 if x(i) > 0 else -1 for i in r["receivers"]) >= 0 else -1
        prefix = "Strong I" if fb_side == rec_side else "Weak I"
    elif len(backs) >= 2:
        prefix = "Split Backs"
    elif len(backs) == 1:
        prefix = "Singleback"
    else:
        prefix = ""

    right = [i for i in r["receivers"] if x(i) > 0]
    left = [i for i in r["receivers"] if x(i) < 0]
    strong, side = (right, "Right") if len(right) >= len(left) else (left, "Left")
    n_strong, n_weak = len(strong), len(r["receivers"]) - len(strong)

    if n_strong >= 4:
        core = f"Quads {side}"
    elif n_strong == 3:
        xs = sorted(x(i) for i in strong)
        core = f"Bunch {side}" if xs[-1] - xs[0] < 4.5 else f"Trips {side}"
    elif n_strong == 2 and n_weak == 2:
        core = "Doubles"
    elif n_strong == 2:  # two wideouts = Twins; tight end + flanker = Pro
        core = f"{'Pro' if any(abs(x(i)) < 6 for i in strong) else 'Twins'} {side}"
    else:
        core = ""

    if not backs:
        prefix = "Empty" if prefix in ("", "Gun") else prefix + " Empty"
    return " ".join(w for w in (prefix, core) if w) or "Pro"


# ---------- routes ----------

def route_name(path, slot=False, back=False):
    """Name one player's route from its path (first point = where he lined up)."""
    x0, y0 = path[0]
    s = 1 if ((path[-1][0] if back else x0) >= 0) else -1  # +1 = toward his sideline
    pts = [((x - x0) * s, y - y0) for x, y in path]
    key = simplify(pts)
    du, dv = key[-1][0] - key[-2][0], key[-1][1] - key[-2][1]
    first = key[1]
    broke = len(key) > 2

    if back:
        if not broke:
            return "Flat" if abs(du) > abs(dv) else "Seam"
        if first[0] > 0 and du < -0.5 and dv > 0:
            return "Angle"
        if first[0] > 0 and dv > abs(du):
            return "Wheel"
        return "Flat"

    if max(v for _, v in pts) <= 1 and pts[-1][0] > 2:
        return "Bubble"
    if not broke:
        if dv >= abs(du):
            return "Seam" if slot else "Go"
        return "Drag" if du < 0 else "Flat"

    stem = first[1]
    if first[0] > abs(first[1]) and dv > abs(du):
        return "Wheel"
    if dv < -0.3:  # comes back toward the ball
        if du > 1.5:
            return "Comeback"
        if stem <= 7:
            return "Stick" if slot else "Hitch"
        return "Curl"
    if abs(dv) <= abs(du) * 0.6:  # flat break
        if du > 0:
            return "Out"
        return "Drag" if stem <= 3 else ("Dig" if stem >= 9 else "In")
    if du < 0:
        return "Slant" if stem <= 3 else "Post"
    return "Corner"


# ---------- concepts ----------

VERTICAL = {"Go", "Seam"}


def pass_concepts(routes):
    """routes: list of dicts {side: 'R'/'L', num: 1 = outside receiver, route: str, back: bool}."""
    found = []
    every = [r["route"] for r in routes]
    if sum(r in VERTICAL for r in every) >= 4:
        found.append("Four Verts")
    if "Bubble" in every:
        found.append("Bubble Screen")
    if any(r["back"] and r["route"] == "Angle" for r in routes):
        found.append("Texas")
    drags = {r["side"] for r in routes if r["route"] == "Drag" and not r["back"]}
    if len(drags) == 2:
        found.append("Mesh")

    for side in ("R", "L"):
        mine = sorted((r for r in routes if r["side"] == side and not r["back"]), key=lambda r: r["num"])
        names = [r["route"] for r in mine]
        flat_here = "Flat" in names or any(r["back"] and r["side"] == side and r["route"] == "Flat" for r in routes)
        n1 = names[0] if names else None
        n2 = names[1] if len(names) > 1 else None
        if n1 == "Hitch" and n2 == "Corner":
            found.append("Smash")
        elif n1 in VERTICAL and "Stick" in names and flat_here:
            found.append("Stick")
        elif n1 in VERTICAL and ({"Out", "Corner"} & set(names[1:])) and flat_here:
            found.append("Flood")
        elif n1 == "Dig" and n2 == "Seam":
            found.append("Dagger")
        elif n1 == "Curl" and flat_here:
            found.append("Curl-Flat")
        elif n1 == "Slant" and flat_here:
            found.append("Slant-Flat")
        elif sum(n in ("Dig", "In", "Drag") for n in names) >= 2 and "Mesh" not in found:
            found.append("Levels")
    # keep order, drop repeats (Smash both sides = "Smash")
    return list(dict.fromkeys(found))


# ---------- runs ----------

def run_scheme(offense, r):
    """Return e.g. 'Power Right' if the line run-blocks, else None (it's a pass)."""
    ol_paths = [offense[i].get("path") for i in r["ol"]]
    if not all(ol_paths):
        return None
    forward = sum(p[-1][1] - p[0][1] for p in ol_paths) / 5
    if forward < 0.7:
        return None  # linemen dropped back: pass protection
    carriers = [i for i in r["backs"] + [r["qb"]] if offense[i].get("path") and max(y for _, y in offense[i]["path"]) > 1]
    if not carriers:
        return None
    path = offense[carriers[0]]["path"]
    cross = next(p for p in path if p[1] > 0)
    side = "Right" if cross[0] >= 0 else "Left"
    run_dir = 1 if cross[0] >= 0 else -1
    pulls = [p for p in ol_paths if abs(p[-1][0] - p[0][0]) > 2.5]
    if pulls:
        first_step = next((q[0] - path[0][0] for q in path[1:] if abs(q[0] - path[0][0]) > 0.5), 0)
        return f"{'Counter' if first_step * run_dir < 0 else 'Power'} {side}"
    if abs(cross[0]) <= 3:
        return f"Inside Zone {side}"
    if abs(cross[0]) <= 7:
        return f"Outside Zone {side}"
    return f"Sweep {side}"


# ---------- whole play ----------

def name_play(play):
    """Return (title, route names by player index) for a play dict."""
    off = play["offense"]
    r = roles(off)
    form = formation(off, r)

    routes, by_player = [], {}
    run = run_scheme(off, r)
    for side, sgn in (("R", 1), ("L", -1)) if not run else ():
        rec = sorted((i for i in r["receivers"] if off[i]["x"] * sgn > 0), key=lambda i: -abs(off[i]["x"]))
        for num, i in enumerate(rec, 1):
            if off[i].get("path"):
                name = route_name(off[i]["path"], slot=num > 1)
                routes.append({"side": side, "num": num, "route": name, "back": False})
                by_player[i] = name
    for i in r["backs"]:
        p = off[i].get("path")
        if p and not run:
            name = route_name(p, back=True)
            routes.append({"side": "R" if p[-1][0] >= 0 else "L", "num": 9, "route": name, "back": True})
            by_player[i] = name

    if run:
        return f"{form} · {run}", by_player
    concepts = pass_concepts(routes)
    if not concepts:  # no textbook concept: name it by its routes, outside-in
        concepts = ["/".join(x["route"] for x in routes if not x["back"])]
    return f"{form} · {' / '.join(concepts)}", by_player
