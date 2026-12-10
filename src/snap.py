"""Step 4: split players into two teams by jersey colour, find the snap, and name the formation.

1. teams    For every track, average the jersey colour (upper body, grass pixels removed) over its
            first second. K-means puts the tracks into 2 colour groups. Tracks far from both
            (referees, sideline people) are "other".
2. snap     Before the snap almost everyone stands still. The snap is the first moment when most
            players start moving at once (median speed jumps above 1.5 yd/s and stays there).
3. offense  At the snap the offense sits on one side of the ball, the defense on the other. The
            defense has players far from the line (safeties 10+ yd deep); the offense doesn't
            (a running back is at most ~7 yd deep). So: the team with the deeper players is defense.
4. names    Positions are turned into playbook yards (ball at x=0, line of scrimmage at y=0,
            offense facing up) and handed to playbook/names.py, which names the formation.

Run:  ~/.venvs/playbook-tracker/bin/python src/snap.py clips/side_01.mp4 [...]
Out:  output/formations/<clip>.json   snap frame, offense/defense ids and playbook coordinates
      output/formations/<clip>_snap.jpg  film frame at the snap: boxes coloured by team (check)
      output/formations/formations.png  every clip's formation as a playbook page
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
from playbook.draw import draw_play  # noqa: E402
from playbook.names import formation, roles  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "formations"
OUT.mkdir(parents=True, exist_ok=True)
RAW = ROOT / "output" / "tracked" / "cache"
FIELD = ROOT / "output" / "field"


# ---------- 1. teams ----------

def jersey(frame, box):
    """Jersey hue of the upper body: average direction of hue over coloured (saturated, not grass)
    pixels, plus how much of the shirt is coloured at all (white jerseys score low)."""
    _, x1, y1, x2, y2, _ = box
    h, w = y2 - y1, x2 - x1
    crop = frame[int(y1 + 0.1 * h):int(y1 + 0.55 * h), int(x1 + 0.15 * w):int(x2 - 0.15 * w)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    grass = (hsv[:, 0] > 30) & (hsv[:, 0] < 90) & (hsv[:, 1] > 50)
    hsv = hsv[~grass]
    if len(hsv) < 10:
        return None
    col = hsv[(hsv[:, 1] > 90) & (hsv[:, 2] > 60)]
    share = len(col) / len(hsv)
    if len(col) < 5:
        return np.array([0.0, 0.0, share])
    ang = col[:, 0] * np.pi / 90  # OpenCV hue 0..180 -> angle
    return np.array([np.cos(ang).mean() * share, np.sin(ang).mean() * share, share])


def team_colours(clip, raw, ids, f0, span=60):
    """Jersey colours from the second before the snap (that is when every id we need exists)."""
    cap = cv2.VideoCapture(str(clip))
    start = max(f0 - span, 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    feats = {}
    for f in range(start, f0 + 1):
        ok, frame = cap.read()
        if not ok:
            break
        for box in raw[f]:
            if str(box[0]) in ids:
                c = jersey(frame, box)
                if c is not None:
                    feats.setdefault(str(box[0]), []).append(c)
    tids = [t for t in feats if len(feats[t]) >= 5]
    X = np.array([np.median(feats[t], 0) for t in tids])
    km = KMeans(2, n_init=10, random_state=0).fit(X)
    d = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)
    cut = max(0.25, 3 * np.median(d))
    team = {t: (int(l) if dd < cut else -1) for t, l, dd in zip(tids, km.labels_, d)}
    nearest = {t: int(l) for t, l in zip(tids, km.labels_)}
    return team, nearest, km.cluster_centers_


# ---------- 2. snap ----------

def find_snap(tracks, fps, n):
    speed = [[] for _ in range(n)]
    for p in tracks.values():
        p = np.array(p)
        if len(p) < 3:
            continue
        v = np.linalg.norm(np.diff(p[:, 1:], axis=0), axis=1) / np.maximum(np.diff(p[:, 0]), 1) * fps
        for f, s in zip(p[1:, 0].astype(int), v):
            speed[f].append(s)
    med = np.array([np.median(s) if len(s) >= 8 else 0 for s in speed])
    hold = int(fps * 0.25)
    for f in range(n - hold):
        if (med[f:f + hold] > 1.5).all():
            while f > 0 and med[f - 1] > 0.6:  # back up to where the movement began
                f -= 1
            return f, med
    return 0, med


# ---------- 3 + 4. offense, playbook coordinates ----------

def at(p, f):
    p = np.array(p)
    k = np.argmin(np.abs(p[:, 0] - f))
    return p[k, 1:] if abs(p[k, 0] - f) <= 3 else None


def to_playbook(snap_pos, team, nearest=None):
    """snap_pos {id: (u, v)} -> offense/defense lists in playbook yards."""
    groups = {0: [], 1: []}
    for t, uv in snap_pos.items():
        if team.get(t, -1) in groups:
            groups[team[t]].append((t, uv))
    # the line of scrimmage sits between the two teams: split along u
    mu = {k: np.median([uv[0] for _, uv in g]) for k, g in groups.items()}
    a, b = sorted(groups, key=lambda k: mu[k])           # a is left (smaller u), b right
    # defense = the team with players far from the other team
    front_a = max(uv[0] for _, uv in groups[a])
    front_b = min(uv[0] for _, uv in groups[b])
    depth_a = front_a - np.percentile([uv[0] for _, uv in groups[a]], 10)
    depth_b = np.percentile([uv[0] for _, uv in groups[b]], 90) - front_b
    off, dfn = (a, b) if depth_a < depth_b else (b, a)
    d = 1 if off == a else -1                             # offense attacks +u when it is on the left
    # unsure-colour players (shadow makes red look washed out): where they stand decides.
    # No defender can be in the offense's backfield at the snap; deeper than 9 yd is the umpire.
    los0 = max(d * uv[0] for _, uv in groups[off])
    for t, uv in snap_pos.items():
        if team.get(t, -1) == -1:
            behind = los0 - d * uv[0]
            if 0.5 < behind < 9:
                groups[off].append((t, uv))
            elif behind < -0.5 and nearest and nearest.get(t) == dfn:
                groups[dfn].append((t, uv))
    o = groups[off]
    los = max(d * uv[0] for _, uv in o)                   # offense's front edge
    # ball: middle of the tight cluster of linemen at the front
    line = [(t, uv) for t, uv in o if los - d * uv[0] < 1.8]
    vs = np.array([uv[1] for _, uv in line])
    dense = [np.sum(np.abs(vs - v) < 4) for v in vs]
    core = vs[np.abs(vs - vs[int(np.argmax(dense))]) < 4.5]
    ball_t = min(line, key=lambda tu: abs(tu[1][1] - np.median(core)))[1][1]
    # check the ball with the QB: a shotgun/pistol QB stands right behind the center. If nobody deep
    # is over our ball but a deep player stands right behind another lineman, the ball is there.
    rel = [(-(uv[1] - ball_t) * d, d * uv[0] - los - 1, uv) for _, uv in o]
    deep = [r for r in rel if -8 < r[1] <= -3.5 and abs(r[0]) < 4]
    behind_ball = any(abs(r[0]) < 1.5 and r[1] < -2.5 for r in rel)
    if deep and not behind_ball:
        qb = min(deep, key=lambda r: abs(r[0]))
        front = [r for r in rel if r[1] > -2.5 and abs(r[0] - qb[0]) < 1.2]
        if front:
            ball_t = min(front, key=lambda r: abs(r[0] - qb[0]))[2][1]
    xy = lambda uv: (round(float(-(uv[1] - ball_t) * d), 2), round(float(d * uv[0] - los - 1), 2))
    offense = [{"id": t, "x": xy(uv)[0], "y": xy(uv)[1], "path": None} for t, uv in o]
    defense = [xy(uv) for _, uv in groups[dfn]]
    transform = {"d": d, "los": float(los), "ball_v": float(ball_t),
                 "defense_ids": [t for t, _ in groups[dfn]]}
    return offense, defense, off, d, transform


def run(clip):
    raw = json.loads((RAW / f"{clip.stem}_raw.json").read_text())
    data = json.loads((FIELD / f"{clip.stem}_yards.json").read_text())
    tracks, fps, n = data["tracks"], data["fps"], data["frames"]
    snap, _ = find_snap(tracks, fps, n)
    f0 = max(snap - 3, 0)
    snap_pos = {t: at(p, f0) for t, p in tracks.items()}
    snap_pos = {t: uv for t, uv in snap_pos.items() if uv is not None}
    team, nearest, centers = team_colours(clip, raw, set(snap_pos), f0)
    offense, defense, off_team, d, transform = to_playbook(snap_pos, team, nearest)
    r = roles(offense)
    name = formation(offense, r)
    result = {"snap_frame": snap, "snap_s": round(snap / fps, 2), "formation": name,
              "offense_colour": centers[off_team].round(1).tolist(), "direction": d,
              "offense": offense, "defense": defense, "team": team, "transform": transform}
    (OUT / f"{clip.stem}.json").write_text(json.dumps(result))
    snap_check(clip, raw, f0, team, off_team)
    print(f"{clip.name}: snap at {snap / fps:.1f}s, offense {len(offense)}, defense {len(defense)}, "
          f"other {sum(1 for t in snap_pos if team.get(t, -1) == -1)} -> {name}")
    return result


def snap_check(clip, raw, f, team, off_team):
    cap = cv2.VideoCapture(str(clip))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, frame = cap.read()
    for tid, x1, y1, x2, y2, _ in raw[f]:
        k = team.get(str(tid), -1)
        col = (0, 0, 255) if k == off_team else (255, 120, 0) if k >= 0 else (160, 160, 160)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
    cv2.putText(frame, "red boxes = offense, blue boxes = defense, grey = unsure", (12, 28), 0, 0.8, (255, 255, 255), 2)
    cv2.imwrite(str(OUT / f"{clip.stem}_snap.jpg"), frame)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    results = [(Path(c).stem, run(Path(c))) for c in sys.argv[1:]]
    cols = 2
    rows = -(-len(results) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 3.6 * rows))
    axes = np.array(axes).reshape(-1)
    for ax, (stem, r) in zip(axes, results):
        draw_play(ax, {"offense": r["offense"], "defense": r["defense"]}, f"{stem}: {r['formation']}")
    for ax in axes[len(results):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "formations.png", dpi=160, facecolor="white")
