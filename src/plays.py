"""Step 5: turn each tracked clip into a playbook play (routes, blocks, motion, names) and draw the pages.

For every offensive player (found at the snap in Step 4):
  route   his path for the first ROUTE_S seconds after the snap. When the tracker loses him (ID
          breaks in a crowd) we pick up the new ID that starts where the old one ended.
  motion  if he moved more than MOTION_YD across the field in the seconds before the snap, that is
          pre-snap motion: we keep where he started and draw the motion as its own arrow.
Then playbook/ideal.py moves everyone to clean "textbook" spots (5 linemen evenly spaced, QB at a
standard depth, receivers at standard splits), keeping each route's shape, and
playbook/names.py names the formation, the pass concept or the run scheme.

Run:  ~/.venvs/playbook-tracker/bin/python src/plays.py clips/side_01.mp4 [...]
Out:  output/playbook/<clip>.json      the play (ideal + raw)
      output/playbook/playbook.png     one page with every play, like a printed playbook
      output/playbook/raw_vs_ideal.png what was tracked (left) vs the clean version (right)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from playbook.draw import draw_play, page  # noqa: E402
from playbook.ideal import idealize  # noqa: E402
from playbook.names import name_play, roles, run_scheme  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "playbook"
OUT.mkdir(parents=True, exist_ok=True)
ROUTE_S = 3.0      # routes are set in the first 3 seconds; after that players chase the ball
PRE_S = 5.0        # look this far back for motion
MOTION_YD = 2.5    # moved this far across the field before the snap = motion
STEP = 6           # keep one point every 6 frames (0.1 s)


def stitch(tid, tracks, used, until, fps):
    """Follow one player across ID breaks: glue on the track that starts where his ended."""
    p = [list(q) for q in tracks[tid]]
    while p[-1][0] < until:
        end_f, end_u, end_v = p[-1]
        best, best_d = None, 2.5
        for t, q in tracks.items():
            if t in used or q[0][0] <= end_f or q[0][0] > end_f + fps * 0.5:
                continue
            d = np.hypot(q[0][1] - end_u, q[0][2] - end_v)
            if d < best_d:
                best, best_d = t, d
        if best is None:
            break
        used.add(best)
        p += [list(q) for q in tracks[best]]
    return np.array(p)


def to_xy(uv, T):
    d, los, ball = T["d"], T["los"], T["ball_v"]
    return [(round(float(-(v - ball) * d), 2), round(float(d * u - los - 1), 2)) for u, v in uv]


def motion(p, f0, fps):
    """Pre-snap motion path (in u, v) or None."""
    pre = p[(p[:, 0] >= f0 - PRE_S * fps) & (p[:, 0] <= f0)]
    if len(pre) < 10:
        return None
    v = pre[:, 2]
    if np.ptp(v) < MOTION_YD:
        return None
    # motion = from the last moment he was still at his first spot to the first moment he
    # reached his snap spot (distances, not speeds: a slow walk-across is still motion)
    first, last = pre[0, 1:], pre[-1, 1:]
    near_first = np.nonzero(np.hypot(*(pre[:, 1:] - first).T) < 0.7)[0]
    near_last = np.nonzero(np.hypot(*(pre[:, 1:] - last).T) < 0.7)[0]
    k0, k1 = near_first[-1], near_last[0]
    if k1 <= k0:
        return None
    m = pre[k0:k1 + 1]
    if abs(m[-1, 2] - m[0, 2]) < MOTION_YD:
        return None
    return m[::STEP][:, 1:].tolist() + [m[-1, 1:].tolist()]


def build(clip):
    snapj = json.loads((ROOT / "output" / "formations" / f"{clip.stem}.json").read_text())
    data = json.loads((ROOT / "output" / "field" / f"{clip.stem}_yards.json").read_text())
    tracks = {t: p for t, p in data["tracks"].items()}
    fps, T = data["fps"], snapj["transform"]
    f0 = max(snapj["snap_frame"] - 3, 0)
    until = f0 + ROUTE_S * fps
    used = {o["id"] for o in snapj["offense"]} | set(T["defense_ids"])
    offense = []
    for o in snapj["offense"]:
        p = stitch(o["id"], tracks, used, until, fps)
        post = p[(p[:, 0] >= f0) & (p[:, 0] <= until)]
        path = to_xy(post[::STEP][:, 1:].tolist() + [post[-1, 1:].tolist()], T) if len(post) > 5 else None
        m = motion(p, f0, fps)
        player = {"id": o["id"], "x": o["x"], "y": o["y"], "path": path}
        if m:
            player["motion"] = to_xy(m, T)
        offense.append(player)
    return {"clip": clip.stem, "offense": offense, "defense": snapj["defense"]}


def main(clips):
    raw_plays, plays = [], []
    for c in clips:
        raw = build(Path(c))
        at_snap = idealize(raw, tidy=False, premotion=False)
        is_run = run_scheme(at_snap["offense"], roles(at_snap["offense"])) is not None
        ideal = idealize(raw, is_run=is_run)
        ideal["is_run"] = is_run
        # run/pass, routes and concept: from where players were AT THE SNAP, with full (untidied) paths.
        # formation name: from where they LINED UP before motion (how coaches name it).
        title, routes = name_play(at_snap)
        rest = title.partition(" · ")[2]
        form = ideal["formation"] + (f", {ideal['motion']}" if ideal.get("motion") else "")
        title = f"{form} · {rest}"
        ideal["title"], ideal["routes"] = title, routes
        raw_plays.append(raw)
        plays.append(ideal)
        (OUT / f"{raw['clip']}.json").write_text(json.dumps({"ideal": ideal, "raw": raw}, default=str))
        motions = [p for p in ideal["offense"] if p.get("motion")]
        print(f"{raw['clip']}: {title}   routes {sorted(routes.values())}   motion {len(motions)}")
    page([(f"Play {n}: {p['title']}", p) for n, p in enumerate(plays, 1)], OUT / "playbook.png")
    both = []
    for n, (r, p) in enumerate(zip(raw_plays, plays), 1):
        both += [(f"Play {n} tracked", r), (f"Play {n} clean", p)]
    page(both, OUT / "raw_vs_ideal.png", raw_ok=True)


if __name__ == "__main__":
    main(sys.argv[1:])
