"""Step 3b: every player's track in yards, drawn as dots on a top-down field (like the reel's right side).

Needs: output/tracked/<clip>.json (Step 2) and output/field/<clip>_field.json (field.py).

Run:  ~/.venvs/playbook-tracker/bin/python src/topdown.py clips/side_01.mp4 [...]
Out:  output/field/<clip>_yards.json   {"fps", "tracks": {id: [[frame, u, v], ...]}}  u, v in yards
      output/field/<clip>_dots.mp4     top-down animation with 3-second trails
      output/field/<clip>_trails.png   the whole play's paths in one picture
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from field import FAR_HASH, NEAR_HASH, WIDTH  # noqa: E402
from track import smooth  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIELD = ROOT / "output" / "field"
PX = 14          # pixels per yard
MIN_FRAMES = 30  # ignore tracks shorter than half a second


def to_yards(clip):
    tr = json.loads((ROOT / "output" / "tracked" / f"{clip.stem}.json").read_text())
    H = np.array(json.loads((FIELD / f"{clip.stem}_field.json").read_text())["H"])
    out = {}
    for tid, pts in tr["tracks"].items():
        if len(pts) < MIN_FRAMES:
            continue
        a = np.array(pts, float)
        uv = cv2.perspectiveTransform(a[:, 1:].reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2)
        uv = smooth(uv)
        inside = (uv[:, 1] > -1) & (uv[:, 1] < WIDTH + 1)  # drop sideline people
        if inside.mean() < 0.8:
            continue
        out[tid] = [[int(f), round(float(u), 2), round(float(v), 2)] for f, (u, v) in zip(a[:, 0], uv)]
    data = {"fps": tr["fps"], "frames": tr["frames"], "tracks": out}
    (FIELD / f"{clip.stem}_yards.json").write_text(json.dumps(data))
    return data


def field_canvas(u0, u1):
    """White field like the reel: grey yard lines every 5 yd, hash dashes every yard."""
    w, h = int((u1 - u0) * PX), int(WIDTH * PX)
    img = np.full((h, w, 3), 255, np.uint8)
    to_px = lambda u, v: (int((u - u0) * PX), int((WIDTH - v) * PX))
    for u in range(int(np.ceil(u0)), int(u1) + 1):
        if u % 5 == 0:
            cv2.line(img, to_px(u, 0), to_px(u, WIDTH), (200, 200, 200), 1, cv2.LINE_AA)
        for v in (NEAR_HASH, FAR_HASH, 1, WIDTH - 1):
            x, y = to_px(u, v)
            cv2.line(img, (x, y - 3), (x, y + 3), (210, 210, 210), 1)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (150, 150, 150), 2)
    return img, to_px


def color(tid):
    rng = np.random.default_rng(int(tid) * 7919)
    return tuple(int(c) for c in rng.integers(30, 220, 3))


def render(clip, data):
    tracks = {t: np.array(p) for t, p in data["tracks"].items()}
    allu = np.concatenate([p[:, 1] for p in tracks.values()])
    u0, u1 = np.percentile(allu, 1) - 6, np.percentile(allu, 99) + 6
    base, to_px = field_canvas(u0, u1)
    fps, n = data["fps"], data["frames"]
    trail = int(fps * 3)
    step = 2  # 60 fps film -> 30 fps animation
    vw = cv2.VideoWriter(str(FIELD / f"{clip.stem}_dots.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                         fps / step, (base.shape[1], base.shape[0]))
    for f in range(0, n, step):
        img = base.copy()
        for t, p in tracks.items():
            seen = p[(p[:, 0] <= f) & (p[:, 0] > f - trail)]
            if not len(seen) or seen[-1, 0] < f - 2:
                continue
            pts = np.array([to_px(u, v) for _, u, v in seen], np.int32)
            cv2.polylines(img, [pts], False, color(t), 2, cv2.LINE_AA)
            cv2.circle(img, tuple(pts[-1]), 6, color(t), -1, cv2.LINE_AA)
            cv2.putText(img, f"P{t}", (pts[-1][0] + 7, pts[-1][1] - 5), 0, 0.4, (60, 60, 60), 1, cv2.LINE_AA)
        vw.write(img)
    vw.release()
    # one still with every path, from start to finish
    img = base.copy()
    for t, p in tracks.items():
        pts = np.array([to_px(u, v) for _, u, v in p], np.int32)
        cv2.polylines(img, [pts], False, color(t), 2, cv2.LINE_AA)
        cv2.circle(img, tuple(pts[0]), 5, color(t), -1, cv2.LINE_AA)
    cv2.imwrite(str(FIELD / f"{clip.stem}_trails.png"), img)
    print(f"{clip.name}: {len(tracks)} players on the field, view {u1 - u0:.0f} yd long")


if __name__ == "__main__":
    for c in sys.argv[1:]:
        clip = Path(c)
        render(clip, to_yards(clip))
