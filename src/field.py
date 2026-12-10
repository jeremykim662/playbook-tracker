"""Step 3: turn first-frame pixels into field yards (a top-down view).

The field is its own ruler:
  - yard lines (the long slanted white lines) are 5 yards apart,
  - the two hash rows are 6.17 yards apart (NFL: 18 ft 6 in), and
  - inside a hash row, every small dash is exactly 1 yard from the next.
We find those in the clip's FIRST frame (player boxes are blanked out first) and fit a homography
from pixels to yards. No clicking needed.

Field yards (u, v):
  u = along the field, increasing to the right of the picture (0 = left-most yard line found)
  v = across the field, from the near sideline (0) to the far sideline (53.3)

Run:  ~/.venvs/playbook-tracker/bin/python src/field.py clips/side_01.mp4 [...]
Out:  output/field/<clip>_field.json   {"H": pixels->yards, "points": n, "error_yd": ...}
      output/field/<clip>_topdown.jpg  frame 1 seen from above, with the yard grid on top (check)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "field"
OUT.mkdir(parents=True, exist_ok=True)
RAW = ROOT / "output" / "tracked" / "cache"

NEAR_HASH = 23.58           # yards from near sideline to near hash row (70 ft 9 in)
FAR_HASH = NEAR_HASH + 6.17  # far hash row
WIDTH = 53.33
PX = 12                     # pixels per yard in the top-down picture


def first_frame(clip):
    ok, f = cv2.VideoCapture(str(clip)).read()
    return f


def white_mask(frame, boxes):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] < 60) & (hsv[..., 2] > 170)).astype(np.uint8) * 255
    for _, x1, y1, x2, y2, _ in boxes:  # players' white jerseys are not field paint
        m[max(int(y1) - 4, 0):int(y2) + 6, max(int(x1) - 4, 0):int(x2) + 4] = 0
    return m


def fit_line(pts):
    """Least-squares line through points -> (point, unit direction)."""
    c = pts.mean(0)
    d = np.linalg.svd(pts - c)[2][0]
    return c, d


def line_dist(pts, line):
    c, d = line
    n = np.array([-d[1], d[0]])
    return np.abs((pts - c) @ n)


def intersect(a, b):
    (c1, d1), (c2, d2) = a, b
    t = np.linalg.solve(np.c_[d1, -d2], c2 - c1)[0]
    return c1 + t * d1


def yard_lines(mask):
    """Long, steep white lines. Returns them sorted left to right (at mid-height)."""
    segs = cv2.HoughLinesP(mask, 1, np.pi / 360, 80, minLineLength=120, maxLineGap=25)
    if segs is None:
        return []
    h = mask.shape[0]
    groups = []  # each: list of (x at mid-height, angle, segment)
    for x1, y1, x2, y2 in segs.reshape(-1, 4):
        if abs(y2 - y1) < abs(x2 - x1):  # yard lines are closer to vertical than horizontal
            continue
        x_mid = x1 + (x2 - x1) * (h / 2 - y1) / (y2 - y1)
        for g in groups:
            if abs(g[0][0] - x_mid) < 18:
                g.append((x_mid, (x1, y1, x2, y2)))
                break
        else:
            groups.append([(x_mid, (x1, y1, x2, y2))])
    lines = []
    ys, xs = np.nonzero(mask)
    allpts = np.c_[xs, ys].astype(float)
    for g in groups:
        s = np.array([p for _, seg in g for p in (seg[:2], seg[2:])], float)
        line = fit_line(s)
        near = allpts[line_dist(allpts, line) < 3]  # refit on every white pixel along it
        if len(near) > 150:
            line = fit_line(near)
            span = np.ptp(near @ line[1])
            if span > 200:
                lines.append(line)
    lines.sort(key=lambda L: L[0][0] + L[1][0] * (h / 2 - L[0][1]) / L[1][1])
    return lines


def hash_dashes(mask, ylines):
    """Centres of the small white dashes (1-yard marks) that are not part of a yard line."""
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
    keep = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if 15 <= a <= 250 and w <= 22 and h <= 30:
            keep.append(cent[i])
    keep = np.array(keep).reshape(-1, 2)
    if len(ylines) and len(keep):
        d = np.min([line_dist(keep, L) for L in ylines], axis=0)
        keep = keep[d > 6]
    return keep


def hash_rows(dashes, ylines, rng=np.random.default_rng(0)):
    """Two RANSAC lines through the dashes (they run across the yard lines, nearly flat)."""
    rows, pts = [], dashes.copy()
    for _ in range(2):
        best, best_in = None, None
        for _ in range(2000):
            if len(pts) < 8:
                break
            a, b = pts[rng.choice(len(pts), 2, replace=False)]
            if np.linalg.norm(b - a) < 60 or abs(b[1] - a[1]) > 0.5 * abs(b[0] - a[0]):
                continue
            line = (a, (b - a) / np.linalg.norm(b - a))
            inl = line_dist(pts, line) < 4
            if best_in is None or inl.sum() > best_in.sum():
                best, best_in = line, inl
        if best is None or best_in.sum() < 8:
            break
        rows.append((fit_line(pts[best_in]), pts[best_in]))
        pts = pts[~best_in]
    # near row = lower in the picture
    rows.sort(key=lambda r: -r[0][0][1])
    return rows


def solve(clip, raw0):
    frame = first_frame(clip)
    mask = white_mask(frame, raw0)
    ylines = yard_lines(mask)
    dashes = hash_dashes(mask, ylines)
    rows = hash_rows(dashes, ylines)
    if len(ylines) < 2 or len(rows) < 2:
        raise RuntimeError(f"{clip.name}: found {len(ylines)} yard lines and {len(rows)} hash rows; need 2 + 2")
    # 1) rough fit from yard line x hash row crossings
    px, yd = [], []
    for k, L in enumerate(ylines):
        for (row, _), v in zip(rows, (NEAR_HASH, FAR_HASH)):
            px.append(intersect(L, row))
            yd.append((5 * k, v))
    H, _ = cv2.findHomography(np.float32(px), np.float32(yd), 0)
    # 2) add every 1-yard dash: snap it to the nearest whole yard, then refit
    for (row, d), v in zip(rows, (NEAR_HASH, FAR_HASH)):
        u = cv2.perspectiveTransform(d.reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2)[:, 0]
        ok = np.abs(u - np.round(u)) < 0.3
        px += list(d[ok])
        yd += [(round(x), v) for x in u[ok]]
    px, yd = np.float32(px), np.float32(yd)
    H, inl = cv2.findHomography(px, yd, cv2.RANSAC, 0.3)
    err = np.linalg.norm(cv2.perspectiveTransform(px.reshape(-1, 1, 2), H).reshape(-1, 2) - yd, axis=1)
    return frame, H, ylines, rows, len(px), float(np.median(err[inl.ravel() == 1]))


def topdown_check(clip, frame, H):
    """Frame 1 seen from above, with yard lines every 5 yd and the hash rows drawn in red."""
    u0, u1 = -15, 45
    S = np.array([[PX, 0, -u0 * PX], [0, -PX, WIDTH * PX], [0, 0, 1]])  # yards -> picture (far sideline on top)
    size = (int((u1 - u0) * PX), int(WIDTH * PX))
    top = cv2.warpPerspective(frame, S @ H, size)
    for u in range(u0, u1 + 1, 5):
        x = int((u - u0) * PX)
        cv2.line(top, (x, 0), (x, size[1]), (0, 0, 255), 1)
    for v in (NEAR_HASH, FAR_HASH):
        y = int((WIDTH - v) * PX)
        cv2.line(top, (0, y), (size[0], y), (0, 0, 255), 1)
    cv2.imwrite(str(OUT / f"{clip.stem}_topdown.jpg"), top)


def run(clip):
    raw = json.loads((RAW / f"{clip.stem}_raw.json").read_text())
    frame, H, ylines, rows, n, err = solve(clip, raw[0])
    topdown_check(clip, frame, H)
    (OUT / f"{clip.stem}_field.json").write_text(json.dumps(
        {"H": H.tolist(), "yard_lines": len(ylines), "points": n, "error_yd": round(err, 3)}))
    print(f"{clip.name}: {len(ylines)} yard lines, {len(rows[0][1])}+{len(rows[1][1])} hash dashes, "
          f"{n} points, median error {err:.2f} yd")


if __name__ == "__main__":
    for c in sys.argv[1:]:
        run(Path(c))
