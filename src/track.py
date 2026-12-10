"""Step 2: find every player in a clip, keep the same ID on each one, and undo camera movement.

Three stages (each one is saved, so later stages can be re-run quickly):
  1. detect  YOLO finds people; ByteTrack (built into YOLO) links them frame to frame -> IDs.
  2. camera  The camera pans and zooms during a play. We follow points ON THE FIELD (hash marks,
             yard lines, logos: never players) and work out, for every frame, the homography that
             maps it back onto the clip's FIRST frame. Positions in first-frame pixels stay put
             when the camera moves.
  3. render  Video with box + ID + 3-second trail, and the final tracks for Step 3.

Run:  ~/.venvs/playbook-tracker/bin/python src/track.py clips/play_01.mp4 [more clips...]
      Sideline clips (file name starts with "side_") use a full perspective fit for the camera,
      because that camera looks at the field at an angle. End-zone clips use zoom + shift only.
Out:  output/tracked/<clip>.mp4        annotated video
      output/tracked/<clip>.json       {"tracks": {id: [[frame, x, y], ...]}} feet in first-frame pixels
      output/tracked/<clip>_check.jpg  camera check: later frames warped onto frame 1 (lines should line up)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "tracked"
CACHE = OUT / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
TRACKER = ROOT / "src" / "bytetrack.yaml"


def frames(clip):
    return sv.get_video_frames_generator(str(clip))


# ---------- 1. detect + track ----------

def detect(clip):
    path = CACHE / f"{clip.stem}_raw.json"
    if path.exists():
        return json.loads(path.read_text())
    from ultralytics import YOLO
    weights = ROOT / "models" / "yolo11m.pt"
    model = YOLO(str(weights) if weights.exists() else "yolo11m.pt")  # downloads on first run
    raw = []  # per frame: [[id, x1, y1, x2, y2, conf], ...]
    for frame in frames(clip):
        r = model.track(frame, persist=True, tracker=str(TRACKER), imgsz=1280, conf=0.1,
                        classes=[0], device="mps", verbose=False)[0]
        if r.boxes.id is None:
            raw.append([])
            continue
        raw.append([[int(i), *map(lambda v: round(float(v), 1), b), round(float(c), 2)]
                    for i, b, c in zip(r.boxes.id, r.boxes.xyxy, r.boxes.conf)])
    path.write_text(json.dumps(raw))
    return raw


# ---------- 2. camera motion ----------

def player_mask(shape, boxes, pad=6):
    mask = np.full(shape, 255, np.uint8)
    h, w = shape
    for _, x1, y1, x2, y2, _ in boxes:
        mask[max(int(y1) - pad, 0):min(int(y2) + pad, h), max(int(x1) - pad, 0):min(int(x2) + pad, w)] = 0
    mask[:12], mask[-12:], mask[:, :12], mask[:, -12:] = 0, 0, 0, 0
    return mask


def fit_zoom_shift(src, dst, iters=300, tol=1.5):
    """RANSAC fit of dst = zoom * src + shift (no rotation, no skew). Returns 3x3 matrix and inlier count."""
    src, dst = src.reshape(-1, 2), dst.reshape(-1, 2)
    rng = np.random.default_rng(0)
    best, best_in = None, np.zeros(len(src), bool)
    for _ in range(iters):
        i, j = rng.choice(len(src), 2, replace=False)
        d_src = np.linalg.norm(src[j] - src[i])
        if d_src < 30:
            continue
        z = np.linalg.norm(dst[j] - dst[i]) / d_src
        t = dst[i] - z * src[i]
        inl = np.linalg.norm(z * src + t - dst, axis=1) < tol
        if inl.sum() > best_in.sum():
            best, best_in = (z, t), inl
    if best is None:
        return None, 0
    # least-squares refine on the inliers
    a, b = src[best_in], dst[best_in]
    M = np.zeros((2 * len(a), 3))
    M[0::2, 0], M[0::2, 1] = a[:, 0], 1
    M[1::2, 0], M[1::2, 2] = a[:, 1], 1
    z, tx, ty = np.linalg.lstsq(M, b.reshape(-1), rcond=None)[0]
    return np.array([[z, 0, tx], [0, z, ty], [0, 0, 1]]), int(best_in.sum())


def fit_perspective(src, dst):
    """Full homography (the field is flat, so this is exact for any pan/tilt/zoom)."""
    H, inl = cv2.findHomography(src.reshape(-1, 2), dst.reshape(-1, 2), cv2.RANSAC, 1.5)
    return (H, int(inl.sum())) if H is not None else (None, 0)


def corner_jump(step, shape):
    """How far (pixels) the frame's corners move in one frame under `step`."""
    h, w = shape
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return np.linalg.norm(warp(c, step) - c, axis=1).max()


def camera(clip, raw):
    """For every frame, H that maps its pixels onto the first frame's pixels.

    Field points are followed frame to frame (KLT). Each frame's H is fitted straight against the
    reference frame where those points were picked, so errors don't pile up every frame. When too
    many points are lost (covered by players, out of view), the current frame becomes the new reference.
    """
    path = CACHE / f"{clip.stem}_cam.npy"
    if path.exists():
        return np.load(path)
    Hs, ref_pts, cur_pts, ref_to_first, prev, ref_count = [], None, None, np.eye(3), None, 0
    for n, frame in enumerate(frames(clip)):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = player_mask(gray.shape, raw[n])
        if prev is not None and cur_pts is not None and len(cur_pts):
            nxt, ok, _ = cv2.calcOpticalFlowPyrLK(prev, gray, cur_pts, None, winSize=(21, 21), maxLevel=3)
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, nxt, None, winSize=(21, 21), maxLevel=3)
            good = (ok.flatten() == 1) & (ok2.flatten() == 1) & (np.linalg.norm(back - cur_pts, axis=2).flatten() < 0.7)
            xy = nxt.reshape(-1, 2).astype(int)
            inside = (xy[:, 0] >= 0) & (xy[:, 0] < gray.shape[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < gray.shape[0])
            good &= inside
            good[inside] &= mask[xy[inside, 1], xy[inside, 0]] > 0  # drop points a player walked over
            ref_pts, cur_pts = ref_pts[good], nxt[good]
        H, inliers = (None, 0)
        if ref_pts is not None and len(ref_pts) >= 15:
            fit = fit_perspective if clip.stem.startswith("side_") else fit_zoom_shift
            H, inliers = fit(ref_pts, cur_pts)
        to_first = ref_to_first @ np.linalg.inv(H) if H is not None and inliers >= 12 else None
        if to_first is not None and Hs:
            step = np.linalg.inv(Hs[-1]) @ to_first  # this frame vs last frame
            if corner_jump(step, gray.shape) > 60:
                to_first = None  # impossible jump for one frame: don't trust it
        if to_first is None:  # keep the camera moving the way it was
            to_first = Hs[-1] @ (np.linalg.inv(Hs[-2]) @ Hs[-1]) if len(Hs) > 1 else np.eye(3)
            ref_pts = None  # and pick fresh field points
        to_first = np.array(to_first)
        Hs.append(to_first)
        if ref_pts is None or len(ref_pts) < max(25, 0.5 * ref_count):  # lost half: new reference here
            ref_to_first = to_first
            pts = cv2.goodFeaturesToTrack(gray, 500, 0.02, 10, mask=mask, blockSize=7)
            ref_pts = cur_pts = pts if pts is not None else np.zeros((0, 1, 2), np.float32)
            ref_count = len(ref_pts)
        prev = gray
    Hs = np.array(Hs)
    np.save(path, Hs)
    return Hs


def camera_check(clip, Hs):
    """Blend frame 1 with later frames warped back onto it. Sharp, single yard lines = camera fix works."""
    imgs = list(frames(clip))
    first = imgs[0]
    tiles = []
    for t in (len(imgs) // 3, 2 * len(imgs) // 3, len(imgs) - 1):
        warped = cv2.warpPerspective(imgs[t], Hs[t], (first.shape[1], first.shape[0]))
        tiles.append(cv2.addWeighted(first, 0.5, warped, 0.5, 0))
    cv2.imwrite(str(OUT / f"{clip.stem}_check.jpg"), np.hstack([cv2.resize(t, (640, 360)) for t in tiles]))


# ---------- 3. render ----------

def warp(pts, H):
    pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2) if len(pts) else np.zeros((0, 2))


def smooth(pts, k=9):
    """Moving average: takes out the wobble from legs moving inside the box."""
    pts = np.asarray(pts, float)
    if len(pts) < k:
        return pts
    pad = np.vstack([np.repeat(pts[:1], k // 2, 0), pts, np.repeat(pts[-1:], k // 2, 0)])
    kernel = np.ones(k) / k
    return np.c_[np.convolve(pad[:, 0], kernel, "valid"), np.convolve(pad[:, 1], kernel, "valid")]


def render(clip, raw, Hs):
    info = sv.VideoInfo.from_video_path(str(clip))
    trail_len = int(info.fps * 3)
    boxes_ann = sv.BoxAnnotator(thickness=1)
    labels_ann = sv.LabelAnnotator(text_scale=0.35, text_thickness=1, text_padding=2)
    tracks = {}
    with sv.VideoSink(str(OUT / f"{clip.stem}.mp4"), info) as sink:
        for n, frame in enumerate(frames(clip)):
            rows = raw[n]
            ids = np.array([r[0] for r in rows], int)
            xyxy = np.array([r[1:5] for r in rows], float).reshape(-1, 4)
            det = sv.Detections(xyxy=xyxy, tracker_id=ids, class_id=np.zeros(len(ids), int))
            feet = warp(np.c_[(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]], Hs[n])
            for tid, (fx, fy) in zip(ids, feet):
                tracks.setdefault(int(tid), []).append([n, round(float(fx), 1), round(float(fy), 1)])
            out = frame.copy()
            to_cur = np.linalg.inv(Hs[n])
            for tid in ids:
                hist = smooth([p[1:] for p in tracks[int(tid)] if p[0] > n - trail_len])
                if len(hist) > 1:
                    color = sv.ColorPalette.DEFAULT.by_idx(int(tid)).as_bgr()
                    cv2.polylines(out, [warp(hist, to_cur).astype(np.int32)], False, color, 2, cv2.LINE_AA)
            out = boxes_ann.annotate(out, det)
            out = labels_ann.annotate(out, det, labels=[f"P{t}" for t in ids])
            sink.write_frame(out)
    (OUT / f"{clip.stem}.json").write_text(json.dumps(
        {"fps": info.fps, "size": [info.width, info.height], "frames": info.total_frames,
         "to_first": Hs.round(6).tolist(), "tracks": tracks}))
    full = sum(len(v) > 0.9 * info.total_frames for v in tracks.values())
    per_frame = np.median([len(r) for r in raw])
    print(f"{clip.name}: {len(tracks)} IDs, {full} followed for the whole clip, ~{per_frame:.0f} people per frame")


def run(clip):
    raw = detect(clip)
    Hs = camera(clip, raw)
    camera_check(clip, Hs)
    render(clip, raw, Hs)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        run(Path(c))
