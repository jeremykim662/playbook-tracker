"""Run the whole pipeline on one uploaded film: split it into plays, then Steps 2-5 on each play.

A film can be one play or a long coaches' film. Long film is cut at every camera cut; a shot is
kept only if it is a sideline view (the field finder can read its yard lines and hash marks),
so end-zone shots, replays and close-ups are skipped before the slow tracking step.

Used by server.py. Can also run alone:
  ~/.venvs/playbook-tracker/bin/python src/pipeline.py clips/side_01.mp4
"""
import json
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import field  # noqa: E402
import plays  # noqa: E402
import snap  # noqa: E402
import topdown  # noqa: E402
import track  # noqa: E402
from playbook.draw import page  # noqa: E402
from playbook.ideal import idealize  # noqa: E402
from playbook.names import name_play, roles, run_scheme  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
UPLOADS = ROOT / "clips" / "uploads"
PLAYS = ROOT / "output" / "plays"
UPLOADS.mkdir(parents=True, exist_ok=True)
PLAYS.mkdir(parents=True, exist_ok=True)
FF = imageio_ffmpeg.get_ffmpeg_exe()

STAGES = ["Find players", "Measure the field", "Top-down view", "Teams and snap", "Playbook"]


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", Path(name).stem.lower()).strip("-")[:40] or "film"


# ---------- split a long film into shots ----------

def shots(film, min_s=6.0, max_s=40.0):
    """(start_s, end_s) of every shot between camera cuts, long enough to hold a play."""
    cap = cv2.VideoCapture(str(film))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cuts, prev, i = [0], None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % 2 == 0:  # every other frame is enough to see a cut
            small = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2HSV)
            h = cv2.normalize(cv2.calcHist([small], [0, 1], None, [32, 32], [0, 180, 0, 256]), None).flatten()
            if prev is not None and cv2.compareHist(prev, h, cv2.HISTCMP_BHATTACHARYYA) > 0.35 and i - cuts[-1] > fps:
                cuts.append(i)
            prev = h
        i += 1
    cuts.append(i)
    return [(a / fps, b / fps) for a, b in zip(cuts, cuts[1:]) if min_s <= (b - a) / fps <= max_s]


def is_sideline(clip):
    """Cheap test before tracking: can the field finder read this shot's first frame?"""
    try:
        n = field.solve(clip, [])[4]  # field points found (yard-line crossings + 1-yard dashes)
    except Exception:
        return False
    return n >= 30  # sideline shots give 37-55; an end-zone shot fooled into a fit gives ~20


def cut(film, a, b, out):
    subprocess.run([FF, "-y", "-loglevel", "error", "-ss", f"{a + 0.2:.2f}", "-i", str(film),
                    "-t", f"{b - a - 0.4:.2f}", "-an", "-c:v", "libx264", "-crf", "18", str(out)], check=True)


# ---------- one play ----------

def side_by_side(clip):
    out = ROOT / "output" / "field" / f"{clip.stem}_side_by_side.mp4"
    subprocess.run([FF, "-y", "-loglevel", "error", "-i", str(ROOT / "output" / "tracked" / f"{clip.stem}.mp4"),
                    "-i", str(ROOT / "output" / "field" / f"{clip.stem}_dots.mp4"),
                    "-filter_complex", "[0:v]fps=30,scale=-2:720[a];[1:v]scale=-2:720[b];[a][b]hstack",
                    "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                   check=True)
    return out


def process_play(clip, on_stage):
    on_stage(0)
    track.run(clip)
    on_stage(1)
    field.run(clip)
    on_stage(2)
    topdown.render(clip, topdown.to_yards(clip))
    video = side_by_side(clip)
    on_stage(3)
    snap.run(clip)
    on_stage(4)
    raw = plays.build(clip)
    at_snap = idealize(raw, tidy=False, premotion=False)
    is_run = run_scheme(at_snap["offense"], roles(at_snap["offense"])) is not None
    ideal = idealize(raw, is_run=is_run)
    ideal["is_run"] = is_run
    title, routes = name_play(at_snap)
    concept = title.partition(" · ")[2]
    diagram = PLAYS / f"{clip.stem}.png"
    page([(ideal["formation"], ideal)], diagram, cols=1)
    info = {
        "id": clip.stem, "made": time.time(),
        "formation": ideal["formation"], "motion": ideal.get("motion"), "concept": concept,
        "kind": "Run" if is_run else "Pass",
        "routes": [{"player": f"P{ideal['offense'][i]['id']}" if ideal["offense"][i].get("id") else "-",
                    "route": r} for i, r in sorted(routes.items(), key=lambda kv: ideal["offense"][kv[0]]["x"])],
        "players": {"offense": len(raw["offense"]), "defense": len(raw["defense"])},
        "files": {"video": f"/files/output/field/{video.name}",
                  "diagram": f"/files/output/plays/{diagram.name}",
                  "snap": f"/files/output/formations/{clip.stem}_snap.jpg",
                  "field": f"/files/output/field/{clip.stem}_topdown.jpg"},
    }
    (PLAYS / f"{clip.stem}.json").write_text(json.dumps(info))
    return info


# ---------- a whole film ----------

def process_film(film, job):
    """job: dict the server reads for progress. Fills job['plays'] as each play finishes."""
    base = slug(job.get("name", film.name))
    job.update(state="splitting", note="Looking for camera cuts")
    cap = cv2.VideoCapture(str(film))
    length = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30)
    spans = [(0.0, length)] if length <= 40 else shots(film)
    clips = []
    for k, (a, b) in enumerate(spans, 1):
        out = UPLOADS / f"side_{base}_{k:02d}.mp4"
        if len(spans) == 1 and length <= 40:
            subprocess.run([FF, "-y", "-loglevel", "error", "-i", str(film), "-an", "-c:v", "libx264",
                            "-crf", "18", str(out)], check=True)
        else:
            cut(film, a, b, out)
        if is_sideline(out):
            clips.append(out)
        else:
            out.unlink()
    job.update(state="running", total=len(clips), done=0,
               note=f"{len(clips)} sideline play{'s' if len(clips) != 1 else ''} found in {len(spans)} shot{'s' if len(spans) != 1 else ''}")
    if not clips:
        job.update(state="failed", note="No sideline view found. Upload a sideline (All-22) angle.")
        return
    for n, clip in enumerate(clips):
        job.update(current=clip.stem, stage=0)
        try:
            info = process_play(clip, lambda s: job.update(stage=s))
            job["plays"].append(info["id"])
        except Exception as e:  # one bad play must not stop the film
            traceback.print_exc()
            job["skipped"].append({"id": clip.stem, "why": str(e)[:160]})
        job.update(done=n + 1)
    job.update(state="done", current=None, stage=None)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        print(process_play(Path(c), lambda s: print("stage", STAGES[s])))
