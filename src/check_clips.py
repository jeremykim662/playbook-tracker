"""Step 1 check: list every clip in clips/ and save its first frame to output/.

Run:  ~/.venvs/playbook-tracker/bin/python src/check_clips.py
"""
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / "clips"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

clips = sorted(p for p in CLIPS.iterdir() if p.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"})
if not clips:
    print(f"No clips yet. Put one-play video files in {CLIPS}")

for clip in clips:
    video = cv2.VideoCapture(str(clip))
    fps = video.get(cv2.CAP_PROP_FPS) or 0
    frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, frame = video.read()
    video.release()
    seconds = frames / fps if fps else 0
    print(f"{clip.name}: {w}x{h}, {fps:.0f} fps, {seconds:.1f} s")
    if ok:
        cv2.imwrite(str(OUT / f"{clip.stem}_first_frame.jpg"), frame)
