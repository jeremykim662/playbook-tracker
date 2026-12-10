"""Find the camera cuts in a long film so we can split it into one-play clips.

Coaches film shows each play once or twice (sideline view, end-zone view) with a hard cut
between shots. A cut = the colour histogram jumps a lot from one frame to the next.

Run:  ~/.venvs/playbook-tracker/bin/python src/find_cuts.py clips/raw/<film>.mp4
Out:  output/cuts/segments.txt (start, end, length of every shot)
      output/cuts/sheet.jpg     (middle frame of every shot, numbered)
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "cuts"
OUT.mkdir(parents=True, exist_ok=True)

film = Path(sys.argv[1])
video = cv2.VideoCapture(str(film))
fps = video.get(cv2.CAP_PROP_FPS)


def histogram(frame):
    small = cv2.resize(frame, (160, 90))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


cuts, prev, i = [0], None, 0
while True:
    ok, frame = video.read()
    if not ok:
        break
    h = histogram(frame)
    if prev is not None and cv2.compareHist(prev, h, cv2.HISTCMP_BHATTACHARYYA) > 0.35:
        if i - cuts[-1] > fps:  # ignore cuts less than 1 s apart
            cuts.append(i)
    prev, i = h, i + 1
cuts.append(i)

segments = [(a, b) for a, b in zip(cuts, cuts[1:])]
thumbs = []
with open(OUT / "segments.txt", "w") as f:
    for n, (a, b) in enumerate(segments):
        line = f"{n:3d}  {a / fps:7.1f}s -> {b / fps:7.1f}s  ({(b - a) / fps:4.1f}s)"
        f.write(line + "\n")
        print(line)
        video.set(cv2.CAP_PROP_POS_FRAMES, (a + b) // 2)
        ok, frame = video.read()
        if ok:
            t = cv2.resize(frame, (320, 180))
            cv2.putText(t, str(n), (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            thumbs.append(t)

cols = 6
while len(thumbs) % cols:
    thumbs.append(np.zeros_like(thumbs[0]))
rows = [np.hstack(thumbs[r:r + cols]) for r in range(0, len(thumbs), cols)]
cv2.imwrite(str(OUT / "sheet.jpg"), np.vstack(rows))
print(f"{len(segments)} shots. Sheet: {OUT / 'sheet.jpg'}")
