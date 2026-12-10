"""Make the short README demo: raw film -> tracked + top-down -> the playbook page.

Run:  ~/.venvs/playbook-tracker/bin/python src/make_demo_video.py side_01
Out:  pictures/demo.mp4 (1280x720) and pictures/demo.gif (small, plays inline on GitHub)
"""
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
PIC = ROOT / "pictures"
PIC.mkdir(exist_ok=True)
W, H, FPS = 1280, 720, 24
BAR = 64
FONT = "/System/Library/Fonts/Helvetica.ttc"


def caption(img, text):
    """White bar at the bottom with one line of text."""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    d.rectangle([0, H - BAR, W, H], fill=(255, 255, 255))
    d.rectangle([0, H - BAR, 6, H], fill=(242, 86, 15))
    d.text((28, H - BAR + 18), text, font=ImageFont.truetype(FONT, 26), fill=(22, 24, 27))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def fit(frame):
    """Letterbox any frame into W x (H - BAR)."""
    h, w = frame.shape[:2]
    s = min(W / w, (H - BAR) / h)
    small = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    out = np.full((H, W, 3), 255 if frame.mean() > 200 else 14, np.uint8)
    y, x = (H - BAR - small.shape[0]) // 2, (W - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


def clip_frames(path, start, secs):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    for k in range(int(secs * FPS)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((start + k / FPS) * fps))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    return frames


def main(stem):
    import json
    play = json.loads((ROOT / "output" / "plays" / f"{stem}.json").read_text())
    snap = json.loads((ROOT / "output" / "formations" / f"{stem}.json").read_text())["snap_s"]
    name = play["formation"] + (f", {play['motion']}" if play.get("motion") else "")
    parts = [
        (clip_frames(ROOT / "clips" / f"{stem}.mp4", max(snap - 3, 0), 2.5), "1   Drop in sideline film"),
        (clip_frames(ROOT / "output" / "field" / f"{stem}_side_by_side.mp4", max(snap - 1.5, 0), 7),
         "2   Every player tracked and mapped onto a top-down field"),
        ([cv2.imread(str(ROOT / "output" / "plays" / f"{stem}.png"))] * int(3.5 * FPS),
         f"3   Named and drawn as a playbook page: {name}"),
    ]
    out = PIC / "demo.mp4"
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    p = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "26", "-pix_fmt", "yuv420p",
                          "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    for frames, text in parts:
        for f in frames:
            p.stdin.write(caption(fit(f), text).tobytes())
    p.stdin.close()
    p.wait()
    gif = PIC / "demo.gif"
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(out), "-vf",
                    "fps=10,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
                    str(gif)], check=True)
    print(out, out.stat().st_size // 1024, "KB;", gif, gif.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "side_01")
