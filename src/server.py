"""The dashboard's local server. Only listens on this Mac (127.0.0.1); nothing is uploaded anywhere.

Run:  ~/.venvs/playbook-tracker/bin/python src/server.py
Open: http://127.0.0.1:8765

  GET  /                 the dashboard (dashboard/index.html)
  POST /api/upload?name= the film's bytes; starts a job
  GET  /api/jobs         progress of every job this session
  GET  /api/plays        every processed play, newest first
  GET  /files/output/... result files (videos support seeking)
"""
import json
import queue
import shutil
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "dashboard"
OUTPUT = ROOT / "output"
PORT = 8765
MAX_BYTES = 4 * 1024 ** 3
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css", ".js": "text/javascript",
         ".json": "application/json", ".png": "image/png", ".jpg": "image/jpeg", ".mp4": "video/mp4",
         ".svg": "image/svg+xml", ".woff2": "font/woff2"}

jobs, work = {}, queue.Queue()


def worker():
    while True:
        job_id, film = work.get()
        job = jobs[job_id]
        try:
            pipeline.process_film(film, job)
        except Exception as e:
            job.update(state="failed", note=f"Processing stopped: {e}"[:200])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path):
        if not path.is_file():
            return self.send_error(404)
        size = path.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            a, _, b = rng[6:].partition("-")
            start = int(a) if a else max(size - int(b), 0)
            end = int(b) if a and b else size - 1
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", TYPES.get(path.suffix, "application/octet-stream"))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)

    def do_GET(self):
        url = urlparse(self.path)
        p = unquote(url.path)
        if p in ("/", "/index.html"):
            return self.send_file(WEB / "index.html")
        if p.startswith("/dashboard/"):
            f = (WEB / p[len("/dashboard/"):]).resolve()
            return self.send_file(f) if f.is_relative_to(WEB) else self.send_error(403)
        if p.startswith("/files/output/"):
            f = (ROOT / p[len("/files/"):]).resolve()
            return self.send_file(f) if f.is_relative_to(OUTPUT) else self.send_error(403)
        if p == "/api/jobs":
            return self.send_json(sorted(jobs.values(), key=lambda j: -j["started"]))
        if p == "/api/plays":
            out = [json.loads(f.read_text()) for f in pipeline.PLAYS.glob("*.json")]
            return self.send_json(sorted(out, key=lambda x: (-x.get("made", 0), x["id"])))
        self.send_error(404)

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/api/upload":
            return self.send_error(404)
        name = parse_qs(url.query).get("name", ["film.mp4"])[0]
        length = int(self.headers.get("Content-Length", 0))
        if not 0 < length <= MAX_BYTES:
            return self.send_json({"error": "The file is empty or larger than 4 GB."}, 400)
        if Path(name).suffix.lower() not in (".mp4", ".mov", ".m4v", ".mkv", ".avi"):
            return self.send_json({"error": "Upload a video file: mp4, mov, m4v, mkv or avi."}, 400)
        job_id = uuid.uuid4().hex[:8]
        film = pipeline.UPLOADS / f"film_{job_id}{Path(name).suffix.lower()}"
        with open(film, "wb") as f:
            left = length
            while left > 0:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        jobs[job_id] = {"id": job_id, "name": name, "started": time.time(), "state": "queued",
                        "note": "Waiting to start", "plays": [], "skipped": [], "total": 0, "done": 0,
                        "current": None, "stage": None, "stages": pipeline.STAGES}
        work.put((job_id, film))
        self.send_json(jobs[job_id], 201)


if __name__ == "__main__":
    shutil.os.chdir(ROOT)
    threading.Thread(target=worker, daemon=True).start()
    print(f"Playbook Tracker dashboard: http://127.0.0.1:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
