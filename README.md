# 🏈 Playbook Tracker

**Sideline film in, playbook out.** Give it football game film. It finds every player, follows them through the play, measures the field in yards, and draws each play as a playbook page, named the way coaches name plays.

<p align="center">
  <img src="pictures/demo.gif" width="90%" alt="Raw film, then every player tracked beside a top-down field, then the finished playbook page">
</p>

<p align="center"><a href="pictures/demo.mp4">▶️ Watch the full-quality demo (13 s)</a></p>

---

## ✨ What it does

| | |
|---|---|
| 🎯 **Tracks every player** | Boxes and an ID on each of the 22 players, kept through the whole play while the camera pans and zooms |
| 📐 **Measures the field itself** | Uses the yard lines and hash marks as a ruler. No clicking points. About 1–2 inches of error |
| 🗺️ **Top-down view** | Every player as a moving dot on a bird's-eye field |
| 👕 **Splits the teams** | By jersey colour, then works out who has the ball and when it was snapped |
| 📋 **Names the play** | Formation, motion, routes, and the pass concept or run scheme: *Gun Trips Right, Jet Motion · Smash*, *Gun Trips Right · Counter Right* |
| ✏️ **Draws it like a coach** | O's and X's, routes, blocks and motion with clean textbook spacing |
| 🖥️ **Dashboard** | Drop in a video, watch it process, browse your plays |

<p align="center">
  <img src="pictures/dashboard.jpg" width="90%" alt="The dashboard: play list, film with top-down view, and the playbook page">
</p>

<p align="center">
  <img src="pictures/playbook.png" width="90%" alt="A playbook page with five plays">
</p>

---

## ⚙️ How it works

1. **Find players:** YOLO11 finds every person in every frame; ByteTrack keeps the same ID on each one.
2. **Measure the field:** yard lines and hash marks give the pixels-to-yards conversion; optical flow removes camera movement.
3. **Top-down view:** every player's path becomes a path in yards.
4. **Teams and snap:** jersey colours split the teams; the snap is when everyone starts moving.
5. **Playbook:** players get roles (line, QB, backs, receivers) and the play is named and drawn.

📖 The full technical write-up is in **[PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md)**.

---

## 🚀 Run it

Needs Python 3.12 and a Mac with Apple Silicon (or a computer with an NVIDIA GPU).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/server.py
```

Then open **http://127.0.0.1:8765** and drop in sideline film. The detection model downloads itself the first time. Everything runs on your computer: film never leaves it.

⏱️ About 10 minutes per play on a MacBook.

---

## ⚠️ Limits right now

- Needs the **sideline (All-22) camera angle**. TV broadcast angles don't work.
- Play names have **not yet been checked** against what the teams really called.
- NFL field sizes are built in.
- No jersey numbers yet: players show as P12, not #85.

## 🔜 Next

A **scouting report**: what a team runs from each formation, tells that give away run or pass, repeated plays, and the players to watch.

---

## 🆕 What's new

See **[CHANGELOG.md](CHANGELOG.md)**.

> The demo uses a few seconds of NFL coaches' film to show what the tool does. NFL footage belongs to the NFL; no film is stored in this repo beyond those demo frames.
