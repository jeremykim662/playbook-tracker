# Playbook Tracker: project overview

## Part 1: What it is

**Playbook Tracker turns football game film into a playbook.** You give it sideline film. It finds every player, follows each one through the play, works out where they are on the field in yards, and draws each play the way a coach would: formation, routes, blocks and pre-snap motion, with names football players actually use ("Gun Trips Right, Jet Motion · Smash", "Gun Trips Right · Counter Right").

**Who it's for.** High school and college coaches and players who scout an opponent by watching film. Today that means pausing, rewinding and drawing plays by hand. This does the drawing and the naming automatically.

**What you get from one film:**
- A tracking video: every player boxed with an ID and a trail, next to a top-down view of the field with moving dots.
- A playbook page for every play, in standard playbook notation (O for offense, X for defense, arrows for routes, T-bars for blocks, dashed arrows for motion).
- The play's name: formation, motion, and either the pass concept or the run scheme.
- A local dashboard: drop in a video, watch it process, browse the plays.

**How it works, in five steps:**
1. **Find players:** a neural network finds every person in every frame, and a tracker keeps the same ID on each one.
2. **Measure the field:** the yard lines and hash marks are used as a ruler to turn pixels into yards. No clicking needed.
3. **Top-down view:** every player's path becomes a path in yards on a bird's-eye field.
4. **Teams and snap:** jersey colours split the two teams. The snap is the moment everyone starts moving. Then the code works out which team has the ball.
5. **Playbook:** players are sorted into roles (linemen, QB, backs, receivers), and the formation, routes, motion and concept or run scheme are named. Then the play is drawn with clean, textbook spacing.

**Where it stands (December 2026):**
- Works end to end on NFL All-22 sideline film: 6 plays processed, including one uploaded through the dashboard that it had never seen before.
- The field measurement is accurate to about 1–2 inches.
- The play names have **not yet** been checked against what the teams actually called. That is the next validation step.
- Next: a scouting report that finds an opponent's tendencies (what they run from each formation, tells, repeated plays) across 50+ plays.

---

## Part 2: Technical deep dive

### 2.1 Pipeline architecture

A five-stage computer vision pipeline in Python, each stage caching its output to disk (JSON / NumPy), so later stages re-run in seconds without repeating detection.

```
video ──► shot segmentation ──► sideline-view filter
             │
             ▼  (per play)
   detection + multi-object tracking (YOLO11 + ByteTrack)
             │
   camera-motion compensation (KLT optical flow + RANSAC homography)
             │
   automatic field registration (pixels → yards, from yard lines and hash marks)
             │
   trajectories in field coordinates (stitched, smoothed)
             │
   team clustering (k-means on jersey hue) + snap detection + offense/defense inference
             │
   role assignment → formation / route / concept / run-scheme recognition
             │
   canonical "textbook" layout + rendering (playbook page, top-down animation)
```

Libraries: Ultralytics (YOLO11, ByteTrack), OpenCV, NumPy, scikit-learn, Supervision, Matplotlib, Pillow, FFmpeg. It runs on an Apple Silicon MacBook using the Metal (MPS) GPU backend.

### 2.2 Film ingest and shot segmentation

- **Camera-cut detection:** each frame is downscaled to 160×90 and turned into a 32×32 hue–saturation histogram. A cut is declared where the **Bhattacharyya distance** between consecutive histograms exceeds 0.35, with a 1-second refractory period. On a 10-minute coaches' film this found 34 shots.
- **View classification without a trained classifier:** a shot is kept only if the field-registration stage (2.5) can find at least 30 geometric correspondences in its first frame. Sideline shots give 37–55, while end-zone shots, replays and close-ups give about 20 or fail. It classified all 13 test shots correctly. The slow tracking stage never runs on a shot that can't be measured.

### 2.3 Player detection and multi-object tracking

- **Detector:** YOLO11m (Ultralytics), COCO person class, run at 1280 px input with a low confidence floor (0.1), so small, distant and partly hidden players are still found. A test at 1920 px found the same number of players, which shows the remaining misses come from camera framing, not resolution.
- **Tracker:** **ByteTrack**, a two-stage association. High-confidence detections (≥0.25) are matched first, then low-confidence ones (≥0.1) are used to rescue tracks through occlusion. Settings: a 90-frame (1.5 s) track buffer, an IoU match threshold of 0.85, and fused detection scores.
- **Track stitching:** when an ID breaks inside a pile, the code glues on the new ID that starts within 0.5 s and 2.5 yd of where the old one ended.

### 2.4 Camera-motion compensation

The camera pans, tilts and zooms during every play, so raw pixel trails are meaningless. Every frame is registered back to the clip's first frame:

- **Feature tracking on the field only:** Shi–Tomasi corners (up to 500) are tracked with **pyramidal Lucas–Kanade optical flow** (21×21 window, 3 pyramid levels). Player bounding boxes are masked out with padding, so moving players never pull on the camera estimate.
- **Forward–backward consistency check:** each point is tracked forward and back again, and dropped if it doesn't return within 0.7 px.
- **Keyframe-referenced fitting to stop drift:** each frame is fitted directly against a reference keyframe rather than chained frame to frame, so errors don't add up. A new keyframe is taken only when fewer than half its features survive.
- **Motion model chosen by geometry:**
  - **Sideline view:** a full 8-degree-of-freedom **projective homography** via RANSAC. The field is a plane, so a homography is exact for any pan, tilt or zoom.
  - **End-zone view:** a constrained 3-DOF zoom + translation model with a custom 2-point RANSAC and least-squares refinement. The full model over-fitted there, producing a fake 15° rotation.
- **Plausibility gate:** if a frame's estimate moves the image corners more than 60 px in one frame, it is rejected and the camera keeps its previous velocity (constant-velocity extrapolation).
- **Validation:** "camera check" images blend frame 1 with later frames warped back onto it. On sideline film, yard lines and numbers stay single and sharp through the whole clip, including the zoom-in at the end.

### 2.5 Automatic field registration (pixels to yards)

No manual point-clicking. The field's own paint is the calibration target:

1. **White-paint segmentation** in HSV space (low saturation, high value), with player boxes removed.
2. **Yard lines:** the probabilistic **Hough transform** finds long, steep segments. These are clustered by their intercept at mid-height and refit by **total least squares (SVD)** on every paint pixel within 3 px of the line.
3. **Hash marks:** **connected-component analysis** isolates the small 1-yard dashes. Two **RANSAC line fits** find the two hash rows.
4. **Known geometry:** yard lines every 5 yd; NFL hash rows 70 ft 9 in from the sideline and 18 ft 6 in apart.
5. **Two-pass homography:**
   - An initial fit from the yard-line × hash-row intersections.
   - Each of the 1-yard dashes is projected, snapped to the nearest whole yard, and added as a correspondence.
   - A final RANSAC fit with a 0.3-yard threshold.
- **Accuracy:** 33–55 correspondences per clip and a **median reprojection error of 0.02–0.05 yd (about 1–2 inches)** across all 5 test clips. A top-down warp of each first frame is saved, so the result can be checked by eye.

### 2.6 Trajectories

- **Position point:** the centre of the bottom edge of each player's box (his feet). It is moved into first-frame pixels (2.4) and then into field yards (2.5).
- **Smoothing:** a centred moving average (window 9 frames, about 0.15 s) removes leg-swing jitter without lagging the path.
- **Filtering:** people off the field (sideline staff) and tracks shorter than half a second are dropped.
- Output: every player as a time series of (frame, yards along the field, yards across the field).

### 2.7 Team identification (unsupervised)

- **Jersey feature:** from the upper-body crop, grass pixels are removed by hue range. The jersey colour is taken as the **circular mean of hue** (as cos/sin, so red at 0° and 180° aren't averaged into cyan), weighted by the share of saturated pixels. White jerseys score near zero, red ones high.
- **Clustering:** per-track medians over the second before the snap, grouped with **k-means (k = 2)**. Tracks far from both centres (over 3× the median distance) are flagged "unsure".
- **Rule-based resolution of unsure players:** a red jersey in shadow can look washed out, so position decides. No defender can line up in the offense's backfield, and anyone more than 9 yd behind the line is assumed to be the umpire.
- Result: correct team labels on all 6 plays, including one where the other team (white jerseys) had the ball.

### 2.8 Snap detection, offense and line of scrimmage

- **Snap:** the first moment when the **median speed of all players** passes 1.5 yd/s and stays there for 0.25 s, then traced back to the start of the movement (below 0.6 yd/s). Pre-snap motion by one player doesn't trigger it, because it's a median.
- **Which team has the ball:** comparing depth distributions. The defense has safeties 10+ yd off the ball, while the offense's deepest player is a running back at about 7 yd.
- **Direction and line of scrimmage:** the attack direction comes from the two teams' positions, and the line of scrimmage is the offense's front edge.
- **Ball location:**
  - The centre of the densest lineman cluster (a density count within 4 yd).
  - Then a **QB-alignment correction:** if nobody in the backfield is within 1.5 yd of that estimate but a shotgun QB stands directly behind another lineman, the ball is moved there.

### 2.9 Role assignment

Positions are converted into a standard playbook frame (ball at x = 0, line of scrimmage at y = 0, offense facing up), and roles are assigned by football rules:

- **Center:** the front-most player over the ball.
- **Offensive line:** players on the line inside the tackle box (±4.2 yd).
- **QB:** under center or shotgun. A player one step behind the center is only called an under-center QB when all five linemen are already found. Otherwise he's a lineman the tracker separated from the clump, and the deeper player over the ball is the QB.
- **Backs:** backfield players near the ball, or wider but too deep to be a receiver.
- **Receivers:** everyone else.

### 2.10 Formation recognition

A small grammar over the role layout:
- **QB alignment:** under center, Pistol or Shotgun.
- **Backfield:** I-Form, **Strong I / Weak I** (fullback offset to or away from the receiver strength), Split Backs, Singleback, Empty.
- **Receivers:** Pro (tight end + flanker), Twins, Doubles (2×2), Trips, **Bunch** (three within 4.5 yd), Quads, each with its strong side (Right/Left).
- Formations are named from where players lined up **before** motion, the way coaches name them.

### 2.11 Route recognition

- Each route (the first 3 s after the snap, sampled at 10 Hz) is simplified with the **Ramer–Douglas–Peucker** algorithm (0.75 yd tolerance), keeping only the breaks in the route.
- Turned to the receiver's own side, so "toward his sideline" means the same thing on both sides of the field.
- Classified into the route tree from the length and direction of each leg: **Go/Seam, Slant, Out, In/Dig, Post, Corner, Curl, Hitch, Comeback, Stick, Drag, Flat, Wheel, Angle, Bubble**. Receivers are numbered outside-in (#1, #2, #3) per side, like a coach's call sheet.

### 2.12 Pass-concept and run-scheme recognition

- **Pass concepts** are matched from route combinations by receiver number and side: **Smash** (#1 Hitch + #2 Corner), **Mesh** (crossing drags), **Texas** (RB angle), **Dagger** (#2 Seam + #1 Dig), **Four Verticals, Stick, Flood, Curl-Flat, Slant-Flat, Levels, Bubble Screen**. When no textbook concept matches, the route combination is listed.
- **Run vs pass:** in pass protection the offensive line drops back; on a run it drives forward. A net forward movement of 0.7 yd or more means a run.
- **Run scheme:**
  - The ball carrier is the back or QB whose path crosses the line of scrimmage.
  - A lineman moving more than 2.5 yd sideways is **pulling**. With a pull, it's **Power**, or **Counter** if the ball carrier's first step goes the opposite way.
  - Otherwise, where the carrier crosses the line decides: **Inside Zone** (within 3 yd of the ball), **Outside Zone** (within 7 yd) or **Sweep**.

### 2.13 Pre-snap motion

- Measured with **displacement, not speed**, so a slow walk across the formation still counts: from the last moment a player was within 0.7 yd of his starting spot to the first moment he reached his snap spot, needing at least 2.5 yd of sideways travel.
- Classified as **Jet** (comes across the formation near the line), **Across** (behind the QB), **Motion In** or **Motion Out**.

### 2.14 Canonical "textbook" layout

Tracked positions are noisy (bunched linemen, a receiver at 11.3 yd instead of a clean split), so each play is redrawn with ideal spacing while keeping what actually happened:
- **Template positions by role:** linemen 1.6 yd apart; QB at 2 yd (under center), 4 yd (Pistol) or 5 yd (Shotgun); backs at standard depths; tight end at 4.8 yd; slots at 9 and 13 yd; wide receivers at 18 yd.
- **Route shapes kept** by moving each path to the clean starting spot.
- **Motion paths bent** with an offset that fades linearly from the clean starting spot to the player's real spot at the snap, so the route still starts where it really began.
- **Missing linemen filled in** with copies of the nearest lineman's block.
- **Defense spread out** by iterative pairwise repulsion, with defensive linemen kept on the line, so X's never overlap.
- **Drawn like a coach would:** short straight T-bar blocks on runs, no QB dropback lines, and run vs pass decided once at the snap and reused for the drawing.

### 2.15 Rendering and outputs

- Playbook pages in Matplotlib, in standard notation (O / X / square center, arrowheads, T-bar blocks, dashed motion arrows).
- A top-down field animation in OpenCV, with 3-second trails.
- A side-by-side tracking video encoded to H.264 with FFmpeg.

### 2.16 Dashboard and system design

- **Local web app** on Python's standard-library `ThreadingHTTPServer`, listening only on localhost, so film never leaves the machine.
- **Background job queue:** one worker thread processes uploads in order, publishes progress per play and per stage, and skips a failing play without stopping the film.
- **Streaming uploads** (up to 4 GB) written to disk in chunks; **HTTP range requests** so videos can be scrubbed; **path-traversal protection** on file serving.
- **Front end:** one HTML/CSS/JS page with no framework. Drag-and-drop upload with upload progress, live job polling, a play library, tabbed views (tracking video, snap check, field check) and the playbook page with a route table.
- Responsive down to phone width, keyboard accessible (skip link, focus rings, ARIA tabs and live regions), and respects reduced-motion settings.

### 2.17 Validation and testing

- **Unit tests** of the naming engine on hand-built plays (Smash, Mesh, Texas, Power), re-run after every rule change to catch regressions.
- **Visual check images at every stage:** camera-registration overlays, top-down field warps, team-coloured snap frames and tracked-vs-clean playbook comparisons. Every rule change was checked against the film, not only the numbers.
- **Measured results:**
  - Field registration within 0.02–0.05 yd.
  - 20–22 of 22 players found at the snap on sideline film, vs 18–21 on the end-zone angle.
  - All 13 test shots sorted correctly into sideline vs end-zone.
  - Correct team split on 6 of 6 plays.

### 2.18 Performance

- About 10 minutes per 12-second play on an Apple Silicon laptop. Detection at 1280 px dominates the time.
- Every stage is cached, so re-running naming and drawing on a processed play takes seconds (6 plays re-rendered in about 45 s).

### 2.19 Known limitations and roadmap

- **Not yet validated against real play calls.** The next step is 20–30 plays with the true formation and concept written down, to measure accuracy.
- Linemen in the pile sometimes merge into one box, and IDs break in crowds.
- The sideline angle is required. Broadcast TV angles are not supported.
- NFL field dimensions are built in; high school hashes need one constant changed.
- No jersey-number reading yet, so players are "P12", not "#85".
- **Scouting report (next):** tendencies by formation, tells (alignment that gives away run vs pass), repeated plays, and the players to watch, with the number of plays behind every claim. It needs 50+ plays and down & distance for each.
