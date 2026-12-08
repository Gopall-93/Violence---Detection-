"""
Evaluate the live pipeline of ../app.py on real CCTV fight footage.

Dataset: "Surveillance Camera Fight Dataset" (Aktı, Tataroğlu, Ekenel,
IPTA 2019; MIT licence) — 150 fight + 150 non-fight 2-second clips from
surveillance cameras. https://github.com/seymanurakti/fight-detection-surv-dataset
It is NOT part of RWF-2000 (the training set), so this is held-out data.

Each clip is replayed through the SAME logic as LiveDetector, driven by
video time instead of the wall clock (deterministic and faster than real
time). Uses app.py's own model loading, preprocessing, thresholds and
constants; app.py is not modified.

  YOLO gate every YOLO_INTERVAL_SEC (person class, YOLO_CONF), held open
  PERSON_HOLD_SEC -> X3D-M on the last CHUNK_DURATION_SEC every
  X3D_STRIDE_SEC -> alert if one window > EARLY_EXIT_THRESHOLD or
  CONFIRM_WINDOWS consecutive windows >= VIOLENCE_THRESHOLD.

Clips are only 2 s long (shorter than the 3 s window), so the minimum
window span is relaxed to 90 % of the clip and one final window is scored
at the end of the clip if none ran — the same idea as app.py's final
short chunk in file mode. On continuous CCTV this never matters.

Also reported: "model only" (X3D on the whole clip, no YOLO gate), which
separates classifier errors from gatekeeper misses.

Run:  D:\\FYP\\.venv\\Scripts\\python.exe evaluate_dataset.py [--limit N]
"""

import argparse
import csv
import io
import os
import sys
import time
import urllib.request
import zipfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import app  # noqa: E402  (unchanged main app)

DATA_DIR = os.path.join(HERE, "data")
DATASET_DIR = os.path.join(DATA_DIR, "fight-detection-surv-dataset-master")
DATASET_ZIP = ("https://github.com/seymanurakti/fight-detection-surv-dataset/"
               "archive/refs/heads/master.zip")
RESULTS_DIR = os.path.join(HERE, "results")
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".mpg", ".webm")


# ----------------------------------------------------------------------
# data
# ----------------------------------------------------------------------

def ensure_dataset():
    if os.path.isdir(DATASET_DIR):
        return
    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"Downloading dataset (~90 MB) from GitHub…")
    req = urllib.request.Request(DATASET_ZIP, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=300) as r:
        blob = r.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for member in z.namelist():           # guard against path traversal
            target = os.path.realpath(os.path.join(DATA_DIR, member))
            if not target.startswith(os.path.realpath(DATA_DIR)):
                raise RuntimeError(f"Unsafe path in zip: {member}")
        z.extractall(DATA_DIR)
    print("Dataset ready:", DATASET_DIR)


def list_clips():
    clips = []
    for folder, label in (("fight", 1), ("noFight", 0)):
        d = os.path.join(DATASET_DIR, folder)
        for name in sorted(os.listdir(d)):
            if name.lower().endswith(VIDEO_EXT):
                clips.append((os.path.join(d, name), label))
    return clips


def read_clip(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 120 else 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, fps


# ----------------------------------------------------------------------
# simulated live pipeline (mirrors app.LiveDetector)
# ----------------------------------------------------------------------

def run_clip(frames_bgr, fps, x3d, yolo):
    n = len(frames_bgr)
    duration = n / fps
    rgb256 = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), app.FRAME_SIZE)
              for f in frames_bgr]
    times = np.arange(n) / fps
    min_span = min(app.MIN_WINDOW_SEC, 0.9 * duration)

    last_yolo = last_x3d = -1e9
    last_person = -1e9
    gate_open = False
    yolo_checks = people_seen = 0
    probs, window_times, gated_frames = [], [], 0
    consec = 0
    alert = False
    alert_t = None

    def score_window(t):
        sel = [rgb256[i] for i in range(n) if t - app.CHUNK_DURATION_SEC <= times[i] <= t]
        if len(sel) < app.NUM_FRAMES:
            idx = np.linspace(0, len(sel) - 1, app.NUM_FRAMES).astype(int)
        else:
            idx = np.linspace(0, len(sel) - 1, app.NUM_FRAMES).astype(int)
        return app.classify_tensor(x3d, app.frames_to_tensor([sel[i] for i in idx]))

    for i in range(n):
        t = times[i]
        if t - last_yolo >= app.YOLO_INTERVAL_SEC:
            last_yolo = t
            res = yolo(frames_bgr[i], classes=[0], conf=app.YOLO_CONF,
                       verbose=False, device=app.DEVICE)
            yolo_checks += 1
            if len(res[0].boxes):
                last_person = t
                people_seen += 1
            gate_open = t - last_person <= app.PERSON_HOLD_SEC
        if not gate_open:
            gated_frames += 1

        if gate_open and t - last_x3d >= app.X3D_STRIDE_SEC and t >= min_span:
            last_x3d = t
            p = score_window(t)
            probs.append(p)
            window_times.append(t)
            consec = consec + 1 if p >= app.VIOLENCE_THRESHOLD else 0
            if not alert and (p > app.EARLY_EXIT_THRESHOLD or consec >= app.CONFIRM_WINDOWS):
                alert, alert_t = True, t

    # final window at clip end (short clips) if the gate was open and the
    # last window does not already cover the end
    end_t = times[-1]
    if gate_open and (not window_times or end_t - window_times[-1] >= 0.5):
        p = score_window(end_t)
        probs.append(p)
        window_times.append(end_t)
        consec = consec + 1 if p >= app.VIOLENCE_THRESHOLD else 0
        if not alert and (p > app.EARLY_EXIT_THRESHOLD or consec >= app.CONFIRM_WINDOWS):
            alert, alert_t = True, end_t

    # model only: whole clip, no gate (classifier in isolation)
    idx = np.linspace(0, n - 1, app.NUM_FRAMES).astype(int)
    model_only = app.classify_tensor(x3d, app.frames_to_tensor([rgb256[i] for i in idx]))

    return {
        "duration": round(duration, 2),
        "fps": round(fps, 1),
        "yolo_checks": yolo_checks,
        "person_detected": people_seen > 0,
        "windows": len(probs),
        "max_prob": round(max(probs), 4) if probs else 0.0,
        "probs": " ".join(f"{p:.3f}" for p in probs),
        "alert": alert,
        "alert_t": round(alert_t, 2) if alert_t is not None else "",
        "model_only_prob": round(model_only, 4),
        "bypassed_pct": round(100 * gated_frames / n, 1),
    }


# ----------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------

def metrics(y, pred):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp = int((y & pred).sum()); tn = int((~y & ~pred).sum())
    fp = int((~y & pred).sum()); fn = int((y & ~pred).sum())
    acc = (tp + tn) / max(1, len(y))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    far = fp / max(1, fp + tn)
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, accuracy=acc, precision=prec,
                recall=rec, f1=f1, false_alarm_rate=far)


def auc(y, scores):
    y = np.asarray(y, bool); s = np.asarray(scores, float)
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def fmt(name, m):
    return (f"{name:<38} acc {m['accuracy']*100:5.1f}%  prec {m['precision']*100:5.1f}%  "
            f"recall {m['recall']*100:5.1f}%  F1 {m['f1']*100:5.1f}%  "
            f"false-alarm {m['false_alarm_rate']*100:5.1f}%   "
            f"[TP {m['tp']} FP {m['fp']} TN {m['tn']} FN {m['fn']}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="clips per class (0 = all)")
    a = ap.parse_args()

    ensure_dataset()
    clips = list_clips()
    if a.limit:
        clips = [c for c in clips if c[1] == 1][: a.limit] + \
                [c for c in clips if c[1] == 0][: a.limit]
    print(f"{len(clips)} clips  ({sum(l for _, l in clips)} fight / "
          f"{sum(1 - l for _, l in clips)} non-fight)   device: {app.DEVICE}")

    x3d = app.load_model(app.resolve_weights(app.X3D_WEIGHTS))
    yolo = app.YOLO(app.resolve_weights(app.YOLO_WEIGHTS))
    app.classify_tensor(x3d, app.frames_to_tensor(
        [np.zeros((*app.FRAME_SIZE, 3), np.uint8)] * app.NUM_FRAMES))  # warm-up

    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    t0 = time.time()
    for k, (path, label) in enumerate(clips, 1):
        frames, fps = read_clip(path)
        if len(frames) < 8:
            print(f"  skip (unreadable): {path}")
            continue
        r = run_clip(frames, fps, x3d, yolo)
        r.update(clip=os.path.relpath(path, DATASET_DIR), label="fight" if label else "noFight")
        rows.append(r)
        if k % 25 == 0 or k == len(clips):
            print(f"  {k}/{len(clips)}  ({time.time() - t0:.0f}s)")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(RESULTS_DIR, f"per_clip_{stamp}.csv")
    cols = ["clip", "label", "duration", "fps", "person_detected", "yolo_checks",
            "bypassed_pct", "windows", "probs", "max_prob", "alert", "alert_t",
            "model_only_prob"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r[c] for c in cols})

    y = [r["label"] == "fight" for r in rows]
    lines = []
    out = lines.append
    out("=" * 118)
    out("CCTV evaluation — Surveillance Camera Fight Dataset (held-out, not RWF-2000)")
    out(f"clips: {len(rows)} ({sum(y)} fight / {len(y) - sum(y)} non-fight)   "
        f"device: {app.DEVICE}   time: {time.time() - t0:.0f}s")
    out("=" * 118)
    out(fmt("Live system: ALERT raised", metrics(y, [r["alert"] for r in rows])))
    out(fmt(f"Live system: any window >= {app.VIOLENCE_THRESHOLD:.2f}",
            metrics(y, [r["max_prob"] >= app.VIOLENCE_THRESHOLD for r in rows])))
    out(fmt(f"X3D only (no YOLO gate) >= {app.VIOLENCE_THRESHOLD:.2f}",
            metrics(y, [r["model_only_prob"] >= app.VIOLENCE_THRESHOLD for r in rows])))
    out(f"ROC-AUC  live max score: {auc(y, [r['max_prob'] for r in rows]):.3f}    "
        f"X3D only: {auc(y, [r['model_only_prob'] for r in rows]):.3f}")

    fights = [r for r in rows if r["label"] == "fight"]
    no_person = [r for r in fights if not r["person_detected"]]
    out(f"YOLO gate missed people in {len(no_person)}/{len(fights)} fight clips "
        f"(X3D never ran on them)")
    out(f"Avg frames bypassed by gate: fight {np.mean([r['bypassed_pct'] for r in fights]):.1f}%   "
        f"non-fight {np.mean([r['bypassed_pct'] for r in rows if r['label'] == 'noFight']):.1f}%")
    out("")
    out("Threshold sweep on live max score (what a sensitivity slider would do):")
    out(f"  {'thr':>5} {'acc':>7} {'prec':>7} {'recall':>7} {'F1':>7} {'false-alarm':>12}")
    for thr in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85):
        m = metrics(y, [r["max_prob"] >= thr for r in rows])
        out(f"  {thr:5.2f} {m['accuracy']*100:6.1f}% {m['precision']*100:6.1f}% "
            f"{m['recall']*100:6.1f}% {m['f1']*100:6.1f}% {m['false_alarm_rate']*100:11.1f}%")
    out("")
    out(f"Per-clip results: {csv_path}")

    report = "\n".join(lines)
    print(report)
    with open(os.path.join(RESULTS_DIR, f"summary_{stamp}.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
