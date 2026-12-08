"""
Compare all violence models on the CCTV fight dataset (clip level).

  * X3D-M  RWF-2000             (models/rwf_x3d_bestest.pth)
  * X3D-M  RWF-2000 + RLVS      (models/x3dm_rwfrlvs_merged_best.pth)
  * 2s-AGCN bone stream (pose)  (models/bone_agcn_state.pth) with
    YOLOv8n-pose and YOLOv8s-pose keypoints
  * Ensembles (mean probability) of RGB + skeleton

Each model sees the whole 2-second clip, the way it was trained/evaluated
(X3D: 16 uniformly sampled frames; AGCN: 48 uniformly sampled frames).
The AGCN checkpoint stores no label names. Its preprocessing convention
(per-frame person order) and violence class (index 1) were chosen on a
CALIBRATION split (first 30 fight + 30 non-fight clips); all numbers below
are reported on the remaining 240 HELD-OUT clips only.

Run:  D:\\FYP\\.venv\\Scripts\\python.exe evaluate_models.py [--limit N]
"""

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import torch  # noqa: E402
import app  # noqa: E402
import pose_model as P  # noqa: E402
from evaluate_dataset import ensure_dataset, list_clips, read_clip, metrics, auc  # noqa: E402

RESULTS_DIR = os.path.join(HERE, "results")


def x3d_prob(model, frames_bgr):
    import cv2
    idx = np.linspace(0, len(frames_bgr) - 1, app.NUM_FRAMES).astype(int)
    sel = [cv2.resize(cv2.cvtColor(frames_bgr[i], cv2.COLOR_BGR2RGB), app.FRAME_SIZE) for i in idx]
    return app.classify_tensor(model, app.frames_to_tensor(sel))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    ensure_dataset()
    clips = list_clips()
    calib = set([c for c in clips if c[1] == 1][:30] + [c for c in clips if c[1] == 0][:30])
    clips = [c for c in clips if c not in calib]            # held-out only
    if a.limit:
        clips = [c for c in clips if c[1] == 1][: a.limit] + [c for c in clips if c[1] == 0][: a.limit]

    dev = app.DEVICE
    x3d_models = {
        "X3D-M RWF": app.load_model(app.resolve_weights("rwf_x3d_bestest.pth")),
        "X3D-M RWF+RLVS": app.load_model(app.resolve_weights("x3dm_rwfrlvs_merged_best.pth")),
    }
    agcn_path = os.path.join(ROOT, "models", "bone_agcn_state.pth")
    pose = {
        "n": P.PoseViolenceClassifier(agcn_path, os.path.join(ROOT, "models", "yolov8n-pose.pt"), dev),
        "s": P.PoseViolenceClassifier(agcn_path, os.path.join(ROOT, "models", "yolov8s-pose.pt"), dev),
    }

    y, scores = [], {k: [] for k in x3d_models}
    agcn_raw = {k: [] for k in pose}        # P(violence) (None if nobody)
    t0 = time.time()
    for k, (path, label) in enumerate(clips, 1):
        frames, fps = read_clip(path)
        if len(frames) < 8:
            continue
        y.append(label == 1)
        for name, m in x3d_models.items():
            scores[name].append(x3d_prob(m, frames))
        for size, clf in pose.items():
            dets = [clf.detect(f) for f in frames]
            agcn_raw[size].append(clf.predict(dets, frames[0].shape))
        if k % 25 == 0 or k == len(clips):
            print(f"  {k}/{len(clips)}  ({time.time() - t0:.0f}s)", flush=True)

    y = np.array(y)
    lines = []
    out = lines.append
    out("=" * 112)
    out(f"Model comparison — CCTV Fight Dataset, HELD-OUT split ({len(y)} clips, "
        f"{y.sum()} fight / {(~y).sum()} non-fight)   device: {dev}")
    out("=" * 112)

    for size in pose:
        raw = agcn_raw[size]
        no_pose = sum(r is None for r in raw)
        scores[f"AGCN bone (YOLOv8{size}-pose)"] = [0.0 if r is None else r for r in raw]
        out(f"AGCN with YOLOv8{size}-pose: no person found in {no_pose} clips (scored 0 = non-violent)")

    for size in pose:
        a_name = f"AGCN bone (YOLOv8{size}-pose)"
        for x in x3d_models:
            scores[f"Ensemble {x} + AGCN-{size}"] = list(
                (np.array(scores[x]) + np.array(scores[a_name])) / 2)

    out("")
    out(f"{'model':<40} {'AUC':>6} {'acc':>7} {'prec':>7} {'recall':>7} {'F1':>7} "
        f"{'false-alarm':>12}  (threshold 0.50)   best-acc thr")
    for name, s in scores.items():
        s = np.array(s)
        m = metrics(y, s >= 0.5)
        best = max((metrics(y, s >= t)["accuracy"], t) for t in np.arange(0.1, 0.95, 0.05))
        out(f"{name:<40} {auc(y, s):6.3f} {m['accuracy']*100:6.1f}% {m['precision']*100:6.1f}% "
            f"{m['recall']*100:6.1f}% {m['f1']*100:6.1f}% {m['false_alarm_rate']*100:11.1f}%"
            f"   {best[0]*100:5.1f}% @ {best[1]:.2f}")

    report = "\n".join(lines)
    print(report)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(RESULTS_DIR, f"models_{stamp}.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    np.savez(os.path.join(RESULTS_DIR, f"models_{stamp}.npz"), y=y,
             **{k.replace(" ", "_"): np.array(v) for k, v in scores.items()})


if __name__ == "__main__":
    main()
