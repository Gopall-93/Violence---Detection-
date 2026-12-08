import os
import sys
import time
import zipfile
import json
import shutil
import bisect
import threading
import traceback
from collections import OrderedDict, deque
from datetime import datetime

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import torch
import torch.nn as nn
from ultralytics import YOLO
from PIL import Image, ImageTk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

try:
    import winsound
except ImportError:  # non-Windows
    winsound = None

# ============================================================
# MODEL / PIPELINE CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")                     # loadable weights
ORIGINAL_WEIGHTS_DIR = os.path.join(BASE_DIR, "original_weights")  # as delivered (extracted zips)
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
DETECTIONS_DIR = os.path.join(OUTPUTS_DIR, "detections")

X3D_WEIGHTS = "rwf_x3d_bestest.pth"
YOLO_WEIGHTS = "yolov8n.pt"

# ------------------------------------------------------------
# VIOLENCE MODELS (selectable in the UI)
# ------------------------------------------------------------
X3D_RWFRLVS_WEIGHTS = "x3dm_rwfrlvs_merged_best.pth"
AGCN_CHECKPOINT = "bone_best_checkpoint_30ep.pth"       # MMAction2 checkpoint
AGCN_WEIGHTS = "bone_agcn_state.pth"                     # plain copy (auto-made)
POSE_WEIGHTS = "yolov8s-pose.pt"
POSE_FPS = 15.0            # pose estimation rate while people are in view

MODEL_OPTIONS = [
    ("x3d_rwf", "X3D-M · RWF-2000 (original)"),
    ("x3d_rwfrlvs", "X3D-M · RWF-2000 + RLVS"),
    ("agcn", "Skeleton · YOLOv8s-pose + 2s-AGCN"),
    ("ensemble", "Ensemble · X3D-M (RWF+RLVS) + Skeleton"),
]
DEFAULT_MODEL = "ensemble"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# NOTE: leave torch.backends.cudnn.benchmark OFF. Its autotune cache is
# per-thread, so every new live session re-tuned the 3D convs and X3D
# stalled ~5.5 s on its first window. Default kernels are just as fast here.

NUM_FRAMES = 16
FRAME_SIZE = (256, 256)
CHUNK_DURATION_SEC = 3.0
YOLO_SKIP_FRAMES = 15
EARLY_EXIT_THRESHOLD = 0.85
VIOLENCE_THRESHOLD = 0.50

KINETICS_MEAN = [0.45, 0.45, 0.45]
KINETICS_STD = [0.225, 0.225, 0.225]

# ------------------------------------------------------------
# LIVE (WEBCAM) MODE CONFIGURATION
# ------------------------------------------------------------
# YOLO gatekeeper runs on the newest frame every YOLO_INTERVAL_SEC
# (≈ every 15 frames at 30 fps, matching YOLO_SKIP_FRAMES above).
YOLO_INTERVAL_SEC = 0.4
YOLO_CONF = 0.40
# Keep the gate open this long after the last person detection so a
# briefly missed detection does not interrupt analysis.
PERSON_HOLD_SEC = 2.0
# While the gate is open, X3D classifies the most recent
# CHUNK_DURATION_SEC of video every X3D_STRIDE_SEC (sliding window).
X3D_STRIDE_SEC = 1.0
MIN_WINDOW_SEC = 2.0
# Alert when one window exceeds EARLY_EXIT_THRESHOLD, or when
# CONFIRM_WINDOWS consecutive windows exceed VIOLENCE_THRESHOLD.
CONFIRM_WINDOWS = 2
ALERT_COOLDOWN_SEC = 8.0
CLIP_SECONDS = 5.0
CLIP_MAX_WIDTH = 640
CHART_WINDOW_SEC = 60.0
# Whole-session recording for later review (saved under sessions/).
SESSIONS_DIR = os.path.join(OUTPUTS_DIR, "sessions")
VIDEO_COPY_MAX_MB = 500      # analysed videos up to this size are copied into the session
RECORD_MAX_WIDTH = 640
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

# UI palette
BG = "#0b1020"
PANEL = "#121a2b"
PANEL_2 = "#182238"
BORDER = "#26324a"
TEXT = "#eef2ff"
MUTED = "#9aa7bd"
ACCENT = "#5b8cff"
ACCENT_HOVER = "#729cff"
SUCCESS = "#31c48d"
DANGER = "#ff5c6c"
WARNING = "#f5b942"
WHITE = "#ffffff"

cv2.setNumThreads(0)


# ============================================================
# MODEL LOADING
# ============================================================

def repack_extracted_checkpoint(folder, out_path):
    """
    A .pt/.pth file is a zip archive. If it was accidentally extracted
    into a folder, zip it back up so torch.load / YOLO can read it.
    """
    entries = []
    for root, _, files in os.walk(folder):
        for name in files:
            full = os.path.join(root, name)
            arc = os.path.relpath(full, folder).replace("\\", "/")
            entries.append((arc, full))

    if not any(arc.endswith("data.pkl") for arc, _ in entries):
        raise FileNotFoundError(
            f"{folder} is a folder but does not look like a PyTorch checkpoint."
        )

    entries.sort(key=lambda e: (not e[0].endswith("data.pkl"), e[0]))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_STORED) as archive:
        for arc, full in entries:
            archive.write(full, arc)


def resolve_weights(name):
    """Find a weights file in models/ (repacking it from original_weights/ if needed)."""
    search = (MODELS_DIR, ORIGINAL_WEIGHTS_DIR, BASE_DIR)
    for folder in search:
        candidate = os.path.join(folder, name)
        if os.path.isfile(candidate):
            return candidate

    for folder in search[1:]:
        extracted = os.path.join(folder, name)
        if os.path.isdir(extracted):
            out_path = os.path.join(MODELS_DIR, name)
            print(f"Repacking extracted checkpoint {extracted} -> {out_path}")
            repack_extracted_checkpoint(extracted, out_path)
            return out_path

    raise FileNotFoundError(f"Weights '{name}' not found in:\n" + "\n".join(search))


def build_x3d_m():
    """X3D-M backbone. Prefer the installed pytorchvideo (works offline)."""
    try:
        from pytorchvideo.models.x3d import create_x3d
        # Identical to torch.hub "x3d_m".
        return create_x3d(
            input_clip_length=16, input_crop_size=224, depth_factor=2.2
        )
    except ImportError:
        return torch.hub.load(
            "facebookresearch/pytorchvideo", "x3d_m", pretrained=False
        )


def load_model(weights_path):
    print("Loading X3D-M Action Classifier...")

    model = build_x3d_m()

    input_size = model.blocks[-1].proj.in_features
    model.blocks[-1].proj = nn.Sequential(
        nn.Dropout(p=0.1),
        nn.Linear(in_features=input_size, out_features=1)
    )

    state_dict = torch.load(weights_path, map_location=DEVICE)

    clean_state_dict = OrderedDict()
    for key, value in state_dict.items():
        name = key[7:] if key.startswith("module.") else key
        clean_state_dict[name] = value

    model.load_state_dict(clean_state_dict)

    # IMPORTANT: X3D's head ends with Softmax(dim=1), which pytorchvideo
    # applies in eval mode. On a single-logit head that softmax always
    # returns 1.0, so sigmoid() would give a constant 0.731 for every clip.
    # Remove it so the raw logit reaches torch.sigmoid().
    model.blocks[-1].activation = None

    model = model.to(DEVICE)
    model.eval()

    print(f"X3D-M loaded on: {DEVICE}")
    return model


def frames_to_tensor(sampled_rgb_256):
    """(T, 256, 256, 3) uint8 RGB -> normalised (1, 3, T, 256, 256) tensor."""
    sampled = np.asarray(sampled_rgb_256).transpose((3, 0, 1, 2))
    tensor = torch.from_numpy(np.ascontiguousarray(sampled)).float() / 255.0

    mean = torch.tensor(KINETICS_MEAN, dtype=torch.float32).view(3, 1, 1, 1)
    std = torch.tensor(KINETICS_STD, dtype=torch.float32).view(3, 1, 1, 1)

    tensor = (tensor - mean) / std
    return tensor.unsqueeze(0).to(DEVICE)


def preprocess_buffer(frames_list, num_frames=16, frame_size=(256, 256)):
    if len(frames_list) < num_frames:
        raise ValueError(
            f"X3D needs at least {num_frames} frames; got {len(frames_list)}."
        )

    # Sample first, then resize: same result as resizing every frame,
    # but only 16 resizes instead of ~90.
    indices = np.linspace(0, len(frames_list) - 1, num_frames).astype(int)
    sampled = [cv2.resize(frames_list[i], frame_size) for i in indices]
    return frames_to_tensor(sampled)


def classify_tensor(model, tensor):
    with torch.no_grad():
        output = model(tensor)
        return float(torch.sigmoid(output).item())


# ============================================================
# CLASSIFIERS — one interface for every selectable model
# ============================================================

class X3DClassifier:
    """RGB clip model: 16 frames sampled from the window."""
    needs_rgb, needs_pose = True, False

    def __init__(self, model, label):
        self.model = model
        self.label = label
        self.short = "X3D"

    def predict_window(self, rgb256, pose_frames=None, img_shape=None):
        if len(rgb256) < NUM_FRAMES:
            return None, {}
        idx = np.linspace(0, len(rgb256) - 1, NUM_FRAMES).astype(int)
        p = classify_tensor(self.model, frames_to_tensor([rgb256[i] for i in idx]))
        return p, {"X3D": p}

    def predict_clip(self, frames_rgb):
        p = classify_tensor(self.model, preprocess_buffer(frames_rgb))
        return p, {"X3D": p}


class PoseClassifier:
    """Skeleton model: YOLOv8-pose keypoints -> 2s-AGCN bone stream."""
    needs_rgb, needs_pose = False, True

    def __init__(self, pose_clf, label):
        self.pose = pose_clf
        self.label = label
        self.short = "Skeleton"

    def detect(self, frame_bgr):
        return self.pose.detect(frame_bgr)

    def predict_window(self, rgb256, pose_frames=None, img_shape=None):
        if not pose_frames or len(pose_frames) < 8:
            return None, {}
        p = self.pose.predict(pose_frames, img_shape)
        return p, ({"Skeleton": p} if p is not None else {})

    def predict_clip(self, frames_rgb):
        step = max(1, len(frames_rgb) // 96)          # cap pose work per chunk
        frames = [self.detect(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
                  for f in frames_rgb[::step]]
        p = self.pose.predict(frames, frames_rgb[0].shape)
        return p, ({"Skeleton": p} if p is not None else {})


class EnsembleClassifier:
    """Mean of the RGB and skeleton probabilities (RGB alone if no skeleton)."""
    needs_rgb, needs_pose = True, True

    def __init__(self, rgb, pose, label):
        self.rgb, self.pose_model = rgb, pose
        self.label = label
        self.short = "Ensemble"

    def detect(self, frame_bgr):
        return self.pose_model.detect(frame_bgr)

    def _combine(self, a, b):
        pa, parts = a
        pb, parts_b = b
        parts = {**parts, **parts_b}
        vals = [p for p in (pa, pb) if p is not None]
        return (sum(vals) / len(vals) if vals else None), parts

    def predict_window(self, rgb256, pose_frames=None, img_shape=None):
        return self._combine(self.rgb.predict_window(rgb256),
                             self.pose_model.predict_window(None, pose_frames, img_shape))

    def predict_clip(self, frames_rgb):
        return self._combine(self.rgb.predict_clip(frames_rgb),
                             self.pose_model.predict_clip(frames_rgb))


def load_pose_classifier():
    import pose_model
    plain = os.path.join(MODELS_DIR, AGCN_WEIGHTS)
    if not os.path.isfile(plain):
        print("Converting MMAction2 skeleton checkpoint...")
        pose_model.convert_mmengine_checkpoint(resolve_weights(AGCN_CHECKPOINT), plain)
    pose_path = os.path.join(MODELS_DIR, POSE_WEIGHTS)
    if not os.path.isfile(pose_path):
        pose_path = POSE_WEIGHTS             # ultralytics downloads it on first use
    print("Loading YOLOv8-pose + 2s-AGCN skeleton classifier...")
    return pose_model.PoseViolenceClassifier(plain, pose_path, DEVICE)


# ============================================================
# LIVE WEBCAM DETECTOR (runs in background threads, no Tk calls)
# ============================================================

class SessionRecorder:
    """
    Writes every live frame to sessions/<name>/recording.mp4 on its own
    thread, plus the exact timestamp of each written frame
    (frame_times.json). Webcam FPS is not constant, so review playback
    and seeking use these timestamps rather than the container FPS.
    """

    def __init__(self, folder):
        self.folder = folder
        self.video_path = os.path.join(folder, "recording.mp4")
        self.queue = deque()
        self.cond = threading.Condition()
        self.closed = False
        self.writer = None
        self.times = []
        self.dropped = 0
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def write(self, t, frame):
        with self.cond:
            if self.closed:
                return
            if len(self.queue) > 240:      # encoder falling behind: drop
                self.dropped += 1
                return
            self.queue.append((t, frame))
            self.cond.notify()

    def _loop(self):
        while True:
            with self.cond:
                while not self.queue and not self.closed:
                    self.cond.wait()
                if not self.queue and self.closed:
                    break
                t, frame = self.queue.popleft()
            try:
                if self.writer is None:
                    os.makedirs(self.folder, exist_ok=True)
                    h, w = frame.shape[:2]
                    self.size = (w, h)
                    self.writer = cv2.VideoWriter(
                        self.video_path, cv2.VideoWriter_fourcc(*"mp4v"),
                        30.0, (w, h)
                    )
                if (frame.shape[1], frame.shape[0]) != self.size:
                    frame = cv2.resize(frame, self.size)
                self.writer.write(frame)
                self.times.append(round(t, 4))
            except Exception:
                traceback.print_exc()

    def close(self):
        with self.cond:
            self.closed = True
            self.cond.notify()
        self.thread.join(timeout=30)
        if self.writer is not None:
            self.writer.release()
            with open(os.path.join(self.folder, "frame_times.json"), "w") as f:
                json.dump(self.times, f)
        return len(self.times)


def compute_incidents(history, window=CHUNK_DURATION_SEC,
                      threshold=VIOLENCE_THRESHOLD, merge_gap=1.0):
    """
    Each X3D score at time t describes the window [t - window, t].
    Merge overlapping/adjacent windows scoring >= threshold into incidents.
    """
    spans = sorted(
        (max(0.0, t - window), t, p, t) for t, p in history if p >= threshold
    )
    incidents = []
    for start, end, prob, t in spans:
        if incidents and start <= incidents[-1]["end"] + merge_gap:
            inc = incidents[-1]
            inc["end"] = max(inc["end"], end)
            inc["windows"] += 1
            if prob > inc["peak"]:
                inc["peak"], inc["peak_t"] = prob, t
        else:
            incidents.append({"start": start, "end": end, "peak": prob,
                              "peak_t": t, "windows": 1})
    for inc in incidents:
        inc["confirmed"] = (inc["peak"] > EARLY_EXIT_THRESHOLD
                            or inc["windows"] >= CONFIRM_WINDOWS)
    return incidents


def fmt_clock(seconds, decimals=False):
    seconds = max(0.0, float(seconds))
    m, s = int(seconds // 60), seconds % 60
    return f"{m:02d}:{s:04.1f}" if decimals else f"{m:02d}:{int(s):02d}"


class LiveDetector:
    """
    Capture thread  : webcam -> rolling 3 s buffer (256x256 RGB for X3D)
                      + rolling clip buffer (for saving evidence).
    Inference thread: YOLOv8n gatekeeper on the newest frame; while a
                      person is present, the selected classifier (X3D-M,
                      skeleton or ensemble) scores the last 3 s every
                      X3D_STRIDE_SEC; raises alerts. Skeleton models also
                      run pose estimation at POSE_FPS while the gate is open.
    The GUI reads state through snapshot() / pop_events().
    """

    def __init__(self, x3d_model, yolo_model, camera_index=0, record=True,
                 classifier=None):
        self.x3d_model = x3d_model
        self.yolo_model = yolo_model
        self.camera_index = camera_index
        self.classifier = classifier or X3DClassifier(x3d_model, MODEL_OPTIONS[0][1])
        self.pose_buffer = deque()     # (t, detections) while gate open
        self.pose_dets = []            # newest skeletons (for drawing)
        self.parts = {}                # per-model scores of the last window

        self.started_at = datetime.now()
        self.session_dir = os.path.join(
            SESSIONS_DIR, self.started_at.strftime("session_%Y%m%d_%H%M%S")
        )
        self.recorder = SessionRecorder(self.session_dir) if record else None
        self.all_events = []
        self.saved_session = None

        self.lock = threading.Lock()
        self.running = False
        self.camera_ready = False
        self.error = None

        self.latest_frame = None
        self.frame_id = 0
        self.x3d_buffer = deque()      # (t, 256x256 RGB)
        self.clip_buffer = deque()     # (t, BGR, display size)

        self.boxes = []
        self.people = 0
        self.last_person_time = -1e9
        self.gate_open = False

        self.current_prob = None
        self.peak_prob = 0.0
        self.consecutive_hits = 0
        self.last_alert_time = -1e9
        self.alert_active_until = 0.0

        self.history = []              # (seconds since start, prob)
        self.events = deque()
        self.alert_count = 0

        self.total_frames = 0
        self.bypassed_frames = 0
        self.yolo_checks = 0
        self.x3d_windows = 0
        self.fps = 0.0
        self.infer_ms = 0.0

        self.start_time = None
        self.threads = []

    # ---------------- lifecycle ----------------

    def start(self):
        self.running = True
        self.start_time = time.monotonic()
        for target in (self._capture_loop, self._inference_loop):
            thread = threading.Thread(target=target, daemon=True)
            thread.start()
            self.threads.append(thread)

    def stop(self):
        self.running = False
        for thread in self.threads:
            thread.join(timeout=3.0)
        self.threads = []

        if self.recorder is not None:
            recorder, self.recorder = self.recorder, None
            try:
                frames = recorder.close()
                if frames > 0:
                    self._write_session_file(frames, recorder.dropped)
                    self.saved_session = self.session_dir
            except Exception:
                traceback.print_exc()

    def _write_session_file(self, frames, dropped):
        with self.lock:
            history = [[round(t, 3), round(p, 5)] for t, p in self.history]
            events = [
                {
                    "t": round(e["elapsed"], 3),
                    "time": e["time"].isoformat(timespec="seconds"),
                    "prob": round(e["prob"], 5),
                    "reason": e["reason"],
                    "snapshot": e.get("snapshot_path"),
                    "clip": e.get("clip_path"),
                }
                for e in self.all_events
            ]
            meta = {
                "started": self.started_at.isoformat(timespec="seconds"),
                "duration": round(time.monotonic() - self.start_time, 2),
                "camera": self.camera_index,
                "model": self.classifier.label,
                "frames": frames,
                "dropped_frames": dropped,
                "x3d_windows": self.x3d_windows,
                "peak": round(self.peak_prob, 5),
                "alerts": self.alert_count,
                "thresholds": {
                    "violence": VIOLENCE_THRESHOLD,
                    "alert": EARLY_EXIT_THRESHOLD,
                    "confirm_windows": CONFIRM_WINDOWS,
                    "window_sec": CHUNK_DURATION_SEC,
                },
                "history": history,
                "events": events,
            }
        with open(os.path.join(self.session_dir, "session.json"), "w") as f:
            json.dump(meta, f, indent=1)

    # ---------------- capture ----------------

    def _open_camera(self):
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] \
            if sys.platform.startswith("win") else [cv2.CAP_ANY]

        for backend in backends:
            cap = cv2.VideoCapture(self.camera_index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
                ok, _ = cap.read()
                if ok:
                    return cap
            cap.release()
        return None

    def _capture_loop(self):
        cap = None
        try:
            cap = self._open_camera()
            if cap is None:
                self.error = (
                    f"Could not open camera {self.camera_index}.\n"
                    "Check that a webcam is connected, not in use by another "
                    "app, and that camera access is allowed in Windows "
                    "Settings > Privacy > Camera."
                )
                self.running = False
                return

            self.camera_ready = True
            failures = 0
            fps_window = deque(maxlen=30)

            while self.running:
                ok, frame = cap.read()
                if not ok:
                    failures += 1
                    if failures > 50:
                        self.error = "Camera stopped delivering frames."
                        self.running = False
                        break
                    time.sleep(0.02)
                    continue
                failures = 0

                now = time.monotonic()
                fps_window.append(now)

                x3d_frame = cv2.resize(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), FRAME_SIZE
                )

                h, w = frame.shape[:2]
                if w > CLIP_MAX_WIDTH:
                    scale = CLIP_MAX_WIDTH / w
                    clip_frame = cv2.resize(
                        frame, (CLIP_MAX_WIDTH, int(h * scale)),
                        interpolation=cv2.INTER_AREA
                    )
                else:
                    clip_frame = frame

                recorder = self.recorder
                if recorder is not None:
                    recorder.write(now - self.start_time, clip_frame)

                with self.lock:
                    self.latest_frame = frame
                    self.frame_id += 1
                    self.total_frames += 1
                    if not self.gate_open:
                        self.bypassed_frames += 1

                    self.x3d_buffer.append((now, x3d_frame))
                    while (self.x3d_buffer and
                           now - self.x3d_buffer[0][0] > CHUNK_DURATION_SEC + 0.25):
                        self.x3d_buffer.popleft()

                    self.clip_buffer.append((now, clip_frame))
                    while (self.clip_buffer and
                           now - self.clip_buffer[0][0] > CLIP_SECONDS):
                        self.clip_buffer.popleft()

                    if len(fps_window) > 1:
                        span = fps_window[-1] - fps_window[0]
                        if span > 0:
                            self.fps = (len(fps_window) - 1) / span
        except Exception as exc:
            traceback.print_exc()
            self.error = f"Camera error: {type(exc).__name__}: {exc}"
            self.running = False
        finally:
            if cap is not None:
                cap.release()

    # ---------------- inference ----------------

    def _inference_loop(self):
        last_yolo = -1e9
        last_x3d = -1e9
        last_pose = -1e9
        last_pose_frame = -1
        clf = self.classifier

        try:
            while self.running:
                with self.lock:
                    frame = self.latest_frame
                if frame is None:
                    time.sleep(0.03)
                    continue

                now = time.monotonic()
                did_work = False

                # STATE 1 — YOLO GATEKEEPER
                if now - last_yolo >= YOLO_INTERVAL_SEC:
                    last_yolo = now
                    results = self.yolo_model(
                        frame, classes=[0], conf=YOLO_CONF, verbose=False, device=DEVICE
                    )
                    boxes = results[0].boxes
                    xyxy = (
                        boxes.xyxy.cpu().numpy().astype(int).tolist()
                        if len(boxes) else []
                    )
                    with self.lock:
                        self.yolo_checks += 1
                        self.boxes = xyxy
                        self.people = len(xyxy)
                        if xyxy:
                            self.last_person_time = now
                        self.gate_open = (
                            now - self.last_person_time <= PERSON_HOLD_SEC
                        )
                        if not self.gate_open:
                            self.current_prob = None
                            self.consecutive_hits = 0
                    did_work = True

                # POSE (skeleton models only, while people are in view)
                if clf.needs_pose:
                    with self.lock:
                        fid = self.frame_id
                    if (self.gate_open and fid != last_pose_frame
                            and now - last_pose >= 1.0 / POSE_FPS):
                        last_pose, last_pose_frame = now, fid
                        dets = clf.detect(frame)
                        with self.lock:
                            self.pose_dets = dets
                            self.pose_buffer.append((now, dets))
                        did_work = True
                    elif not self.gate_open and self.pose_dets:
                        with self.lock:
                            self.pose_dets = []
                    with self.lock:
                        while (self.pose_buffer and
                               now - self.pose_buffer[0][0] > CHUNK_DURATION_SEC + 0.25):
                            self.pose_buffer.popleft()

                # STATE 2 — CLASSIFIER ON THE LAST 3 SECONDS
                if self.gate_open and now - last_x3d >= X3D_STRIDE_SEC:
                    with self.lock:
                        window = [
                            f for (t, f) in self.x3d_buffer
                            if t >= now - CHUNK_DURATION_SEC
                        ] if clf.needs_rgb else []
                        pose_window = [
                            d for (t, d) in self.pose_buffer
                            if t >= now - CHUNK_DURATION_SEC
                        ]
                        span = (
                            self.x3d_buffer[-1][0] - self.x3d_buffer[0][0]
                            if self.x3d_buffer else 0.0
                        )

                    ready = span >= MIN_WINDOW_SEC and (
                        (clf.needs_rgb and len(window) >= NUM_FRAMES)
                        or (not clf.needs_rgb and len(pose_window) >= 8))
                    if ready:
                        last_x3d = now
                        t0 = time.perf_counter()
                        prob, parts = clf.predict_window(
                            window, pose_window, frame.shape)
                        infer_ms = (time.perf_counter() - t0) * 1000

                        if prob is not None:
                            with self.lock:
                                self.parts = parts
                            self._register_prediction(prob, now, infer_ms)
                        did_work = True

                if not did_work:
                    time.sleep(0.01)
        except Exception as exc:
            traceback.print_exc()
            self.error = f"Inference error: {type(exc).__name__}: {exc}"
            self.running = False

    def _register_prediction(self, prob, now, infer_ms):
        elapsed = now - self.start_time
        fire = False

        with self.lock:
            self.current_prob = prob
            self.peak_prob = max(self.peak_prob, prob)
            self.x3d_windows += 1
            self.infer_ms = infer_ms
            self.history.append((elapsed, prob))

            if prob >= VIOLENCE_THRESHOLD:
                self.consecutive_hits += 1
            else:
                self.consecutive_hits = 0

            confirmed = (
                prob > EARLY_EXIT_THRESHOLD
                or self.consecutive_hits >= CONFIRM_WINDOWS
            )
            if confirmed and now - self.last_alert_time >= ALERT_COOLDOWN_SEC:
                fire = True
                self.last_alert_time = now
                self.alert_count += 1
                self.alert_active_until = now + 3.0
                snapshot = self.latest_frame.copy()
                boxes = list(self.boxes)
                clip = [f for (_, f) in self.clip_buffer]
                fps = self.fps

        if fire:
            stamp = datetime.now()
            event = {
                "time": stamp,
                "elapsed": elapsed,
                "prob": prob,
                "reason": (
                    f"> {EARLY_EXIT_THRESHOLD:.2f}"
                    if prob > EARLY_EXIT_THRESHOLD
                    else f"{CONFIRM_WINDOWS}× ≥ {VIOLENCE_THRESHOLD:.2f}"
                ),
                "snapshot_path": None,
                "clip_path": None,
            }
            threading.Thread(
                target=self._save_evidence,
                args=(event, snapshot, boxes, clip, fps),
                daemon=True
            ).start()
            alarm()

    def _save_evidence(self, event, snapshot, boxes, clip, fps):
        try:
            os.makedirs(DETECTIONS_DIR, exist_ok=True)
            base = event["time"].strftime("violence_%Y%m%d_%H%M%S")

            annotated = draw_overlay(snapshot, boxes, event["prob"], alert=True)
            snap_path = os.path.join(DETECTIONS_DIR, base + ".jpg")
            cv2.imwrite(snap_path, annotated)
            event["snapshot_path"] = snap_path

            if clip:
                h, w = clip[0].shape[:2]
                clip_path = os.path.join(DETECTIONS_DIR, base + ".mp4")
                writer = cv2.VideoWriter(
                    clip_path, cv2.VideoWriter_fourcc(*"mp4v"),
                    max(5.0, min(fps or 15.0, 60.0)), (w, h)
                )
                for f in clip:
                    if f.shape[:2] != (h, w):
                        f = cv2.resize(f, (w, h))
                    writer.write(f)
                writer.release()
                event["clip_path"] = clip_path
        except Exception:
            traceback.print_exc()
        finally:
            with self.lock:
                self.events.append(event)
                self.all_events.append(event)

    # ---------------- GUI access ----------------

    def snapshot(self):
        with self.lock:
            now = time.monotonic()
            return {
                "frame": self.latest_frame,
                "frame_id": self.frame_id,
                "boxes": list(self.boxes),
                "people": self.people,
                "gate_open": self.gate_open,
                "prob": self.current_prob,
                "peak": self.peak_prob,
                "alert_active": now < self.alert_active_until,
                "alert_count": self.alert_count,
                "history": list(self.history),
                "elapsed": now - self.start_time,
                "total_frames": self.total_frames,
                "bypassed": self.bypassed_frames,
                "yolo_checks": self.yolo_checks,
                "x3d_windows": self.x3d_windows,
                "fps": self.fps,
                "infer_ms": self.infer_ms,
                "pose_dets": list(self.pose_dets),
                "parts": dict(self.parts),
                "camera_ready": self.camera_ready,
                "error": self.error,
                "running": self.running,
            }

    def pop_events(self):
        with self.lock:
            events = list(self.events)
            self.events.clear()
        return events


def draw_overlay(frame_bgr, boxes, prob, alert=False):
    """Draw YOLO person boxes, the coefficient and an alert border."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    violent = prob is not None and prob >= VIOLENCE_THRESHOLD
    box_color = (108, 92, 255) if violent else (141, 196, 49)  # BGR

    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(out, (x1, y1), (x2, y2), box_color, 2)
        cv2.putText(out, "person", (x1 + 4, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_color, 2, cv2.LINE_AA)

    if prob is not None:
        label = f"violence {prob:.2f}"
        cv2.rectangle(out, (10, 10), (215, 44), (20, 16, 11), -1)
        cv2.putText(out, label, (18, 34), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, box_color, 2, cv2.LINE_AA)

    if alert:
        thickness = max(6, w // 100)
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), (108, 92, 255), thickness)
        text = "VIOLENCE DETECTED"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
        x = (w - tw) // 2
        cv2.rectangle(out, (x - 14, h - th - 34), (x + tw + 14, h - 14),
                      (108, 92, 255), -1)
        cv2.putText(out, text, (x, h - 24), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1, (255, 255, 255), 3, cv2.LINE_AA)
    return out


def alarm():
    if winsound is None:
        return

    def _beep():
        try:
            for _ in range(3):
                winsound.Beep(1200, 180)
                time.sleep(0.06)
        except Exception:
            pass

    threading.Thread(target=_beep, daemon=True).start()


# ============================================================
# GUI
# ============================================================

def fit_to_screen(window, width, height, min_size=(1100, 680)):
    """Use the preferred size if it fits, otherwise open maximized."""
    sw, sh = window.winfo_screenwidth(), window.winfo_screenheight()
    window.minsize(min(min_size[0], sw - 40), min(min_size[1], sh - 80))
    if width <= sw - 20 and height <= sh - 70:
        window.geometry(f"{width}x{height}")
        return
    window.geometry(f"{min(width, sw - 20)}x{min(height, sh - 80)}+0+0")
    try:
        window.state("zoomed")          # Windows / macOS
    except tk.TclError:
        try:
            window.attributes("-zoomed", True)   # Linux
        except tk.TclError:
            pass


def list_sessions():
    if not os.path.isdir(SESSIONS_DIR):
        return []
    names = [
        n for n in os.listdir(SESSIONS_DIR)
        if os.path.isfile(os.path.join(SESSIONS_DIR, n, "session.json"))
    ]
    return list_sessions_sorted(names)


def session_label(name):
    if name.startswith("video_"):
        try:
            stamp = datetime.strptime(name[:21], "video_%Y%m%d_%H%M%S")
            with open(os.path.join(SESSIONS_DIR, name, "session.json")) as f:
                src = os.path.basename(json.load(f).get("source_video", "video"))
            return f"Video: {src[:28]}  {stamp.strftime('%d %b %Y')}  {stamp.strftime('%H:%M:%S')}"
        except Exception:
            return name
    try:
        stamp = datetime.strptime(name, "session_%Y%m%d_%H%M%S")
        return "Live  " + stamp.strftime("%d %b %Y  %H:%M:%S")
    except ValueError:
        return name


def list_sessions_sorted(names):
    """Newest first across live sessions and video analyses."""
    def stamp(n):
        part = n.split("_", 1)[-1][:15]
        return part
    return sorted(names, key=stamp, reverse=True)


class SessionReviewWindow(tk.Toplevel):
    """Replay a recorded live session and jump to where violence occurred."""

    SPEEDS = ["0.5×", "1×", "2×", "4×"]

    def __init__(self, master, session_name=None):
        super().__init__(master)
        self.title("Session Review — Violence Detection System")
        fit_to_screen(self, 1480, 900, min_size=(1100, 680))
        self.configure(bg=BG)

        self.cap = None
        self.meta = None
        self.times = np.zeros(0)
        self.hist_t = np.zeros(0)
        self.hist_p = np.zeros(0)
        self.incidents = []
        self.duration = 0.0
        self.index = 0
        self.playing = False
        self.play_job = None
        self.photo = None
        self.cursor = None
        self.last_cursor_draw = 0.0
        self._updating_seek = False

        self._build()
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<space>", lambda e: self.toggle_play())

        self.refresh_sessions(select=session_name)

    # ---------------- layout ----------------

    def _build(self):
        header = tk.Frame(self, bg=BG)
        header.pack(fill="x", padx=24, pady=(18, 10))

        tk.Label(header, text="Session Review", bg=BG, fg=TEXT,
                 font=("Segoe UI", 20, "bold")).pack(side="left")

        right = tk.Frame(header, bg=BG)
        right.pack(side="right")

        tk.Label(right, text="Session", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9)).pack(side="left", padx=(0, 8))
        self.session_var = tk.StringVar()
        self.session_combo = ttk.Combobox(right, textvariable=self.session_var,
                                          state="readonly", width=46,
                                          style="Dark.TCombobox")
        self.session_combo.pack(side="left")
        self.session_combo.bind("<<ComboboxSelected>>", self._on_session_pick)

        ttk.Button(right, text="Refresh", style="Secondary.TButton",
                   command=self.refresh_sessions).pack(side="left", padx=(8, 0))
        ttk.Button(right, text="Open folder", style="Secondary.TButton",
                   command=self.open_session_folder).pack(side="left", padx=(8, 0))

        main = tk.Frame(self, bg=BG)
        main.pack(fill="both", expand=True, padx=24, pady=(0, 12))

        # ---- video ----
        video_card = tk.Frame(main, bg=PANEL, highlightbackground=BORDER,
                              highlightthickness=2)
        video_card.pack(side="left", fill="both", expand=True)
        self.video_card = video_card

        vh = tk.Frame(video_card, bg=PANEL)
        vh.pack(fill="x", padx=16, pady=(12, 6))
        tk.Label(vh, text="RECORDED FEED", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(side="left")
        self.state_badge = tk.Label(vh, text="—", bg=PANEL_2, fg=MUTED,
                                    padx=9, pady=4, font=("Segoe UI", 8, "bold"))
        self.state_badge.pack(side="right")

        self.video_box = tk.Frame(video_card, bg="#070b14")
        self.video_box.pack(fill="both", expand=True, padx=16, pady=(0, 10))
        self.video_label = tk.Label(self.video_box, bg="#070b14", fg=MUTED,
                                    text="No recorded sessions yet.\n\n"
                                         "Start the live camera with “Record” on,\n"
                                         "then stop it to save a session.",
                                    font=("Segoe UI", 12))
        self.video_label.pack(fill="both", expand=True)

        controls = tk.Frame(video_card, bg=PANEL)
        controls.pack(fill="x", padx=16, pady=(0, 12))

        self.play_btn = ttk.Button(controls, text="▶  Play", style="Primary.TButton",
                                   command=self.toggle_play)
        self.play_btn.pack(side="left")
        ttk.Button(controls, text="⏮ Prev", style="Secondary.TButton",
                   command=lambda: self.jump_incident(-1)).pack(side="left", padx=(8, 0))
        ttk.Button(controls, text="Next ⏭", style="Secondary.TButton",
                   command=lambda: self.jump_incident(1)).pack(side="left", padx=(6, 0))

        self.speed_var = tk.StringVar(value="1×")
        ttk.Combobox(controls, textvariable=self.speed_var, values=self.SPEEDS,
                     state="readonly", width=5,
                     style="Dark.TCombobox").pack(side="left", padx=(10, 0))

        self.time_var = tk.StringVar(value="00:00.0 / 00:00.0")
        tk.Label(controls, textvariable=self.time_var, bg=PANEL, fg=MUTED,
                 font=("Consolas", 9)).pack(side="right")

        self.seek_var = tk.DoubleVar(value=0)
        self.seek = tk.Scale(controls, variable=self.seek_var, from_=0, to=1,
                             orient="horizontal", resolution=0.1, showvalue=False,
                             command=self._on_seek, bg=PANEL, fg=MUTED,
                             troughcolor=PANEL_2, highlightthickness=0,
                             activebackground=ACCENT, bd=0)
        self.seek.pack(side="right", fill="x", expand=True, padx=12)

        # ---- side panel ----
        side = tk.Frame(main, bg=BG, width=420)
        side.pack(side="right", fill="y", padx=(14, 0))
        side.pack_propagate(False)

        summary = tk.Frame(side, bg=PANEL, highlightbackground=BORDER,
                           highlightthickness=1)
        summary.pack(fill="x")
        tk.Label(summary, text="SESSION SUMMARY", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=16, pady=(12, 6))

        grid = tk.Frame(summary, bg=PANEL)
        grid.pack(fill="x", padx=10, pady=(0, 10))
        self.summary_vars = {}
        for i, (label, key) in enumerate([
            ("Started", "started"), ("Duration", "duration"),
            ("Incidents", "incidents"), ("Alerts raised", "alerts"),
            ("Peak coefficient", "peak"), ("Violent time", "violent"),
        ]):
            card = tk.Frame(grid, bg=PANEL_2, highlightbackground=BORDER,
                            highlightthickness=1)
            card.grid(row=i // 2, column=i % 2, sticky="nsew", padx=4, pady=4)
            grid.grid_columnconfigure(i % 2, weight=1)
            tk.Label(card, text=label.upper(), bg=PANEL_2, fg=MUTED,
                     font=("Segoe UI", 7, "bold")).pack(anchor="w", padx=9, pady=(7, 0))
            var = tk.StringVar(value="—")
            tk.Label(card, textvariable=var, bg=PANEL_2, fg=TEXT,
                     font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=9, pady=(1, 7))
            self.summary_vars[key] = var
        self.model_info = tk.Label(summary, text="", bg=PANEL, fg=MUTED,
                                   font=("Segoe UI", 8), anchor="w", justify="left")
        self.model_info.pack(fill="x", padx=16, pady=(0, 10))

        inc_card = tk.Frame(side, bg=PANEL, highlightbackground=BORDER,
                            highlightthickness=1)
        inc_card.pack(fill="both", expand=True, pady=(12, 0))
        tk.Label(inc_card, text="VIOLENCE INCIDENTS  (click to jump)", bg=PANEL,
                 fg=MUTED, font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=16,
                                                              pady=(12, 6))
        self.inc_list = tk.Listbox(inc_card, bg=PANEL_2, fg=TEXT,
                                   selectbackground=ACCENT, highlightthickness=0,
                                   bd=0, font=("Consolas", 10), activestyle="none")
        self.inc_list.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.inc_list.bind("<<ListboxSelect>>", self._on_incident_pick)

        # ---- timeline ----
        chart_card = tk.Frame(self, bg=PANEL, highlightbackground=BORDER,
                              highlightthickness=1)
        chart_card.pack(fill="x", padx=24, pady=(0, 18))
        tk.Label(chart_card, text="VIOLENCE TIMELINE  (click anywhere to seek)",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 9, "bold")).pack(
            anchor="w", padx=16, pady=(10, 0))

        self.figure = Figure(figsize=(10, 2.3), dpi=100, facecolor=PANEL)
        self.figure.subplots_adjust(left=0.05, right=0.985, top=0.92, bottom=0.24)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=chart_card)
        self.canvas.get_tk_widget().pack(fill="x", padx=6, pady=(0, 6))
        self.canvas.mpl_connect("button_press_event", self._on_chart_click)
        self._style_axes()
        self.canvas.draw_idle()

    def _style_axes(self):
        ax = self.ax
        ax.set_facecolor(PANEL)
        ax.set_ylim(0, 1)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.set_xlabel("Session time (seconds)", color=MUTED, fontsize=9)
        ax.set_ylabel("Coefficient", color=MUTED, fontsize=9)
        ax.grid(True, alpha=0.15)
        for spine in ax.spines.values():
            spine.set_color(BORDER)

    # ---------------- session loading ----------------

    def refresh_sessions(self, select=None):
        self.sessions = list_sessions()
        self.session_combo.config(values=[session_label(n) for n in self.sessions])
        if not self.sessions:
            return
        name = select if select in self.sessions else self.sessions[0]
        self.session_combo.current(self.sessions.index(name))
        self.load_session(name)

    def _on_session_pick(self, _event=None):
        idx = self.session_combo.current()
        if 0 <= idx < len(self.sessions):
            self.load_session(self.sessions[idx])

    def load_session(self, name):
        self.pause()
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        folder = os.path.join(SESSIONS_DIR, name)
        self.folder = folder
        try:
            with open(os.path.join(folder, "session.json")) as f:
                self.meta = json.load(f)
            rec = self.meta.get("recording", "recording.mp4")
            rec_path = rec if os.path.isabs(rec) else os.path.join(folder, rec)
            self.cap = cv2.VideoCapture(rec_path)
            if not self.cap.isOpened():
                raise RuntimeError(f"{rec_path} could not be opened"
                                   + ("\n(the original video was moved or deleted?)"
                                      if os.path.isabs(rec) else ""))
            times_path = os.path.join(folder, "frame_times.json")
            if os.path.isfile(times_path):
                with open(times_path) as f:
                    self.times = np.asarray(json.load(f), dtype=float)
            else:                                   # analysed video: constant fps
                fps = self.cap.get(cv2.CAP_PROP_FPS) or self.meta.get("fps", 30.0)
                n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
                self.times = np.arange(max(n, 1), dtype=float) / fps
        except Exception as exc:
            messagebox.showerror("Session Review",
                                 f"Could not load {name}:\n{exc}", parent=self)
            return

        frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count > 0 and frame_count < len(self.times):
            self.times = self.times[:frame_count]

        history = self.meta.get("history", [])
        self.hist_t = np.asarray([h[0] for h in history], dtype=float)
        self.hist_p = np.asarray([h[1] for h in history], dtype=float)
        self.incidents = compute_incidents(history)
        self.duration = float(self.times[-1]) if len(self.times) else 0.0
        self.alert_times = [e["t"] for e in self.meta.get("events", [])]

        violent = sum(i["end"] - i["start"] for i in self.incidents)
        self.summary_vars["started"].set(session_label(name).split("  ")[-1])
        self.summary_vars["duration"].set(fmt_clock(self.duration))
        self.summary_vars["incidents"].set(str(len(self.incidents)))
        self.summary_vars["alerts"].set(str(self.meta.get("alerts", 0)))
        self.summary_vars["peak"].set(f"{self.meta.get('peak', 0):.3f}")
        info = "Model: " + self.meta.get("model", "X3D-M · RWF-2000 (original)")
        if self.meta.get("type") == "video":
            info = (f"Video: {os.path.basename(self.meta.get('source_video', ''))}"
                    f"  •  {self.meta.get('prediction', '')}\n" + info
                    + ("" if self.meta.get("full_scan", True)
                       else "\n(stopped at early exit — later parts not analysed)"))
        self.model_info.config(text=info)
        self.summary_vars["violent"].set(
            f"{violent:.1f} s ({violent / max(self.duration, 1e-6) * 100:.0f}%)"
        )

        self.inc_list.delete(0, "end")
        if not self.incidents:
            self.inc_list.insert("end", "  No violence detected in this session")
            self.inc_list.itemconfig(0, fg=SUCCESS)
        for n, inc in enumerate(self.incidents, 1):
            tag = "ALERT" if inc["confirmed"] else "brief"
            self.inc_list.insert(
                "end",
                f" {n:>2}  {fmt_clock(inc['start'], True)} – {fmt_clock(inc['end'], True)}"
                f"   peak {inc['peak']:.2f}  {tag}"
            )
            self.inc_list.itemconfig("end", fg=DANGER if inc["confirmed"] else WARNING)

        self.seek.config(to=max(0.1, self.duration))
        self._draw_timeline()
        self.seek_time(0.0)

    def _draw_timeline(self):
        ax = self.ax
        ax.clear()
        self._style_axes()
        for inc in self.incidents:
            ax.axvspan(inc["start"], inc["end"],
                       color=DANGER, alpha=0.28 if inc["confirmed"] else 0.14, lw=0)
        if len(self.hist_t):
            ax.plot(self.hist_t, self.hist_p, color=ACCENT, linewidth=1.6,
                    marker="o", markersize=2.5)
        for t in self.alert_times:
            ax.plot([t], [0.97], marker="v", color=DANGER, markersize=8)
        ax.axhline(VIOLENCE_THRESHOLD, color=WARNING, linestyle="--", linewidth=1)
        ax.axhline(EARLY_EXIT_THRESHOLD, color=DANGER, linestyle=":", linewidth=1)
        ax.set_xlim(0, max(self.duration, 1.0))
        self.cursor = ax.axvline(0, color=WHITE, linewidth=1.4)
        self.canvas.draw_idle()

    # ---------------- playback ----------------

    def score_at(self, t):
        """Highest coefficient among windows [t_h - 3s, t_h] covering time t."""
        if not len(self.hist_t):
            return None
        mask = (self.hist_t >= t) & (self.hist_t - CHUNK_DURATION_SEC <= t)
        return float(self.hist_p[mask].max()) if mask.any() else None

    def incident_at(self, t):
        for inc in self.incidents:
            if inc["start"] <= t <= inc["end"]:
                return inc
        return None

    def _show(self, frame, t):
        inc = self.incident_at(t)
        score = self.score_at(t)

        if inc is not None:
            frame = draw_overlay(frame, [], score, alert=True)
            self.state_badge.config(text=f"VIOLENCE  •  peak {inc['peak']:.2f}",
                                    bg="#38212a", fg=DANGER)
            self.video_card.config(highlightbackground=DANGER)
        else:
            if score is not None:
                frame = draw_overlay(frame, [], score, alert=False)
            self.state_badge.config(
                text="CLEAR" if score is not None else "NOT ANALYSED (no people)",
                bg="#173229" if score is not None else PANEL_2,
                fg=SUCCESS if score is not None else MUTED)
            self.video_card.config(highlightbackground=BORDER)

        max_w = max(self.video_box.winfo_width() - 10, 480)
        max_h = max(self.video_box.winfo_height() - 10, 270)
        h, w = frame.shape[:2]
        scale = min(max_w / w, max_h / h)
        frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))),
                           interpolation=cv2.INTER_LINEAR)
        self.photo = ImageTk.PhotoImage(
            Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        self.video_label.config(image=self.photo, text="")

        self.time_var.set(f"{fmt_clock(t, True)} / {fmt_clock(self.duration, True)}")
        self._updating_seek = True
        self.seek_var.set(t)
        self._updating_seek = False

        now = time.monotonic()
        if self.cursor is not None and (not self.playing or now - self.last_cursor_draw > 0.25):
            self.last_cursor_draw = now
            self.cursor.set_xdata([t, t])
            self.canvas.draw_idle()

    def seek_time(self, t):
        if self.cap is None or not len(self.times):
            return
        idx = int(np.clip(bisect.bisect_left(self.times, t), 0, len(self.times) - 1))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self.cap.read()
        if ok:
            self.index = idx
            self._show(frame, self.times[idx])

    def toggle_play(self):
        if self.playing:
            self.pause()
        else:
            self.play()

    def play(self):
        if self.cap is None or not len(self.times):
            return
        if self.index >= len(self.times) - 1:
            self.seek_time(0.0)
        self.playing = True
        self.play_btn.config(text="❚❚  Pause")
        self._play_step()

    def pause(self):
        self.playing = False
        if hasattr(self, "play_btn"):
            self.play_btn.config(text="▶  Play")
        if self.play_job is not None:
            try:
                self.after_cancel(self.play_job)
            except Exception:
                pass
            self.play_job = None

    def _play_step(self):
        if not self.playing or self.cap is None:
            return
        t0 = time.perf_counter()
        ok, frame = self.cap.read()
        if not ok or self.index + 1 >= len(self.times):
            self.pause()
            return
        self.index += 1
        self._show(frame, self.times[self.index])

        speed = float(self.speed_var.get().rstrip("×"))
        nxt = self.index + 1
        gap = (self.times[nxt] - self.times[self.index]) if nxt < len(self.times) else 0.033
        spent = time.perf_counter() - t0
        delay = max(1, int((gap / speed - spent) * 1000))
        self.play_job = self.after(delay, self._play_step)

    # ---------------- navigation ----------------

    def _on_seek(self, value):
        if self._updating_seek:
            return
        self.pause()
        self.seek_time(float(value))

    def _on_chart_click(self, event):
        if event.inaxes is self.ax and event.xdata is not None:
            self.pause()
            self.seek_time(float(event.xdata))

    def _on_incident_pick(self, _event=None):
        sel = self.inc_list.curselection()
        if sel and sel[0] < len(self.incidents):
            self.pause()
            self.seek_time(max(0.0, self.incidents[sel[0]]["start"] - 1.0))

    def jump_incident(self, direction):
        if not self.incidents:
            return
        t = self.times[self.index] if len(self.times) else 0.0
        if direction > 0:
            targets = [i for i, inc in enumerate(self.incidents) if inc["start"] - 1.0 > t + 0.05]
            n = targets[0] if targets else None
        else:
            targets = [i for i, inc in enumerate(self.incidents) if inc["start"] - 1.0 < t - 0.5]
            n = targets[-1] if targets else None
        if n is None:
            return
        self.inc_list.selection_clear(0, "end")
        self.inc_list.selection_set(n)
        self.inc_list.see(n)
        self.pause()
        self.seek_time(max(0.0, self.incidents[n]["start"] - 1.0))

    def open_session_folder(self):
        folder = getattr(self, "folder", None) or SESSIONS_DIR
        os.makedirs(folder, exist_ok=True)
        ViolenceGUI._open_path(folder)

    def close(self):
        self.pause()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.destroy()


FILE_METRICS = [
    ("Peak time", "peak_time"),
    ("Duration", "duration"),
    ("X3D chunks", "chunks"),
    ("YOLO triggers", "triggered"),
    ("Frames bypassed", "bypassed"),
    ("X3D routed", "x3d"),
    ("Compute reduction", "reduction"),
    ("Early exit", "early_exit"),
]

LIVE_METRICS = [
    ("Coefficient", "current"),
    ("Peak", "peak"),
    ("Camera FPS", "fps"),
    ("People", "people"),
    ("Windows", "chunks"),
    ("Inference", "latency"),
    ("Compute saved", "reduction"),
    ("Alerts", "alerts"),
]


class ViolenceGUI(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("Violence Detection System")
        fit_to_screen(self, 1540, 940, min_size=(1200, 720))
        self.configure(bg=BG)

        self.video_path = None
        self.x3d_model = None
        self.yolo_model = None
        self.running = False
        self.preview_photo = None
        self.current_result = None
        self.models_lock = threading.Lock()

        # Video playback state
        self.video_cap = None
        self.video_fps = 30.0
        self.video_total_frames = 0
        self.video_current_frame = 0
        self.playing = False
        self.play_job = None

        # Live state
        self.live = None
        self.live_job = None
        self.live_starting = False
        self.last_live_frame_id = -1
        self.last_chart_update = 0.0
        self.last_chart_len = -1

        self.status_var = tk.StringVar(value="Ready — start the live camera or select a video")
        self.file_var = tk.StringVar(value="No video selected")

        self._setup_style()
        self._build_gui()
        self.protocol("WM_DELETE_WINDOW", self.destroy)

    # ========================================================
    # STYLE
    # ========================================================

    def _setup_style(self):
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure(".", background=BG, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("Title.TLabel", background=BG, foreground=TEXT,
                        font=("Segoe UI", 22, "bold"))
        style.configure("Subtitle.TLabel", background=BG, foreground=MUTED,
                        font=("Segoe UI", 10))

        style.configure("Primary.TButton", background=ACCENT, foreground=WHITE,
                        borderwidth=0, padding=(18, 10),
                        font=("Segoe UI", 10, "bold"))
        style.map("Primary.TButton",
                  background=[("active", ACCENT_HOVER), ("disabled", "#33405c")],
                  foreground=[("disabled", "#8994aa")])

        style.configure("Live.TButton", background="#c2364a", foreground=WHITE,
                        borderwidth=0, padding=(18, 10),
                        font=("Segoe UI", 10, "bold"))
        style.map("Live.TButton",
                  background=[("active", DANGER), ("disabled", "#33405c")],
                  foreground=[("disabled", "#8994aa")])

        style.configure("Secondary.TButton", background=PANEL_2, foreground=TEXT,
                        borderwidth=1, padding=(16, 9), font=("Segoe UI", 10))
        style.map("Secondary.TButton",
                  background=[("active", "#202d47"), ("disabled", "#182238")],
                  foreground=[("disabled", "#69758b")])

        style.configure("Small.TButton", background=PANEL_2, foreground=TEXT,
                        borderwidth=1, padding=(10, 3), font=("Segoe UI", 9))
        style.map("Small.TButton", background=[("active", "#202d47")])

        style.configure("Dark.TCombobox", fieldbackground=PANEL_2,
                        background=PANEL_2, foreground=TEXT, arrowcolor=TEXT,
                        bordercolor=BORDER, lightcolor=PANEL_2,
                        darkcolor=PANEL_2, padding=6)
        style.map("Dark.TCombobox",
                  fieldbackground=[("readonly", PANEL_2)],
                  foreground=[("readonly", TEXT)],
                  selectbackground=[("readonly", PANEL_2)],
                  selectforeground=[("readonly", TEXT)])
        self.option_add("*TCombobox*Listbox.background", PANEL_2)
        self.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.option_add("*TCombobox*Listbox.selectBackground", ACCENT)

        style.configure("Dark.Horizontal.TProgressbar", troughcolor=PANEL_2,
                        background=ACCENT, bordercolor=PANEL_2,
                        lightcolor=ACCENT, darkcolor=ACCENT, thickness=7)

    # ========================================================
    # GUI
    # ========================================================

    def _build_gui(self):
        # Header
        header = ttk.Frame(self, padding=(28, 12, 28, 6))
        header.pack(fill="x")

        title_row = ttk.Frame(header)
        title_row.pack(fill="x")

        ttk.Label(title_row, text="Violence Detection System",
                  style="Title.TLabel").pack(side="left")

        device_text = (
            f"GPU  •  {torch.cuda.get_device_name(0)}"
            if torch.cuda.is_available() else "CPU MODE"
        )
        self.device_badge = tk.Label(
            title_row, text=device_text, bg=PANEL_2,
            fg=SUCCESS if torch.cuda.is_available() else WARNING,
            padx=12, pady=6, font=("Segoe UI", 9, "bold")
        )
        self.device_badge.pack(side="right", pady=4)

        # --- model selector ---
        self.model_keys = [k for k, _ in MODEL_OPTIONS]
        self.model_var = tk.StringVar(value=dict(MODEL_OPTIONS)[DEFAULT_MODEL])
        self.model_combo = ttk.Combobox(
            title_row, textvariable=self.model_var, state="readonly", width=36,
            values=[lbl for _, lbl in MODEL_OPTIONS], style="Dark.TCombobox"
        )
        self.model_combo.pack(side="right", padx=(0, 12), pady=4)
        self.model_combo.bind("<<ComboboxSelected>>", lambda _e: self._update_subtitle())
        tk.Label(title_row, text="Model", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9)).pack(side="right", padx=(0, 6))

        self.subtitle_var = tk.StringVar()
        ttk.Label(header, textvariable=self.subtitle_var,
                  style="Subtitle.TLabel").pack(anchor="w", pady=(4, 0))
        self._update_subtitle()

        # Toolbar card
        toolbar = tk.Frame(self, bg=PANEL, highlightbackground=BORDER,
                           highlightthickness=1)
        toolbar.pack(fill="x", padx=28, pady=(2, 8))

        inner = tk.Frame(toolbar, bg=PANEL)
        inner.pack(fill="x", padx=14, pady=12)

        # --- live camera controls ---
        self.camera_var = tk.StringVar(value="Camera 0")
        self.camera_combo = ttk.Combobox(
            inner, textvariable=self.camera_var, state="readonly", width=10,
            values=[f"Camera {i}" for i in range(5)], style="Dark.TCombobox"
        )
        self.camera_combo.pack(side="left")

        self.live_button = ttk.Button(
            inner, text="  ●  Start Live Camera  ", style="Live.TButton",
            command=self.toggle_live
        )
        self.live_button.pack(side="left", padx=(8, 0))

        self.record_var = tk.BooleanVar(value=True)
        self.record_check = tk.Checkbutton(
            inner, text="Record", variable=self.record_var, bg=PANEL, fg=TEXT,
            selectcolor=PANEL_2, activebackground=PANEL, activeforeground=TEXT,
            font=("Segoe UI", 9), bd=0, highlightthickness=0
        )
        self.record_check.pack(side="left", padx=(10, 0))

        self.review_button = ttk.Button(
            inner, text="  ⟲  Review Sessions  ", style="Secondary.TButton",
            command=self.open_review
        )
        self.review_button.pack(side="left", padx=(8, 0))

        tk.Frame(inner, bg=BORDER, width=1).pack(side="left", fill="y", padx=16)

        # --- video file controls ---
        self.select_button = ttk.Button(
            inner, text="  Select Video  ", style="Secondary.TButton",
            command=self.select_video
        )
        self.select_button.pack(side="left")

        self.analyze_button = ttk.Button(
            inner, text="  ▶  Analyze Video  ", style="Primary.TButton",
            command=self.start_analysis
        )
        self.analyze_button.pack(side="left", padx=(8, 0))

        self.fullscan_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            inner, text="Full scan", variable=self.fullscan_var, bg=PANEL, fg=TEXT,
            selectcolor=PANEL_2, activebackground=PANEL, activeforeground=TEXT,
            font=("Segoe UI", 9), bd=0, highlightthickness=0
        ).pack(side="left", padx=(10, 14))

        file_area = tk.Frame(inner, bg=PANEL)
        file_area.pack(side="left", fill="x", expand=True)

        tk.Label(file_area, textvariable=self.file_var, bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 10, "bold"), anchor="w").pack(fill="x")
        self.source_caption = tk.Label(
            file_area, text="Input video", bg=PANEL, fg=MUTED,
            font=("Segoe UI", 8), anchor="w"
        )
        self.source_caption.pack(fill="x")

        # Progress/status
        status_row = tk.Frame(self, bg=BG)
        status_row.pack(fill="x", padx=28, pady=(0, 8))

        self.progress = ttk.Progressbar(
            status_row, style="Dark.Horizontal.TProgressbar",
            mode="determinate", maximum=100, value=0
        )
        self.progress.pack(side="left", fill="x", expand=True)

        self.status_label = tk.Label(
            status_row, textvariable=self.status_var, bg=BG, fg=MUTED,
            font=("Segoe UI", 9), anchor="e"
        )
        self.status_label.pack(side="right", padx=(12, 0))

        # Main area
        main = tk.Frame(self, bg=BG)
        main.pack(fill="both", expand=True, padx=28, pady=(0, 10))

        # Left: video card
        self.video_card = tk.Frame(main, bg=PANEL, highlightbackground=BORDER,
                                   highlightthickness=2)
        self.video_card.pack(side="left", fill="both", expand=True)

        video_header = tk.Frame(self.video_card, bg=PANEL)
        video_header.pack(fill="x", padx=18, pady=(15, 8))

        self.preview_title = tk.Label(
            video_header, text="VIDEO PREVIEW", bg=PANEL, fg=MUTED,
            font=("Segoe UI", 9, "bold")
        )
        self.preview_title.pack(side="left")

        self.frame_badge = tk.Label(
            video_header, text="Waiting for input", bg=PANEL_2, fg=MUTED,
            padx=9, pady=4, font=("Segoe UI", 8)
        )
        self.frame_badge.pack(side="right")

        self.preview_container = tk.Frame(self.video_card, bg="#070b14")
        self.preview_container.pack(fill="both", expand=True, padx=18, pady=(0, 18))

        self.preview_label = tk.Label(
            self.preview_container,
            text="\n\nStart the live camera or select a video\n\n",
            bg="#070b14", fg=MUTED, font=("Segoe UI", 13), justify="center"
        )
        self.preview_label.pack(fill="both", expand=True)

        # Video playback controls
        self.playback = tk.Frame(self.video_card, bg=PANEL)
        self.playback.pack(fill="x", padx=18, pady=(0, 14))

        self.play_button = ttk.Button(self.playback, text="▶  Play",
                                      style="Primary.TButton",
                                      command=self.toggle_playback)
        self.play_button.pack(side="left")

        self.stop_button = ttk.Button(self.playback, text="■  Stop",
                                      style="Secondary.TButton",
                                      command=self.stop_playback)
        self.stop_button.pack(side="left", padx=(7, 12))

        self.time_var = tk.StringVar(value="00:00 / 00:00")
        tk.Label(self.playback, textvariable=self.time_var, bg=PANEL, fg=MUTED,
                 font=("Consolas", 9)).pack(side="right")

        self.seek_var = tk.DoubleVar(value=0)
        self.seek_scale = tk.Scale(
            self.playback, variable=self.seek_var, from_=0, to=1,
            orient="horizontal", resolution=1, showvalue=False,
            command=self.on_seek, bg=PANEL, fg=MUTED, troughcolor=PANEL_2,
            highlightthickness=0, activebackground=ACCENT, bd=0
        )
        self.seek_scale.pack(side="right", fill="x", expand=True, padx=(0, 12))
        self.seek_scale.bind("<ButtonPress-1>", self._begin_seek)
        self.seek_scale.bind("<ButtonRelease-1>", self._finish_seek)

        # Right: dashboard
        dashboard = tk.Frame(main, bg=BG, width=540)
        dashboard.pack(side="right", fill="y", padx=(16, 0))
        dashboard.pack_propagate(False)

        # Main result card
        result_card = tk.Frame(dashboard, bg=PANEL, highlightbackground=BORDER,
                               highlightthickness=1)
        result_card.pack(fill="x")

        top = tk.Frame(result_card, bg=PANEL)
        top.pack(fill="x", padx=18, pady=(10, 2))

        self.result_title = tk.Label(top, text="ANALYSIS RESULT", bg=PANEL,
                                     fg=MUTED, font=("Segoe UI", 9, "bold"))
        self.result_title.pack(side="left")

        self.result_badge = tk.Label(top, text="NOT RUN", bg=PANEL_2, fg=MUTED,
                                     padx=10, pady=4,
                                     font=("Segoe UI", 8, "bold"))
        self.result_badge.pack(side="right")

        self.prediction_var = tk.StringVar(value="—")
        self.prediction_label = tk.Label(
            result_card, textvariable=self.prediction_var, bg=PANEL, fg=TEXT,
            font=("Segoe UI", 18, "bold")
        )
        self.prediction_label.pack(anchor="w", padx=18)

        self.coefficient_var = tk.StringVar(value="—")
        tk.Label(result_card, textvariable=self.coefficient_var, bg=PANEL,
                 fg=MUTED, font=("Segoe UI", 10)).pack(anchor="w", padx=18,
                                                       pady=(0, 6))

        # Metric grid (labels change between file and live mode)
        grid = tk.Frame(result_card, bg=PANEL)
        grid.pack(fill="x", padx=12, pady=(0, 12))

        self.metric_slots = []
        for index in range(8):
            r, c = index // 4, index % 4
            card = tk.Frame(grid, bg=PANEL_2, highlightbackground=BORDER,
                            highlightthickness=1)
            card.grid(row=r, column=c, sticky="nsew", padx=3, pady=3)
            grid.grid_columnconfigure(c, weight=1)

            label_var = tk.StringVar()
            tk.Label(card, textvariable=label_var, bg=PANEL_2, fg=MUTED,
                     font=("Segoe UI", 7, "bold")).pack(anchor="w", padx=10,
                                                        pady=(8, 0))
            value_var = tk.StringVar(value="—")
            tk.Label(card, textvariable=value_var, bg=PANEL_2, fg=TEXT,
                     font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=10,
                                                         pady=(2, 9))
            self.metric_slots.append((label_var, value_var))

        self.metric_vars = {}
        self._set_metric_mode(FILE_METRICS)

        # Event log card
        log_card = tk.Frame(dashboard, bg=PANEL, highlightbackground=BORDER,
                            highlightthickness=1)
        log_card.pack(fill="both", expand=True, pady=(12, 0))

        log_header = tk.Frame(log_card, bg=PANEL)
        log_header.pack(fill="x", padx=18, pady=(8, 4))

        tk.Label(log_header, text="ALERT LOG", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(side="left")

        ttk.Button(log_header, text="Open folder", style="Small.TButton",
                   command=self.open_detections_folder).pack(side="right")

        self.event_list = tk.Listbox(
            log_card, bg=PANEL_2, fg=TEXT, selectbackground=ACCENT,
            highlightthickness=0, bd=0, font=("Consolas", 9),
            activestyle="none", height=3
        )
        self.event_list.pack(fill="both", expand=True, padx=14, pady=(0, 10))
        self.event_list.bind("<Double-Button-1>", self.open_selected_event)
        self.event_paths = []

        # Full-width violence coefficient chart
        chart_card = tk.Frame(self, bg=PANEL, highlightbackground=BORDER,
                              highlightthickness=1)
        chart_card.pack(fill="x", padx=28, pady=(0, 8))

        chart_header = tk.Frame(chart_card, bg=PANEL)
        chart_header.pack(fill="x", padx=18, pady=(13, 2))

        tk.Label(chart_header, text="VIOLENCE COEFFICIENT TIMELINE", bg=PANEL,
                 fg=MUTED, font=("Segoe UI", 9, "bold")).pack(side="left")
        tk.Label(chart_header, text="0 → 1", bg=PANEL_2, fg=MUTED, padx=7,
                 pady=3, font=("Segoe UI", 8)).pack(side="right")

        self.figure = Figure(figsize=(10.0, 1.65), dpi=100, facecolor=PANEL)
        self.figure.subplots_adjust(left=0.06, right=0.97, top=0.95, bottom=0.27)

        self.ax = self.figure.add_subplot(111)
        self._style_chart()

        self.canvas = FigureCanvasTkAgg(self.figure, master=chart_card)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8,
                                         pady=(0, 8))


    def _set_metric_mode(self, metrics):
        self.metric_vars = {}
        for (label_var, value_var), (label, key) in zip(self.metric_slots, metrics):
            label_var.set(label.upper())
            value_var.set("—")
            self.metric_vars[key] = value_var

    def _set_prediction(self, text, color):
        self.prediction_var.set(text)
        self.prediction_label.config(fg=color)

    # ========================================================
    # CHART
    # ========================================================

    def _style_chart(self):
        self.ax.set_facecolor(PANEL)
        self.ax.set_ylim(0, 1)
        self.ax.tick_params(colors=MUTED, labelsize=9)
        self.ax.set_xlabel("Time (seconds)", color=MUTED, fontsize=9)
        self.ax.set_ylabel("Coefficient", color=MUTED, fontsize=9)
        self.ax.grid(True, alpha=0.15)
        for spine in self.ax.spines.values():
            spine.set_color(BORDER)

    def _draw_thresholds(self):
        self.ax.axhline(VIOLENCE_THRESHOLD, color=WARNING, linestyle="--",
                        linewidth=1, label=f"classification {VIOLENCE_THRESHOLD:.2f}")
        self.ax.axhline(EARLY_EXIT_THRESHOLD, color=DANGER, linestyle=":",
                        linewidth=1, label=f"early exit / alert {EARLY_EXIT_THRESHOLD:.2f}")
        self.ax.legend(fontsize=7, facecolor=PANEL, edgecolor=BORDER,
                       labelcolor=TEXT, loc="upper left")

    # ========================================================
    # LIVE CAMERA MODE
    # ========================================================

    def toggle_live(self):
        if self.live is not None or self.live_starting:
            self.stop_live()
        else:
            self.start_live()

    def selected_model_key(self):
        label = self.model_var.get()
        for key, lbl in MODEL_OPTIONS:
            if lbl == label:
                return key
        return DEFAULT_MODEL

    def _update_subtitle(self):
        key = self.selected_model_key()
        stages = {
            "x3d_rwf": "X3D-M (RWF-2000) temporal classifier, 16 frames / 3 s window",
            "x3d_rwfrlvs": "X3D-M (RWF-2000 + RLVS) temporal classifier, 16 frames / 3 s window",
            "agcn": "YOLOv8s-pose keypoints  →  2s-AGCN skeleton classifier, 3 s window",
            "ensemble": "X3D-M (RWF+RLVS)  +  YOLOv8s-pose → 2s-AGCN  (mean probability)",
        }[key]
        self.subtitle_var.set(
            f"YOLOv8n spatial gatekeeper  →  {stages}  →  "
            f"alert > {EARLY_EXIT_THRESHOLD:.2f} or {CONFIRM_WINDOWS}× ≥ {VIOLENCE_THRESHOLD:.2f}")

    def _load_x3d(self, weights, status):
        if weights not in self._x3d_cache:
            if status:
                status(f"Loading X3D-M ({weights})...")
            model = load_model(resolve_weights(weights))
            # Warm-up pass so the first real window isn't slowed by CUDA init.
            classify_tensor(model, torch.zeros(1, 3, NUM_FRAMES, *FRAME_SIZE, device=DEVICE))
            self._x3d_cache[weights] = model
        return self._x3d_cache[weights]

    def _load_pose(self, status):
        if self._pose_clf is None:
            if status:
                status("Loading YOLOv8s-pose + 2s-AGCN skeleton model...")
            self._pose_clf = load_pose_classifier()
            dummy = np.zeros((360, 640, 3), np.uint8)
            self._pose_clf.detect(dummy)                       # warm-up
        return self._pose_clf

    def ensure_models(self, status=None, key=None):
        """Load the YOLO gate + the selected classifier (cached per model)."""
        key = key or self.selected_model_key()
        labels = dict(MODEL_OPTIONS)
        with self.models_lock:
            if not hasattr(self, "_x3d_cache"):
                self._x3d_cache, self._pose_clf, self._classifiers = {}, None, {}
            if self.yolo_model is None:
                if status:
                    status("Loading YOLOv8n gatekeeper...")
                self.yolo_model = YOLO(resolve_weights(YOLO_WEIGHTS))
            if key not in self._classifiers:
                if key == "x3d_rwf":
                    clf = X3DClassifier(self._load_x3d(X3D_WEIGHTS, status), labels[key])
                elif key == "x3d_rwfrlvs":
                    clf = X3DClassifier(self._load_x3d(X3D_RWFRLVS_WEIGHTS, status), labels[key])
                elif key == "agcn":
                    clf = PoseClassifier(self._load_pose(status), labels[key])
                else:
                    rgb = X3DClassifier(self._load_x3d(X3D_RWFRLVS_WEIGHTS, status),
                                        labels["x3d_rwfrlvs"])
                    clf = EnsembleClassifier(rgb, PoseClassifier(self._load_pose(status),
                                                                 labels["agcn"]), labels[key])
                self._classifiers[key] = clf
            self.classifier = self._classifiers[key]
            self.x3d_model = getattr(self.classifier, "model", None) or \
                getattr(getattr(self.classifier, "rgb", None), "model", None)
            return self.classifier

    def start_live(self):
        if self.running:
            messagebox.showinfo("Busy", "Wait for the video analysis to finish.")
            return

        self.stop_playback()
        self.live_starting = True
        self.live_button.config(text="  ■  Stop Live Camera  ")
        self.select_button.config(state="disabled")
        self.analyze_button.config(state="disabled")
        self.camera_combo.config(state="disabled")
        self.model_combo.config(state="disabled")

        camera_index = int(self.camera_var.get().split()[-1])
        record = bool(self.record_var.get())
        self.record_check.config(state="disabled")
        self.file_var.set(f"Webcam  •  {self.camera_var.get()}"
                          + ("  •  ● recording" if record else ""))
        self.source_caption.config(text="Live input")
        self.preview_title.config(text="LIVE CAMERA")
        self.result_title.config(text="LIVE STATUS")
        self.progress.config(mode="indeterminate")
        self.progress.start(12)
        self._set_metric_mode(LIVE_METRICS)
        self._set_prediction("STARTING…", MUTED)
        self.coefficient_var.set("Loading models and opening camera")
        self.result_badge.config(text="STARTING", bg="#2b2530", fg=WARNING)
        self.playback.pack_forget()
        self.ax.clear()
        self._style_chart()
        self.canvas.draw_idle()
        self.last_chart_len = -1
        self.last_live_frame_id = -1

        model_key = self.selected_model_key()

        def worker():
            try:
                clf = self.ensure_models(self.update_status, key=model_key)
                self.update_status(f"Opening camera {camera_index}...")
                detector = LiveDetector(self.x3d_model, self.yolo_model,
                                        camera_index, record=record, classifier=clf)
                detector.start()
                self.after(0, lambda: self._live_started(detector))
            except Exception as exc:
                traceback.print_exc()
                self.after(0, lambda e=exc: self._live_failed(
                    f"{type(e).__name__}: {e}"))

        threading.Thread(target=worker, daemon=True).start()

    def _live_started(self, detector):
        self.live_starting = False
        if not self.live_button.cget("text").strip().startswith("■"):
            # User pressed stop while models were loading.
            detector.stop()
            return
        self.live = detector
        self.status_var.set("Live — waiting for camera frames")
        self._live_tick()

    def _live_failed(self, message):
        self.live_starting = False
        self.stop_live()
        self.result_badge.config(text="ERROR", bg="#34202a", fg=DANGER)
        self._set_prediction("CAMERA ERROR", DANGER)
        self.status_var.set("Live camera failed")
        messagebox.showerror("Live camera", message)

    def stop_live(self):
        if self.live_job is not None:
            try:
                self.after_cancel(self.live_job)
            except Exception:
                pass
            self.live_job = None

        detector, self.live = self.live, None
        if detector is not None:
            detector.stop()

        self.live_starting = False
        self.live_button.config(text="  ●  Start Live Camera  ")
        self.select_button.config(state="normal")
        self.analyze_button.config(state="normal")
        self.camera_combo.config(state="readonly")
        self.model_combo.config(state="readonly")
        self.record_check.config(state="normal")
        self.progress.stop()
        self.progress.config(mode="determinate", value=0)
        self.playback.pack(fill="x", padx=18, pady=(0, 14))
        self.video_card.config(highlightbackground=BORDER)

        if detector is not None:
            self.result_badge.config(text="STOPPED", bg=PANEL_2, fg=MUTED)
            self.frame_badge.config(text="Camera stopped", bg=PANEL_2, fg=MUTED)
            saved = detector.saved_session
            self.status_var.set(
                f"Live session stopped  •  {detector.alert_count} alert(s)  •  "
                f"peak coefficient {detector.peak_prob:.3f}"
                + ("  •  recording saved — click Review Sessions" if saved else "")
            )
            if saved and getattr(self, "_closing", False) is False:
                self.file_var.set(f"Last session  •  {os.path.basename(saved)}")
                self.source_caption.config(text="Recorded — open “Review Sessions” to replay it")

    def open_review(self, session_name=None):
        window = getattr(self, "review_window", None)
        if window is not None and window.winfo_exists():
            window.refresh_sessions(select=session_name)
            window.lift()
            window.focus_force()
            return
        self.review_window = SessionReviewWindow(self, session_name)

    def _live_tick(self):
        detector = self.live
        if detector is None:
            return

        snap = detector.snapshot()

        if snap["error"]:
            self._live_failed(snap["error"])
            return

        prob = snap["prob"]
        alert = snap["alert_active"]

        # ---- video ----
        if snap["frame"] is not None and snap["frame_id"] != self.last_live_frame_id:
            self.last_live_frame_id = snap["frame_id"]
            shown = draw_overlay(snap["frame"], snap["boxes"], prob, alert=alert)
            if snap.get("pose_dets"):
                import pose_model
                pose_model.draw_skeletons(shown, snap["pose_dets"])
            self._display_video_frame(shown, fast=True)

        # ---- status ----
        if not snap["camera_ready"]:
            state, color, badge = "CONNECTING…", MUTED, ("CONNECTING", PANEL_2, MUTED)
            status = "Opening camera..."
        elif alert:
            state, color, badge = "VIOLENCE DETECTED", DANGER, ("ALERT", "#38212a", DANGER)
            status = f"ALERT  •  violence coefficient {prob:.3f}" if prob is not None \
                else "ALERT"
        elif not snap["gate_open"]:
            state, color, badge = "MONITORING", SUCCESS, ("NO PEOPLE", "#173229", SUCCESS)
            status = f"YOLO scanning for people  •  {detector.classifier.short} idle (frames bypassed)"
        elif prob is None:
            state, color, badge = "PERSON DETECTED", WARNING, ("ANALYSING", "#2b2530", WARNING)
            status = f"Person detected  •  collecting 3-second window for {detector.classifier.short}"
        elif prob >= VIOLENCE_THRESHOLD:
            state, color, badge = "SUSPICIOUS", WARNING, ("SUSPICIOUS", "#2b2530", WARNING)
            status = f"{detector.classifier.short} coefficient {prob:.3f} ≥ {VIOLENCE_THRESHOLD:.2f}  •  confirming"
        else:
            state, color, badge = "NON-VIOLENCE", SUCCESS, ("CLEAR", "#173229", SUCCESS)
            status = f"Person(s) in view  •  coefficient {prob:.3f}"

        self._set_prediction(state, color)
        self.result_badge.config(text=badge[0], bg=badge[1], fg=badge[2])
        self.status_var.set(status)
        self.video_card.config(highlightbackground=DANGER if alert else BORDER)
        self.frame_badge.config(
            text=f"● LIVE  •  {snap['elapsed']:.0f}s",
            bg="#38212a" if alert else PANEL_2,
            fg=DANGER if alert else SUCCESS
        )
        parts = snap.get("parts") or {}
        parts_text = ("   (" + "  •  ".join(f"{k} {v:.2f}" for k, v in parts.items()) + ")"
                      if len(parts) > 1 else "")
        self.coefficient_var.set(
            f"Violence coefficient  •  {prob:.4f} ({prob * 100:.1f}%){parts_text}"
            if prob is not None else "Violence coefficient  •  —"
        )

        # ---- metrics ----
        total = max(1, snap["total_frames"])
        m = self.metric_vars
        m["current"].set(f"{prob:.3f}" if prob is not None else "—")
        m["peak"].set(f"{snap['peak']:.3f}")
        m["fps"].set(f"{snap['fps']:.1f}")
        m["people"].set(str(snap["people"]))
        m["chunks"].set(str(snap["x3d_windows"]))
        m["latency"].set(f"{snap['infer_ms']:.0f} ms" if snap["infer_ms"] else "—")
        m["reduction"].set(f"{snap['bypassed'] / total * 100:.1f}%")
        m["alerts"].set(str(snap["alert_count"]))

        # ---- events ----
        for event in detector.pop_events():
            line = (f"{event['time'].strftime('%H:%M:%S')}  VIOLENCE  "
                    f"{event['prob']:.3f}  ({event['reason']})")
            self.event_list.insert(0, line)
            self.event_list.itemconfig(0, fg=DANGER)
            self.event_paths.insert(0, event.get("clip_path") or event.get("snapshot_path"))

        # ---- chart (≈ once per second) ----
        now = time.monotonic()
        history = snap["history"]
        if now - self.last_chart_update >= 1.0 and len(history) != self.last_chart_len:
            self.last_chart_update = now
            self.last_chart_len = len(history)
            self._draw_live_chart(history, snap["elapsed"])

        self.live_job = self.after(30, self._live_tick)

    def _draw_live_chart(self, history, elapsed):
        self.ax.clear()
        self._style_chart()

        start = max(0.0, elapsed - CHART_WINDOW_SEC)
        points = [(t, p) for t, p in history if t >= start]
        if points:
            times, probs = zip(*points)
            self.ax.plot(times, probs, color=ACCENT, marker="o", linewidth=2,
                         markersize=4)
            hot = [(t, p) for t, p in points if p >= VIOLENCE_THRESHOLD]
            if hot:
                ht, hp = zip(*hot)
                self.ax.scatter(ht, hp, color=DANGER, s=30, zorder=3)

        self.ax.set_xlim(start, max(start + CHART_WINDOW_SEC, elapsed))
        self._draw_thresholds()
        self.canvas.draw_idle()

    def open_detections_folder(self):
        os.makedirs(DETECTIONS_DIR, exist_ok=True)
        self._open_path(DETECTIONS_DIR)

    def open_selected_event(self, _event=None):
        selection = self.event_list.curselection()
        if not selection:
            return
        path = self.event_paths[selection[0]]
        if path and os.path.exists(path):
            self._open_path(path)

    @staticmethod
    def _open_path(path):
        try:
            if sys.platform.startswith("win"):
                os.startfile(path)
            elif sys.platform == "darwin":
                os.system(f'open "{path}"')
            else:
                os.system(f'xdg-open "{path}"')
        except Exception as exc:
            messagebox.showerror("Open", str(exc))

    # ========================================================
    # VIDEO SELECTION
    # ========================================================

    def select_video(self):
        path = filedialog.askopenfilename(
            title="Select video",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.webm"),
                ("MP4", "*.mp4"),
                ("AVI", "*.avi"),
                ("All files", "*.*")
            ]
        )
        if not path:
            return

        self.stop_playback()

        self.video_path = path
        self.file_var.set(os.path.basename(path))
        self.source_caption.config(text="Input video")
        self.preview_title.config(text="VIDEO PREVIEW")
        self.result_title.config(text="ANALYSIS RESULT")
        self.status_var.set("Video selected — press Play to preview")
        self.progress["value"] = 0

        metadata_cap = cv2.VideoCapture(path)
        self.video_fps = metadata_cap.get(cv2.CAP_PROP_FPS)
        if not self.video_fps or np.isnan(self.video_fps) or self.video_fps <= 0:
            self.video_fps = 30.0
        self.video_total_frames = int(metadata_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        metadata_cap.release()

        self.video_current_frame = 0
        self.seek_scale.config(from_=0, to=max(0, self.video_total_frames - 1))
        self.seek_var.set(0)

        self._set_prediction("—", TEXT)
        self.coefficient_var.set("—")
        self.result_badge.config(text="READY", bg="#1d2a43", fg=ACCENT)
        self._set_metric_mode(FILE_METRICS)
        self.frame_badge.config(text="Input preview", bg=PANEL_2, fg=MUTED)

        self.ax.clear()
        self._style_chart()
        self.canvas.draw_idle()

        self.video_cap = cv2.VideoCapture(path)
        ret, frame = self.video_cap.read()
        if ret:
            self.video_current_frame = 0
            self._display_video_frame(frame)
            self._update_time_display()
        else:
            self.video_cap.release()
            self.video_cap = None

    # ========================================================
    # VIDEO PLAYBACK
    # ========================================================

    def _display_video_frame(self, frame_bgr, fast=False):
        if frame_bgr is None:
            return

        max_w = max(self.preview_container.winfo_width() - 20, 500)
        max_h = max(self.preview_container.winfo_height() - 20, 300)

        if fast:
            # Live mode: cv2 resize is much cheaper than PIL LANCZOS at 30 fps.
            h, w = frame_bgr.shape[:2]
            scale = min(max_w / w, max_h / h)
            if scale != 1.0:
                frame_bgr = cv2.resize(
                    frame_bgr, (max(1, int(w * scale)), max(1, int(h * scale))),
                    interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
                )
            image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        else:
            image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            image.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)

        self.preview_photo = ImageTk.PhotoImage(image=image)
        self.preview_label.config(image=self.preview_photo, text="")

    def toggle_playback(self):
        if not self.video_path:
            messagebox.showwarning("No video selected", "Please select a video first.")
            return
        if self.playing:
            self.pause_playback()
        else:
            self.start_playback()

    def start_playback(self):
        if self.video_cap is None:
            self.video_cap = cv2.VideoCapture(self.video_path)
        if self.video_total_frames <= 0:
            return
        if self.video_current_frame >= self.video_total_frames - 1:
            self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.video_current_frame = 0
            self.seek_var.set(0)

        self.playing = True
        self.play_button.config(text="❚❚  Pause")
        self._play_next_frame()

    def pause_playback(self):
        self.playing = False
        self.play_button.config(text="▶  Play")
        if self.play_job is not None:
            try:
                self.after_cancel(self.play_job)
            except Exception:
                pass
            self.play_job = None

    def stop_playback(self):
        self.playing = False
        if hasattr(self, "play_button"):
            self.play_button.config(text="▶  Play")
        if getattr(self, "play_job", None) is not None:
            try:
                self.after_cancel(self.play_job)
            except Exception:
                pass
            self.play_job = None
        if getattr(self, "video_cap", None) is not None:
            self.video_cap.release()
            self.video_cap = None

        self.video_current_frame = 0
        if hasattr(self, "seek_var"):
            self._updating_seekbar = True
            self.seek_var.set(0)
            self._updating_seekbar = False
        if hasattr(self, "time_var"):
            self._update_time_display()

    def _play_next_frame(self):
        if not self.playing or self.video_cap is None:
            return

        ret, frame = self.video_cap.read()
        if not ret:
            self.pause_playback()
            return

        self.video_current_frame = max(
            0, int(self.video_cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        )
        self._display_video_frame(frame)
        self._updating_seekbar = True
        self.seek_var.set(self.video_current_frame)
        self._updating_seekbar = False
        self._update_time_display()

        delay = max(1, int(1000 / max(self.video_fps, 1)))
        self.play_job = self.after(delay, self._play_next_frame)

    def _begin_seek(self, event=None):
        if self.playing:
            self.pause_playback()

        # Snap the tk.Scale to the mouse pointer instead of stepping.
        if event and hasattr(event, "x"):
            widget = event.widget
            width = widget.winfo_width()
            if width > 0:
                min_val = widget.cget("from")
                max_val = widget.cget("to")
                padding = 15
                trough_width = width - 2 * padding
                x = max(0, min(event.x - padding, trough_width))
                if trough_width > 0:
                    self.seek_var.set(min_val + (x / trough_width) * (max_val - min_val))

    def _finish_seek(self, _event=None):
        if not self.video_path or self.video_total_frames <= 0:
            return
        self._seek_to_frame(int(float(self.seek_var.get())))

    def on_seek(self, value):
        if getattr(self, "_updating_seekbar", False):
            return
        if not self.video_path or self.video_total_frames <= 0:
            return
        try:
            frame_number = int(float(value))
        except (ValueError, TypeError):
            return
        self._seek_to_frame(frame_number)

    def _seek_to_frame(self, frame_number):
        if not self.video_path or self.video_total_frames <= 0:
            return
        frame_number = max(0, min(int(frame_number), self.video_total_frames - 1))

        if self.video_cap is None:
            self.video_cap = cv2.VideoCapture(self.video_path)
        if not self.video_cap.isOpened():
            return

        self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = self.video_cap.read()
        if ret:
            self.video_current_frame = frame_number
            self._display_video_frame(frame)
            self._update_time_display()

    def _update_time_display(self):
        fps = max(self.video_fps, 1.0)
        current = self.video_current_frame / fps
        total = self.video_total_frames / fps if self.video_total_frames > 0 else 0

        def fmt(seconds):
            return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"

        self.time_var.set(f"{fmt(current)} / {fmt(total)}")

    # ========================================================
    # VIDEO FILE ANALYSIS
    # ========================================================

    def start_analysis(self):
        if self.running or self.live is not None:
            return
        if not self.video_path:
            messagebox.showwarning("No video selected", "Please select a video first.")
            return

        self.pause_playback()
        self.running = True
        self.select_button.config(state="disabled")
        self.analyze_button.config(state="disabled")
        self.live_button.config(state="disabled")
        self.model_combo.config(state="disabled")
        self._analysis_model_key = self.selected_model_key()
        self._analysis_full_scan = bool(self.fullscan_var.get())
        self.progress["value"] = 0
        self.result_badge.config(text="RUNNING", bg="#2b2530", fg=WARNING)
        self.status_var.set("Loading models...")

        threading.Thread(target=self.analysis_worker, daemon=True).start()

    def analysis_worker(self):
        try:
            self.ensure_models(self.update_status, key=self._analysis_model_key)
            result = self.run_pipeline()
            try:
                self.update_status("Saving analysis for review...")
                result["session"] = self.save_video_session(result)
            except Exception:
                traceback.print_exc()
                result["session"] = None
            self.after(0, lambda: self.display_result(result))
        except Exception as exc:
            traceback.print_exc()
            self.after(0, lambda e=exc: messagebox.showerror(
                "Analysis Error",
                f"{type(e).__name__}: {e}\n\nSee the terminal for the complete traceback."
            ))
            self.update_status("Analysis failed")
            self.after(0, lambda: self.result_badge.config(
                text="ERROR", bg="#34202a", fg=DANGER))
        finally:
            self.after(0, self.analysis_finished)

    # CORE YOLO -> X3D -> EARLY EXIT PIPELINE (offline video)
    def run_pipeline(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {self.video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0 or np.isnan(fps):
            fps = 30.0

        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_video_frames <= 0:
            total_video_frames = 1

        duration = total_video_frames / fps
        chunk_frames_target = int(CHUNK_DURATION_SEC * fps)
        min_frames_for_short_chunk = int(1.0 * fps)

        processed_frames = 0
        routed_frames = 0
        x3d_chunks = 0
        buffer = []
        recording_chunk = False

        full_scan = bool(getattr(self, "_analysis_full_scan", False))
        peak_prob_seen = -1.0
        times = []
        probabilities = []
        early_exit = False
        early_exit_time = None
        peak_frame = None

        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                if recording_chunk and len(buffer) >= min_frames_for_short_chunk:
                    end_sec = processed_frames / fps
                    probability = self.predict_chunk(buffer)
                    times.append(end_sec)
                    probabilities.append(probability)
                    x3d_chunks += 1
                    if probability > peak_prob_seen:
                        peak_prob_seen = probability
                        peak_frame = buffer[len(buffer) // 2].copy()
                    if probability > EARLY_EXIT_THRESHOLD and not early_exit:
                        early_exit = True
                        early_exit_time = end_sec
                break

            processed_frames += 1
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            current_sec = processed_frames / fps

            # STATE 1 — YOLO GATEKEEPER
            if not recording_chunk:
                if processed_frames % YOLO_SKIP_FRAMES == 0:
                    results = self.yolo_model(frame_rgb, classes=[0], verbose=False, device=DEVICE)
                    person_detected = len(results[0].boxes) > 0

                    if person_detected:
                        self.update_status(
                            f"{current_sec:.1f}s  •  YOLO detected person  •  "
                            "capturing 3-second chunk"
                        )
                        recording_chunk = True
                        buffer = [frame_rgb]
                        routed_frames += 1
                    else:
                        self.update_status(f"{current_sec:.1f}s  •  YOLO scanning for people")
                    self.update_progress(processed_frames / total_video_frames * 100)

            # STATE 2 — COLLECT X3D CHUNK
            else:
                buffer.append(frame_rgb)
                routed_frames += 1

                if len(buffer) == chunk_frames_target:
                    start_sec = (processed_frames - chunk_frames_target) / fps
                    end_sec = current_sec
                    self.update_status(
                        f"{start_sec:.1f}s–{end_sec:.1f}s  •  {self.classifier.short} analysing chunk"
                    )

                    probability = self.predict_chunk(buffer)
                    times.append(end_sec)
                    probabilities.append(probability)
                    x3d_chunks += 1
                    if probability > peak_prob_seen:
                        peak_prob_seen = probability
                        peak_frame = buffer[len(buffer) // 2].copy()

                    self.update_status(
                        f"{end_sec:.1f}s  •  violence coefficient = {probability:.3f}"
                    )
                    self.update_progress(processed_frames / total_video_frames * 100)

                    # EARLY EXIT (full scan: note it, keep going for the review timeline)
                    if probability > EARLY_EXIT_THRESHOLD and not early_exit:
                        early_exit = True
                        early_exit_time = end_sec
                        self.update_status(
                            f"EARLY EXIT  •  coefficient {probability:.3f} > "
                            f"{EARLY_EXIT_THRESHOLD:.2f}"
                            + ("  •  full scan continues" if full_scan else "")
                        )
                        if not full_scan:
                            break

                    buffer = []
                    recording_chunk = False

        cap.release()

        bypassed = max(0, total_video_frames - routed_frames)
        reduction = bypassed / total_video_frames * 100

        if probabilities:
            peak_idx = int(np.argmax(probabilities))
            max_probability = float(probabilities[peak_idx])
            peak_time = float(times[peak_idx])
        else:
            max_probability = 0.0
            peak_time = 0.0

        prediction = "VIOLENCE" if max_probability >= VIOLENCE_THRESHOLD else "NON-VIOLENCE"

        return {
            "prediction": prediction,
            "max_probability": max_probability,
            "peak_time": peak_time,
            "duration": duration,
            "x3d_chunks": x3d_chunks,
            "triggered_chunks": x3d_chunks,
            "routed_frames": routed_frames,
            "bypassed_frames": bypassed,
            "reduction": reduction,
            "early_exit": early_exit,
            "early_exit_time": early_exit_time,
            "peak_frame": peak_frame,
            "times": times,
            "probabilities": probabilities,
            "fps": fps,
            "full_scan": full_scan,
            "frames": total_video_frames,
        }

    def save_video_session(self, result):
        """Save a video analysis as a session so Review Sessions can replay it."""
        started = datetime.now()
        name = started.strftime("video_%Y%m%d_%H%M%S")
        folder = os.path.join(SESSIONS_DIR, name)
        os.makedirs(folder, exist_ok=True)

        src = os.path.abspath(self.video_path)
        ext = os.path.splitext(src)[1] or ".mp4"
        if os.path.getsize(src) <= VIDEO_COPY_MAX_MB * 1024 * 1024:
            shutil.copy2(src, os.path.join(folder, "recording" + ext))
            recording = "recording" + ext
        else:
            recording = src                       # too big: reference the original

        history = [[round(float(t), 3), round(float(p), 5)]
                   for t, p in zip(result["times"], result["probabilities"])]
        # Same alert rule as live mode, over consecutive analysed chunks.
        events, run = [], 0
        for t, p in history:
            run = run + 1 if p >= VIOLENCE_THRESHOLD else 0
            if p > EARLY_EXIT_THRESHOLD or run >= CONFIRM_WINDOWS:
                reason = (f"> {EARLY_EXIT_THRESHOLD:.2f}" if p > EARLY_EXIT_THRESHOLD
                          else f"{CONFIRM_WINDOWS} windows ≥ {VIOLENCE_THRESHOLD:.2f}")
                events.append({"t": t, "prob": p, "reason": reason})
                run = 0
        meta = {
            "type": "video",
            "started": started.isoformat(timespec="seconds"),
            "source_video": src,
            "recording": recording,
            "fps": result["fps"],
            "duration": round(result["duration"], 2),
            "model": self.classifier.label,
            "full_scan": result["full_scan"],
            "prediction": result["prediction"],
            "frames": result["frames"],
            "x3d_windows": result["x3d_chunks"],
            "peak": round(result["max_probability"], 5),
            "alerts": len(events),
            "thresholds": {
                "violence": VIOLENCE_THRESHOLD,
                "alert": EARLY_EXIT_THRESHOLD,
                "confirm_windows": CONFIRM_WINDOWS,
                "window_sec": CHUNK_DURATION_SEC,
            },
            "history": history,
            "events": events,
        }
        with open(os.path.join(folder, "session.json"), "w") as f:
            json.dump(meta, f, indent=1)
        return name

    def predict_chunk(self, buffer):
        prob = self.classifier.predict_clip(buffer)[0]
        return 0.0 if prob is None else prob

    # ========================================================
    # RESULT DISPLAY (video file)
    # ========================================================

    def display_result(self, result):
        self.current_result = result
        self._set_metric_mode(FILE_METRICS)

        self.coefficient_var.set(
            f'Violence coefficient  •  {result["max_probability"]:.4f} '
            f'({result["max_probability"] * 100:.2f}%)'
        )

        violent = result["prediction"] == "VIOLENCE"
        if violent:
            self._set_prediction("VIOLENCE DETECTED", DANGER)
            self.result_badge.config(text="DETECTED", bg="#38212a", fg=DANGER)
        else:
            self._set_prediction("NON-VIOLENCE", SUCCESS)
            self.result_badge.config(text="CLEAR", bg="#173229", fg=SUCCESS)

        m = self.metric_vars
        m["peak_time"].set(f'{result["peak_time"]:.1f} s')
        m["duration"].set(f'{result["duration"]:.1f} s')
        m["chunks"].set(str(result["x3d_chunks"]))
        m["triggered"].set(str(result["triggered_chunks"]))
        m["bypassed"].set(str(result["bypassed_frames"]))
        m["x3d"].set(str(result["routed_frames"]))
        m["reduction"].set(f'{result["reduction"]:.1f}%')
        m["early_exit"].set(
            f'YES  @ {result["early_exit_time"]:.1f}s' if result["early_exit"] else "NO"
        )

        if result["peak_frame"] is not None:
            self.show_preview(result["peak_frame"])
            self.frame_badge.config(
                text=f'Peak detection  •  {result["peak_time"]:.1f}s',
                bg="#2b2030" if violent else PANEL_2,
                fg=DANGER if violent else MUTED
            )

        self.ax.clear()
        self._style_chart()
        if result["times"]:
            self.ax.plot(result["times"], result["probabilities"], color=ACCENT,
                         marker="o", linewidth=2, markersize=5)
        self._draw_thresholds()
        self.canvas.draw_idle()

        self.progress["value"] = 100
        saved = result.get("session")
        self.update_status(
            f'Finished  •  {result["prediction"]}  •  '
            f'coefficient {result["max_probability"]:.3f}'
            + ("  •  saved — click Review Sessions to replay with the timeline" if saved else "")
        )
        if saved:
            self.last_video_session = saved
            self.source_caption.config(text="Saved — open “Review Sessions” to replay it")

    # ========================================================
    # PREVIEW / STATUS
    # ========================================================

    def show_preview(self, frame_rgb):
        image = Image.fromarray(frame_rgb)
        max_w = max(self.preview_container.winfo_width() - 20, 500)
        max_h = max(self.preview_container.winfo_height() - 20, 400)
        image.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        self.preview_photo = ImageTk.PhotoImage(image=image)
        self.preview_label.config(image=self.preview_photo, text="")

    def update_status(self, message):
        self.after(0, self.status_var.set, message)

    def update_progress(self, value):
        value = max(0, min(100, value))
        self.after(0, lambda: self.progress.configure(value=value))

    def analysis_finished(self):
        self.running = False
        self.select_button.config(state="normal")
        self.analyze_button.config(state="normal")
        self.live_button.config(state="normal")
        self.model_combo.config(state="readonly")

    def destroy(self):
        self._closing = True
        try:
            self.stop_live()
        except Exception:
            pass
        try:
            self.stop_playback()
        except Exception:
            pass
        super().destroy()


if __name__ == "__main__":
    print("==============================================")
    print("       VIOLENCE DETECTION GUI")
    print("==============================================")
    print(f"Running on: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("GPU: CUDA unavailable — using CPU")
    print("==============================================")

    app = ViolenceGUI()
    app.mainloop()
