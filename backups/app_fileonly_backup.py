import os
import threading
import traceback
from collections import OrderedDict

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import torch
import torch.nn as nn
from ultralytics import YOLO
from PIL import Image, ImageTk, ImageDraw

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ============================================================
# MODEL / PIPELINE CONFIGURATION
# ============================================================

X3D_WEIGHTS = "rwf_x3d_bestest.pth"
YOLO_WEIGHTS = "yolov8n.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_FRAMES = 16
FRAME_SIZE = (256, 256)
CHUNK_DURATION_SEC = 3.0
YOLO_SKIP_FRAMES = 15
EARLY_EXIT_THRESHOLD = 0.85
VIOLENCE_THRESHOLD = 0.50

KINETICS_MEAN = [0.45, 0.45, 0.45]
KINETICS_STD = [0.225, 0.225, 0.225]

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


def load_model(weights_path):
    print("Loading X3D-M Action Classifier...")

    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"X3D checkpoint not found:\n{os.path.abspath(weights_path)}"
        )

    model = torch.hub.load(
        "facebookresearch/pytorchvideo",
        "x3d_m",
        pretrained=False
    )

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
    model = model.to(DEVICE)
    model.eval()

    print(f"X3D-M loaded on: {DEVICE}")
    return model


def preprocess_buffer(frames_list, num_frames=16, frame_size=(256, 256)):
    resized = [cv2.resize(frame, frame_size) for frame in frames_list]
    resized_arr = np.array(resized)

    if len(resized_arr) < num_frames:
        raise ValueError(
            f"X3D needs at least {num_frames} frames; got {len(resized_arr)}."
        )

    indices = np.linspace(0, len(resized_arr) - 1, num_frames).astype(int)
    sampled = resized_arr[indices]
    sampled = sampled.transpose((3, 0, 1, 2))

    tensor = torch.from_numpy(sampled).float() / 255.0

    mean = torch.tensor(KINETICS_MEAN, dtype=torch.float32).view(3, 1, 1, 1)
    std = torch.tensor(KINETICS_STD, dtype=torch.float32).view(3, 1, 1, 1)

    tensor = (tensor - mean) / std
    return tensor.unsqueeze(0).to(DEVICE)


class ViolenceGUI(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("Violence Detection System")
        self.geometry("1540x940")
        self.minsize(1280, 800)
        self.configure(bg=BG)

        self.video_path = None
        self.x3d_model = None
        self.yolo_model = None
        self.running = False
        self.preview_photo = None
        self.times = []
        self.probabilities = []
        self.current_result = None

        # Video playback state
        self.video_cap = None
        self.video_fps = 30.0
        self.video_total_frames = 0
        self.video_current_frame = 0
        self.playing = False
        self.play_job = None

        self.status_var = tk.StringVar(value="Ready — select a video to begin")
        self.file_var = tk.StringVar(value="No video selected")

        self._setup_style()
        self._build_gui()

    # ========================================================
    # STYLE
    # ========================================================

    def _setup_style(self):
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure(
            ".",
            background=BG,
            foreground=TEXT,
            font=("Segoe UI", 10)
        )

        style.configure(
            "TFrame",
            background=BG
        )

        style.configure(
            "Panel.TFrame",
            background=PANEL
        )

        style.configure(
            "TLabel",
            background=BG,
            foreground=TEXT
        )

        style.configure(
            "Muted.TLabel",
            background=BG,
            foreground=MUTED
        )

        style.configure(
            "Panel.TLabel",
            background=PANEL,
            foreground=TEXT
        )

        style.configure(
            "PanelMuted.TLabel",
            background=PANEL,
            foreground=MUTED
        )

        style.configure(
            "Title.TLabel",
            background=BG,
            foreground=TEXT,
            font=("Segoe UI", 25, "bold")
        )

        style.configure(
            "Subtitle.TLabel",
            background=BG,
            foreground=MUTED,
            font=("Segoe UI", 10)
        )

        style.configure(
            "CardTitle.TLabel",
            background=PANEL,
            foreground=MUTED,
            font=("Segoe UI", 9)
        )

        style.configure(
            "Metric.TLabel",
            background=PANEL,
            foreground=TEXT,
            font=("Segoe UI", 17, "bold")
        )

        style.configure(
            "SmallMetric.TLabel",
            background=PANEL,
            foreground=TEXT,
            font=("Segoe UI", 10, "bold")
        )

        style.configure(
            "Primary.TButton",
            background=ACCENT,
            foreground=WHITE,
            borderwidth=0,
            padding=(18, 10),
            font=("Segoe UI", 10, "bold")
        )
        style.map(
            "Primary.TButton",
            background=[("active", ACCENT_HOVER), ("disabled", "#33405c")],
            foreground=[("disabled", "#8994aa")]
        )

        style.configure(
            "Secondary.TButton",
            background=PANEL_2,
            foreground=TEXT,
            borderwidth=1,
            padding=(16, 9),
            font=("Segoe UI", 10)
        )
        style.map(
            "Secondary.TButton",
            background=[("active", "#202d47"), ("disabled", "#182238")],
            foreground=[("disabled", "#69758b")]
        )

        style.configure(
            "Dark.Horizontal.TProgressbar",
            troughcolor=PANEL_2,
            background=ACCENT,
            bordercolor=PANEL_2,
            lightcolor=ACCENT,
            darkcolor=ACCENT,
            thickness=7
        )

    # ========================================================
    # GUI
    # ========================================================

    def _build_gui(self):
        # Header
        header = ttk.Frame(self, padding=(28, 22, 28, 12))
        header.pack(fill="x")

        title_row = ttk.Frame(header)
        title_row.pack(fill="x")

        ttk.Label(
            title_row,
            text="Violence Detection System",
            style="Title.TLabel"
        ).pack(side="left")

        device_text = (
            f"GPU  •  {torch.cuda.get_device_name(0)}"
            if torch.cuda.is_available()
            else "CPU MODE"
        )

        self.device_badge = tk.Label(
            title_row,
            text=device_text,
            bg=PANEL_2,
            fg=SUCCESS if torch.cuda.is_available() else WARNING,
            padx=12,
            pady=6,
            font=("Segoe UI", 9, "bold")
        )
        self.device_badge.pack(side="right", pady=4)

        ttk.Label(
            header,
            text="YOLOv8n spatial gatekeeper  →  X3D-M temporal classifier  →  early exit",
            style="Subtitle.TLabel"
        ).pack(anchor="w", pady=(4, 0))

        # Toolbar card
        toolbar = tk.Frame(
            self, bg=PANEL, highlightbackground=BORDER,
            highlightthickness=1
        )
        toolbar.pack(fill="x", padx=28, pady=(4, 14))

        inner = tk.Frame(toolbar, bg=PANEL)
        inner.pack(fill="x", padx=14, pady=12)

        self.select_button = ttk.Button(
            inner,
            text="  Select Video  ",
            style="Secondary.TButton",
            command=self.select_video
        )
        self.select_button.pack(side="left")

        self.analyze_button = ttk.Button(
            inner,
            text="  ▶  Analyze Video  ",
            style="Primary.TButton",
            command=self.start_analysis
        )
        self.analyze_button.pack(side="left", padx=(8, 14))

        file_area = tk.Frame(inner, bg=PANEL)
        file_area.pack(side="left", fill="x", expand=True)

        tk.Label(
            file_area,
            textvariable=self.file_var,
            bg=PANEL,
            fg=TEXT,
            font=("Segoe UI", 10, "bold"),
            anchor="w"
        ).pack(fill="x")

        tk.Label(
            file_area,
            text="Input video",
            bg=PANEL,
            fg=MUTED,
            font=("Segoe UI", 8),
            anchor="w"
        ).pack(fill="x")

        # Progress/status
        status_row = tk.Frame(self, bg=BG)
        status_row.pack(fill="x", padx=28, pady=(0, 12))

        self.progress = ttk.Progressbar(
            status_row,
            style="Dark.Horizontal.TProgressbar",
            mode="determinate",
            maximum=100,
            value=0
        )
        self.progress.pack(side="left", fill="x", expand=True)

        self.status_label = tk.Label(
            status_row,
            textvariable=self.status_var,
            bg=BG,
            fg=MUTED,
            font=("Segoe UI", 9),
            anchor="e"
        )
        self.status_label.pack(side="right", padx=(12, 0))

        # Main area
        main = tk.Frame(self, bg=BG)
        main.pack(fill="both", expand=True, padx=28, pady=(0, 18))

        # Left: video card
        video_card = tk.Frame(
            main, bg=PANEL,
            highlightbackground=BORDER,
            highlightthickness=1
        )
        video_card.pack(side="left", fill="both", expand=True)

        video_header = tk.Frame(video_card, bg=PANEL)
        video_header.pack(fill="x", padx=18, pady=(15, 8))

        tk.Label(
            video_header,
            text="VIDEO PREVIEW",
            bg=PANEL,
            fg=MUTED,
            font=("Segoe UI", 9, "bold")
        ).pack(side="left")

        self.frame_badge = tk.Label(
            video_header,
            text="Waiting for analysis",
            bg=PANEL_2,
            fg=MUTED,
            padx=9,
            pady=4,
            font=("Segoe UI", 8)
        )
        self.frame_badge.pack(side="right")

        self.preview_container = tk.Frame(
            video_card, bg="#070b14"
        )
        self.preview_container.pack(
            fill="both", expand=True, padx=18, pady=(0, 18)
        )

        self.preview_label = tk.Label(
            self.preview_container,
            text="\n\nSelect a video to preview it here\n\n",
            bg="#070b14",
            fg=MUTED,
            font=("Segoe UI", 13),
            justify="center"
        )
        self.preview_label.pack(fill="both", expand=True)

        # Video playback controls
        playback = tk.Frame(video_card, bg=PANEL)
        playback.pack(fill="x", padx=18, pady=(0, 14))

        self.play_button = ttk.Button(
            playback,
            text="▶  Play",
            style="Primary.TButton",
            command=self.toggle_playback
        )
        self.play_button.pack(side="left")

        self.stop_button = ttk.Button(
            playback,
            text="■  Stop",
            style="Secondary.TButton",
            command=self.stop_playback
        )
        self.stop_button.pack(side="left", padx=(7, 12))

        self.time_var = tk.StringVar(value="00:00 / 00:00")
        tk.Label(
            playback,
            textvariable=self.time_var,
            bg=PANEL,
            fg=MUTED,
            font=("Consolas", 9)
        ).pack(side="right")

        self.seek_var = tk.DoubleVar(value=0)
        self.seek_scale = tk.Scale(
            playback,
            variable=self.seek_var,
            from_=0,
            to=1,
            orient="horizontal",
            resolution=1,
            showvalue=False,
            command=self.on_seek,
            bg=PANEL,
            fg=MUTED,
            troughcolor=PANEL_2,
            highlightthickness=0,
            activebackground=ACCENT,
            bd=0
        )
        self.seek_scale.pack(
            side="right", fill="x", expand=True, padx=(0, 12)
        )
        # Bind the click to accurately snap the seek bar to the mouse
        self.seek_scale.bind("<ButtonPress-1>", self._begin_seek)
        self.seek_scale.bind("<ButtonRelease-1>", self._finish_seek)

        # Right: dashboard
        dashboard = tk.Frame(main, bg=BG, width=540)
        dashboard.pack(side="right", fill="y", padx=(16, 0))
        dashboard.pack_propagate(False)

        # Main result card
        result_card = tk.Frame(
            dashboard, bg=PANEL,
            highlightbackground=BORDER,
            highlightthickness=1
        )
        result_card.pack(fill="x")

        top = tk.Frame(result_card, bg=PANEL)
        top.pack(fill="x", padx=18, pady=(16, 10))

        tk.Label(
            top,
            text="ANALYSIS RESULT",
            bg=PANEL,
            fg=MUTED,
            font=("Segoe UI", 9, "bold")
        ).pack(side="left")

        self.result_badge = tk.Label(
            top,
            text="NOT RUN",
            bg=PANEL_2,
            fg=MUTED,
            padx=10,
            pady=4,
            font=("Segoe UI", 8, "bold")
        )
        self.result_badge.pack(side="right")

        self.prediction_var = tk.StringVar(value="—")
        tk.Label(
            result_card,
            textvariable=self.prediction_var,
            bg=PANEL,
            fg=TEXT,
            font=("Segoe UI", 25, "bold")
        ).pack(anchor="w", padx=18)

        self.coefficient_var = tk.StringVar(value="—")
        tk.Label(
            result_card,
            textvariable=self.coefficient_var,
            bg=PANEL,
            fg=MUTED,
            font=("Segoe UI", 10)
        ).pack(anchor="w", padx=18, pady=(0, 14))

        # Metric grid
        grid = tk.Frame(result_card, bg=PANEL)
        grid.pack(fill="x", padx=12, pady=(0, 12))

        self.metric_vars = {}
        metrics = [
            ("Peak time", "peak_time"),
            ("Duration", "duration"),
            ("X3D chunks", "chunks"),
            ("YOLO triggers", "triggered"),
            ("Frames bypassed", "bypassed"),
            ("X3D routed", "x3d"),
            ("Compute reduction", "reduction"),
            ("Early exit", "early_exit"),
        ]

        for index, (label, key) in enumerate(metrics):
            r = index // 2
            c = index % 2

            card = tk.Frame(
                grid, bg=PANEL_2,
                highlightbackground=BORDER,
                highlightthickness=1
            )
            card.grid(
                row=r, column=c,
                sticky="nsew",
                padx=5, pady=5
            )

            grid.grid_columnconfigure(c, weight=1)

            tk.Label(
                card,
                text=label.upper(),
                bg=PANEL_2,
                fg=MUTED,
                font=("Segoe UI", 7, "bold")
            ).pack(anchor="w", padx=10, pady=(8, 0))

            var = tk.StringVar(value="—")
            self.metric_vars[key] = var

            tk.Label(
                card,
                textvariable=var,
                bg=PANEL_2,
                fg=TEXT,
                font=("Segoe UI", 12, "bold")
            ).pack(anchor="w", padx=10, pady=(2, 9))

        # Full-width violence coefficient chart. (Expand dynamically so it isn't squished)
        chart_card = tk.Frame(
            self, bg=PANEL,
            highlightbackground=BORDER,
            highlightthickness=1
        )
        chart_card.pack(fill="both", expand=True, padx=28, pady=(0, 12))

        chart_header = tk.Frame(chart_card, bg=PANEL)
        chart_header.pack(fill="x", padx=18, pady=(13, 2))

        tk.Label(
            chart_header,
            text="VIOLENCE COEFFICIENT TIMELINE",
            bg=PANEL,
            fg=MUTED,
            font=("Segoe UI", 9, "bold")
        ).pack(side="left")

        tk.Label(
            chart_header,
            text="0 → 1",
            bg=PANEL_2,
            fg=MUTED,
            padx=7,
            pady=3,
            font=("Segoe UI", 8)
        ).pack(side="right")

        self.figure = Figure(
            figsize=(10.0, 2.5), dpi=100,
            facecolor=PANEL
        )
        # Adjust layout manually to prevent x/y label cutoffs across different screens
        self.figure.subplots_adjust(left=0.06, right=0.97, top=0.85, bottom=0.25)
        
        self.ax = self.figure.add_subplot(111)
        self._style_chart()

        self.canvas = FigureCanvasTkAgg(
            self.figure, master=chart_card
        )
        self.canvas.get_tk_widget().pack(
            fill="both", expand=True,
            padx=8, pady=(0, 8)
        )

        # Footer
        footer = tk.Label(
            self,
            text=(
                "X3D-M  •  16-frame sampling  •  256×256  •  "
                "3-second chunks  •  Early exit > 0.85"
            ),
            bg=BG,
            fg="#66738b",
            font=("Segoe UI", 8)
        )
        footer.pack(fill="x", padx=28, pady=(0, 10))

    # ========================================================
    # CHART
    # ========================================================

    def _style_chart(self):
        self.ax.set_facecolor(PANEL)
        self.ax.set_ylim(0, 1)
        self.ax.tick_params(colors=MUTED, labelsize=10)
        self.ax.set_xlabel("Time (seconds)", color=MUTED, fontsize=10)
        self.ax.set_ylabel("Violence coefficient", color=MUTED, fontsize=10)
        self.ax.grid(True, alpha=0.15)

        for spine in self.ax.spines.values():
            spine.set_color(BORDER)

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
        self.status_var.set("Video selected — press Play to preview")
        self.progress["value"] = 0

        metadata_cap = cv2.VideoCapture(path)
        self.video_fps = metadata_cap.get(cv2.CAP_PROP_FPS)

        if (
            not self.video_fps
            or np.isnan(self.video_fps)
            or self.video_fps <= 0
        ):
            self.video_fps = 30.0

        self.video_total_frames = int(
            metadata_cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )
        metadata_cap.release()

        self.video_current_frame = 0

        self.seek_scale.config(
            from_=0,
            to=max(0, self.video_total_frames - 1)
        )
        self.seek_var.set(0)

        self.prediction_var.set("—")
        self.coefficient_var.set("—")
        self.result_badge.config(
            text="READY",
            bg="#1d2a43",
            fg=ACCENT
        )

        for var in self.metric_vars.values():
            var.set("—")

        self.frame_badge.config(
            text="Input preview",
            bg=PANEL_2,
            fg=MUTED
        )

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

    def _display_video_frame(self, frame_bgr):
        if frame_bgr is None:
            return

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame_rgb)

        max_w = max(self.preview_container.winfo_width() - 20, 500)
        max_h = max(self.preview_container.winfo_height() - 20, 300)
        image.thumbnail(
            (max_w, max_h),
            Image.Resampling.LANCZOS
        )

        self.preview_photo = ImageTk.PhotoImage(image=image)
        self.preview_label.config(
            image=self.preview_photo,
            text=""
        )

    def toggle_playback(self):
        if not self.video_path:
            messagebox.showwarning(
                "No video selected",
                "Please select a video first."
            )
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
            0,
            int(self.video_cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        )

        self._display_video_frame(frame)
        self._updating_seekbar = True
        self.seek_var.set(self.video_current_frame)
        self._updating_seekbar = False
        self._update_time_display()

        delay = max(
            1,
            int(1000 / max(self.video_fps, 1))
        )
        self.play_job = self.after(
            delay,
            self._play_next_frame
        )

    def _begin_seek(self, event=None):
        if self.playing:
            self.pause_playback()

        # Overwrite native Tkinter tk.Scale click step behaviour to snap specifically to the mouse pointer
        if event and hasattr(event, "x"):
            widget = event.widget
            width = widget.winfo_width()
            
            if width > 0:
                min_val = widget.cget("from")
                max_val = widget.cget("to")
                padding = 15  # Approx offset for the slider handle's width
                trough_width = width - 2 * padding
                x = event.x - padding
                x = max(0, min(x, trough_width))
                
                if trough_width > 0:
                    val = min_val + (x / trough_width) * (max_val - min_val)
                    self.seek_var.set(val)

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

        frame_number = max(0, min(
            int(frame_number), self.video_total_frames - 1
        ))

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

        total = (
            self.video_total_frames / fps
            if self.video_total_frames > 0
            else 0
        )

        def fmt(seconds):
            minutes = int(seconds // 60)
            secs = int(seconds % 60)
            return f"{minutes:02d}:{secs:02d}"

        self.time_var.set(
            f"{fmt(current)} / {fmt(total)}"
        )

    # ========================================================
    # ANALYSIS
    # ========================================================

    def start_analysis(self):
        if self.running:
            return

        if not self.video_path:
            messagebox.showwarning(
                "No video selected",
                "Please select a video first."
            )
            return

        self.pause_playback()
        self.running = True
        self.select_button.config(state="disabled")
        self.analyze_button.config(state="disabled")
        self.progress["value"] = 0
        self.result_badge.config(
            text="RUNNING", bg="#2b2530", fg=WARNING
        )
        self.status_var.set("Loading models...")

        threading.Thread(
            target=self.analysis_worker,
            daemon=True
        ).start()

    def analysis_worker(self):
        try:
            if self.x3d_model is None:
                self.x3d_model = load_model(X3D_WEIGHTS)

            if self.yolo_model is None:
                self.update_status("Loading YOLOv8n Gatekeeper...")

                if not os.path.exists(YOLO_WEIGHTS):
                    raise FileNotFoundError(
                        f"YOLO weights not found: {os.path.abspath(YOLO_WEIGHTS)}"
                    )

                self.yolo_model = YOLO(YOLO_WEIGHTS)

            result = self.run_pipeline()

            self.after(0, lambda: self.display_result(result))

        except Exception as exc:
            traceback.print_exc()
            self.after(
                0,
                lambda e=exc: messagebox.showerror(
                    "Analysis Error",
                    f"{type(e).__name__}: {e}\n\n"
                    "See the terminal for the complete traceback."
                )
            )
            self.update_status("Analysis failed")
            self.after(
                0,
                lambda: self.result_badge.config(
                    text="ERROR", bg="#34202a", fg=DANGER
                )
            )

        finally:
            self.after(0, self.analysis_finished)

    # ========================================================
    # CORE YOLO -> X3D -> EARLY EXIT PIPELINE
    # ========================================================

    def run_pipeline(self):
        cap = cv2.VideoCapture(self.video_path)

        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open video: {self.video_path}"
            )

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0 or np.isnan(fps):
            fps = 30.0

        total_video_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )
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

        times = []
        probabilities = []
        early_exit = False
        early_exit_time = None
        peak_frame = None

        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                # Preserve final short-chunk behavior.
                if (
                    recording_chunk
                    and len(buffer) >= min_frames_for_short_chunk
                ):
                    end_sec = processed_frames / fps
                    probability = self.predict_chunk(buffer)
                    times.append(end_sec)
                    probabilities.append(probability)
                    x3d_chunks += 1
                    peak_frame = buffer[len(buffer) // 2].copy()

                    if probability > EARLY_EXIT_THRESHOLD:
                        early_exit = True
                        early_exit_time = end_sec
                break

            processed_frames += 1
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            current_sec = processed_frames / fps

            # ------------------------------------------------
            # STATE 1 — YOLO GATEKEEPER
            # ------------------------------------------------
            if not recording_chunk:
                if processed_frames % YOLO_SKIP_FRAMES == 0:
                    results = self.yolo_model(
                        frame_rgb,
                        classes=[0],
                        verbose=False
                    )

                    person_detected = len(results[0].boxes) > 0

                    if person_detected:
                        self.update_status(
                            f"{current_sec:.1f}s  •  YOLO detected person  •  "
                            "capturing 3-second chunk"
                        )
                        self.update_progress(
                            processed_frames / total_video_frames * 100
                        )
                        recording_chunk = True
                        buffer = [frame_rgb]
                        routed_frames += 1
                    else:
                        self.update_status(
                            f"{current_sec:.1f}s  •  YOLO scanning for people"
                        )
                        self.update_progress(
                            processed_frames / total_video_frames * 100
                        )

            # ------------------------------------------------
            # STATE 2 — COLLECT X3D CHUNK
            # ------------------------------------------------
            else:
                buffer.append(frame_rgb)
                routed_frames += 1

                if len(buffer) == chunk_frames_target:
                    start_sec = (
                        processed_frames - chunk_frames_target
                    ) / fps
                    end_sec = current_sec

                    self.update_status(
                        f"{start_sec:.1f}s–{end_sec:.1f}s  •  X3D-M analyzing 16 sampled frames"
                    )

                    probability = self.predict_chunk(buffer)
                    times.append(end_sec)
                    probabilities.append(probability)
                    x3d_chunks += 1
                    peak_frame = buffer[len(buffer) // 2].copy()

                    self.update_status(
                        f"{end_sec:.1f}s  •  violence coefficient = {probability:.3f}"
                    )
                    self.update_progress(
                        processed_frames / total_video_frames * 100
                    )

                    # ------------------------------------------------
                    # EARLY EXIT
                    # ------------------------------------------------
                    if probability > EARLY_EXIT_THRESHOLD:
                        early_exit = True
                        early_exit_time = end_sec
                        self.update_status(
                            f"EARLY EXIT  •  coefficient {probability:.3f} > {EARLY_EXIT_THRESHOLD:.2f}"
                        )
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

        prediction = (
            "VIOLENCE"
            if max_probability >= VIOLENCE_THRESHOLD
            else "NON-VIOLENCE"
        )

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
            "probabilities": probabilities
        }

    def predict_chunk(self, buffer):
        tensor = preprocess_buffer(buffer)

        with torch.no_grad():
            output = self.x3d_model(tensor)
            probability = torch.sigmoid(output).item()

        return float(probability)

    # ========================================================
    # RESULT DISPLAY
    # ========================================================

    def display_result(self, result):
        self.current_result = result

        self.prediction_var.set(result["prediction"])
        self.coefficient_var.set(
            f'Violence coefficient  •  {result["max_probability"]:.4f} '
            f'({result["max_probability"] * 100:.2f}%)'
        )

        if result["prediction"] == "VIOLENCE":
            self.prediction_var.set("VIOLENCE DETECTED")
            self.prediction_color = DANGER
            self.result_badge.config(
                text="DETECTED", bg="#38212a", fg=DANGER
            )
        else:
            self.prediction_var.set("NON-VIOLENCE")
            self.prediction_color = SUCCESS
            self.result_badge.config(
                text="CLEAR", bg="#173229", fg=SUCCESS
            )

        self.metric_vars["peak_time"].set(
            f'{result["peak_time"]:.1f} s'
        )
        self.metric_vars["duration"].set(
            f'{result["duration"]:.1f} s'
        )
        self.metric_vars["chunks"].set(
            str(result["x3d_chunks"])
        )
        self.metric_vars["triggered"].set(
            str(result["triggered_chunks"])
        )
        self.metric_vars["bypassed"].set(
            str(result["bypassed_frames"])
        )
        self.metric_vars["x3d"].set(
            str(result["routed_frames"])
        )
        self.metric_vars["reduction"].set(
            f'{result["reduction"]:.1f}%'
        )
        self.metric_vars["early_exit"].set(
            f'YES  @ {result["early_exit_time"]:.1f}s'
            if result["early_exit"]
            else "NO"
        )

        if result["peak_frame"] is not None:
            self.show_preview(result["peak_frame"])
            self.frame_badge.config(
                text=f'Peak detection  •  {result["peak_time"]:.1f}s',
                bg="#2b2030" if result["prediction"] == "VIOLENCE" else PANEL_2,
                fg=DANGER if result["prediction"] == "VIOLENCE" else MUTED
            )

        self.ax.clear()
        self._style_chart()

        if result["times"]:
            self.ax.plot(
                result["times"],
                result["probabilities"],
                marker="o",
                linewidth=2,
                markersize=5
            )

        self.ax.axhline(
            VIOLENCE_THRESHOLD,
            linestyle="--",
            linewidth=1,
            label="classification 0.50"
        )
        self.ax.axhline(
            EARLY_EXIT_THRESHOLD,
            linestyle=":",
            linewidth=1,
            label="early exit 0.85"
        )

        self.ax.set_title(
            "Violence coefficient",
            color=TEXT,
            fontsize=10,
            pad=8
        )
        self.ax.legend(
            fontsize=7,
            facecolor=PANEL,
            edgecolor=BORDER,
            labelcolor=TEXT
        )
        self.canvas.draw_idle()

        self.progress["value"] = 100
        self.update_status(
            f'Finished  •  {result["prediction"]}  •  '
            f'coefficient {result["max_probability"]:.3f}'
        )

    # ========================================================
    # PREVIEW / STATUS
    # ========================================================

    def show_preview(self, frame_rgb):
        image = Image.fromarray(frame_rgb)

        # Use the actual available preview area; thumbnail keeps aspect ratio.
        max_w = max(self.preview_container.winfo_width() - 20, 500)
        max_h = max(self.preview_container.winfo_height() - 20, 400)
        image.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)

        self.preview_photo = ImageTk.PhotoImage(image=image)
        self.preview_label.config(
            image=self.preview_photo,
            text=""
        )

    def update_status(self, message):
        self.after(0, self.status_var.set, message)

    def update_progress(self, value):
        value = max(0, min(100, value))
        self.after(0, lambda: self.progress.configure(value=value))

    def analysis_finished(self):
        self.running = False
        self.select_button.config(state="normal")
        self.analyze_button.config(state="normal")


    def destroy(self):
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