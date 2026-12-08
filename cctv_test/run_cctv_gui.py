"""
Run the UNCHANGED violence-detection app (../app.py) on CCTV sources
instead of the webcam.

Nothing in ../app.py is modified. This script imports it and, inside this
process only:
  * swaps the webcam opener for StreamCapture (HLS / RTSP / HTTP / video file)
  * saves sessions + evidence under cctv_test/ instead of the main folders
  * adds a source picker bar (Caltrans public cameras, custom URL, file)
    with a "Find working cameras" scan

Run (GPU venv):
    D:\\FYP\\.venv\\Scripts\\python.exe D:\\FYP\\cctv_test\\run_cctv_gui.py
"""

import json
import os
import sys
import threading
import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from tkinter import filedialog, messagebox, simpledialog, ttk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # ../app.py
sys.path.insert(0, HERE)

import app                                   # noqa: E402  (unchanged main app)
from stream_capture import StreamCapture     # noqa: E402
import feeds                                 # noqa: E402

# ---- keep test output away from the main app's folders -----------------
app.SESSIONS_DIR = os.path.join(HERE, "sessions")
app.DETECTIONS_DIR = os.path.join(HERE, "detections")

# ---- the selected source (read by the capture thread) --------------------
SOURCE = {"key": None, "label": None, "source": None, "page": None}

SCAN_LIMIT = 80          # cameras checked per scan (current search results)
SCAN_WORKERS = 6         # small text requests; offline cams take ~9 s to 404
STATUS_TTL = 30 * 60     # re-check a camera after 30 minutes


def _open_cctv(self):
    """Replacement for LiveDetector._open_camera (this process only)."""
    src = SOURCE["source"]
    if src is None and SOURCE["page"]:
        src = feeds.resolve_stream(SOURCE["page"])   # network, off the UI thread
        SOURCE["source"] = src
    if not src:
        raise IOError("No CCTV source selected.")
    print(f"[cctv] opening {SOURCE['label']}\n       {src}")
    try:
        return StreamCapture(src)
    except IOError:
        raise IOError(
            f"This camera is not streaming right now:\n{SOURCE['label']}\n\n"
            "Caltrans cameras go offline often. Use “Find working cameras” "
            "and pick one marked ✓."
        ) from None


app.LiveDetector._open_camera = _open_cctv


class CCTVTestGUI(app.ViolenceGUI):
    MAX_LIST = 400

    def __init__(self):
        super().__init__()
        self.title("Violence Detection System — CCTV TEST MODE")
        self.camera_combo.pack_forget()          # webcam picker not used here
        self.caltrans = []
        self.custom = feeds.load_custom_sources()
        self.choices = []
        self.cam_status = {}                     # page -> (ok, checked_at)
        self.scan_stop = None
        self._build_source_bar()
        self.status_var.set("CCTV test mode — pick a source above, then Start Live Camera")
        threading.Thread(target=self._load_index, daemon=True).start()

    # ---------------- source bar ----------------

    def _build_source_bar(self):
        first = self.winfo_children()[0]
        bar = tk.Frame(self, bg="#2b2530")
        bar.pack(fill="x", before=first)

        tk.Label(bar, text="  CCTV TEST MODE  ", bg=app.WARNING, fg="#1b1200",
                 font=("Segoe UI", 9, "bold")).pack(side="left", padx=(28, 10), pady=6)

        tk.Label(bar, text="Search", bg="#2b2530", fg=app.MUTED,
                 font=("Segoe UI", 9)).pack(side="left")
        self.search_var = tk.StringVar()
        entry = tk.Entry(bar, textvariable=self.search_var, width=16, bg=app.PANEL_2,
                         fg=app.TEXT, insertbackground=app.TEXT, relief="flat",
                         font=("Segoe UI", 9))
        entry.pack(side="left", padx=(6, 10), ipady=3)
        self.search_var.trace_add("write", lambda *_: self._refresh_choices())

        self.source_var = tk.StringVar(value="Loading Caltrans camera list…")
        self.source_combo = ttk.Combobox(bar, textvariable=self.source_var,
                                         state="readonly", width=62,
                                         style="Dark.TCombobox")
        self.source_combo.pack(side="left")
        self.source_combo.bind("<<ComboboxSelected>>", self._on_pick)

        self.scan_button = ttk.Button(bar, text="Find working cameras",
                                      style="Small.TButton", command=self._toggle_scan)
        self.scan_button.pack(side="left", padx=(10, 0))

        self.only_working = tk.BooleanVar(value=False)
        tk.Checkbutton(bar, text="Only working", variable=self.only_working,
                       command=self._refresh_choices, bg="#2b2530", fg=app.TEXT,
                       selectcolor=app.PANEL_2, activebackground="#2b2530",
                       activeforeground=app.TEXT, font=("Segoe UI", 9), bd=0,
                       highlightthickness=0).pack(side="left", padx=(8, 0))

        ttk.Button(bar, text="Stream URL…", style="Small.TButton",
                   command=self._add_url).pack(side="left", padx=(10, 0))
        ttk.Button(bar, text="Video file…", style="Small.TButton",
                   command=self._add_file).pack(side="left", padx=(6, 0))

        self.source_info = tk.Label(bar, text="", bg="#2b2530", fg=app.MUTED,
                                    font=("Segoe UI", 8))
        self.source_info.pack(side="left", padx=10)

    def _load_index(self):
        try:
            cams = feeds.fetch_caltrans_index()
            self.after(0, lambda: self._index_loaded(cams, None))
        except Exception as exc:
            self.after(0, lambda e=exc: self._index_loaded([], e))

    def _index_loaded(self, cams, error):
        self.caltrans = cams
        if error:
            self.source_info.config(text=f"Caltrans list unavailable ({error}); "
                                         "use Stream URL… or Video file…")
        else:
            self.source_info.config(text=f"{len(cams)} Caltrans cameras — search a "
                                         "place, then Find working cameras")
        self._refresh_choices()

    # ---------------- choices ----------------

    def _status(self, cam):
        st = self.cam_status.get(cam["page"])
        if st is None or time.time() - st[1] > STATUS_TTL:
            return None
        return st[0]

    def _matching_caltrans(self):
        q = self.search_var.get().strip().lower()
        return [c for c in self.caltrans if q in feeds.label(c).lower()]

    def _refresh_choices(self):
        q = self.search_var.get().strip().lower()
        custom = [("custom", c) for c in self.custom if q in c["name"].lower()]
        cams = self._matching_caltrans()
        if self.only_working.get():
            cams = [c for c in cams if self._status(c) is True]
        # working first, then unchecked, then offline (stable within groups)
        order = {True: 0, None: 1, False: 2}
        cams.sort(key=lambda c: order[self._status(c)])
        self.choices = custom + [("caltrans", c) for c in cams[: self.MAX_LIST]]
        self.source_combo.config(values=[self._label(k, c) for k, c in self.choices])

        keys = [self._key(k, c) for k, c in self.choices]
        if SOURCE["key"] in keys:
            self.source_combo.current(keys.index(SOURCE["key"]))
        elif self.choices and not self.live:
            self.source_combo.current(0)
            self._on_pick()
        elif not self.choices:
            self.source_var.set("No cameras match — change the search"
                                if not self.only_working.get()
                                else "No working cameras found yet")

    @staticmethod
    def _key(kind, c):
        return c.get("source") if kind == "custom" else c["page"]

    def _label(self, kind, c):
        if kind == "custom":
            return "★ " + c["name"]
        mark = {True: "✓ ", False: "✗ ", None: "   "}[self._status(c)]
        return mark + feeds.label(c)

    def _on_pick(self, _event=None):
        idx = self.source_combo.current()
        if not (0 <= idx < len(self.choices)):
            return
        kind, c = self.choices[idx]
        SOURCE["key"] = self._key(kind, c)
        SOURCE["label"] = c["name"] if kind == "custom" else feeds.label(c)
        SOURCE["source"] = c.get("source") or c.get("stream")
        SOURCE["page"] = c.get("page")

    def _add_custom(self, name, src):
        self.custom.insert(0, {"name": name, "source": src})
        self.search_var.set("")
        SOURCE["key"] = src
        self._refresh_choices()
        self._on_pick()

    def _add_url(self):
        url = simpledialog.askstring(
            "Stream URL", "Public stream URL (HLS .m3u8, RTSP, HTTP MJPEG):",
            parent=self)
        if url and url.strip():
            self._add_custom(url.strip()[:60], url.strip())

    def _add_file(self):
        path = filedialog.askopenfilename(
            title="CCTV video file (played as a live feed, looping)",
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv *.webm *.mpg"),
                       ("All files", "*.*")])
        if path:
            self._add_custom(os.path.basename(path), path)

    # ---------------- find working cameras ----------------

    def _toggle_scan(self):
        if self.scan_stop is not None:
            self.scan_stop.set()
            self.scan_button.config(text="Stopping…")
            return

        targets = [c for c in self._matching_caltrans() if self._status(c) is None]
        targets = targets[:SCAN_LIMIT]
        if not targets:
            n_ok = sum(1 for c in self._matching_caltrans() if self._status(c))
            self.source_info.config(
                text=f"All matching cameras checked recently — {n_ok} working")
            self.only_working.set(n_ok > 0)
            self._refresh_choices()
            return

        self.scan_stop = threading.Event()
        self.scan_button.config(text="■ Stop scan")
        threading.Thread(target=self._scan_worker, args=(targets, self.scan_stop),
                         daemon=True).start()

    def _scan_worker(self, targets, stop):
        total, done, working = len(targets), 0, 0
        lock = threading.Lock()

        def check(cam):
            nonlocal done, working
            if stop.is_set():
                return
            ok = feeds.check_online(cam) is not None
            with lock:
                done += 1
                working += ok
                d, w = done, working
            self.cam_status[cam["page"]] = (ok, time.time())
            self.after(0, lambda: self._scan_progress(d, total, w))

        with ThreadPoolExecutor(max_workers=SCAN_WORKERS) as pool:
            list(pool.map(check, targets))
        self.after(0, lambda: self._scan_done(done, total, working, stop.is_set()))

    def _scan_progress(self, done, total, working):
        self.source_info.config(text=f"Checking cameras… {done}/{total}  •  "
                                     f"{working} working")
        if done % 5 == 0 or done == total:
            self._refresh_choices()

    def _scan_done(self, done, total, working, stopped):
        self.scan_stop = None
        self.scan_button.config(text="Find working cameras")
        verb = "Stopped after" if stopped else "Checked"
        all_ok = sum(1 for c in self._matching_caltrans() if self._status(c))
        self.source_info.config(
            text=f"{verb} {done}/{total}  •  {all_ok} working (✓) for this search")
        if all_ok:
            self.only_working.set(True)
        self._refresh_choices()

    # ---------------- live hooks ----------------

    def start_live(self):
        if SOURCE["label"] is None:
            messagebox.showwarning("CCTV source", "Pick a CCTV source first.")
            return
        self.camera_var.set("Camera 0")          # parsed by app; unused here
        super().start_live()
        self.file_var.set(f"CCTV  •  {SOURCE['label'][:70]}"
                          + ("  •  ● recording" if self.record_var.get() else ""))
        self.source_combo.config(state="disabled")

    def stop_live(self):
        detector = self.live
        super().stop_live()
        if hasattr(self, "source_combo"):
            self.source_combo.config(state="readonly")
        saved = getattr(detector, "saved_session", None)
        if saved:
            with open(os.path.join(saved, "source.json"), "w") as f:
                json.dump({"label": SOURCE["label"], "source": SOURCE["source"],
                           "page": SOURCE["page"]}, f, indent=1)

    def destroy(self):
        if self.scan_stop is not None:
            self.scan_stop.set()
        super().destroy()


if __name__ == "__main__":
    print("=" * 60)
    print("  VIOLENCE DETECTION — CCTV TEST MODE  (app.py unchanged)")
    print(f"  Device: {app.DEVICE}")
    print(f"  Sessions -> {app.SESSIONS_DIR}")
    print("=" * 60)
    CCTVTestGUI().mainloop()
