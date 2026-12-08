"""
Drop-in replacement for cv2.VideoCapture used by the CCTV test harness.

Why it exists
-------------
LiveDetector (in ../app.py) timestamps frames with the wall clock, so frames
must arrive at the source's real frame rate:

* HLS streams (.m3u8) arrive in bursts (a whole 2–6 s segment at once).
* Video files decode much faster than real time.

StreamCapture paces delivery to the source FPS, so a 3-second X3D window
really covers ~3 seconds of video, exactly like a webcam. It also reconnects
when a network stream drops, and can loop video files for demos.
"""

import os
import time
import threading

import cv2


class StreamCapture:
    def __init__(self, source, loop_files=True, reconnect_attempts=5,
                 open_timeout=20.0):
        self.source = source
        self.is_file = os.path.isfile(source)
        self.loop_files = loop_files
        self.reconnect_attempts = reconnect_attempts
        self.open_timeout = open_timeout

        self.cap = None
        self.fps = 25.0
        self.t0 = None
        self.n = 0
        self.width = self.height = 0

        if not self._open():
            raise IOError(f"Could not open video source:\n{source}")

    # ------------------------------------------------------------------

    def _open(self):
        """Open with a timeout (ffmpeg can hang on dead network streams)."""
        result = {}

        def worker():
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap.release()
                return
            ok, frame = cap.read()
            if not ok:
                cap.release()
                return
            result["cap"], result["frame"] = cap, frame

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        thread.join(self.open_timeout)
        if "cap" not in result:
            return False

        if self.cap is not None:
            self.cap.release()
        self.cap = result["cap"]
        self._first = result["frame"]

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        # HLS sometimes reports 90000 (timebase) or 0 — clamp to sane values.
        self.fps = fps if 1.0 <= fps <= 60.0 else 25.0
        self.height, self.width = self._first.shape[:2]
        self.t0 = None
        self.n = 0
        return True

    def isOpened(self):
        return self.cap is not None and self.cap.isOpened()

    def read(self):
        if self.cap is None:
            return False, None

        if self._first is not None:
            frame, self._first = self._first, None
            ok = True
        else:
            ok, frame = self.cap.read()

        if not ok:
            if self.is_file and self.loop_files:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
                self.t0, self.n = None, 0
            elif not self.is_file:
                for attempt in range(self.reconnect_attempts):
                    print(f"[stream] reconnecting ({attempt + 1}/"
                          f"{self.reconnect_attempts})...")
                    time.sleep(1.0 + attempt)
                    if self._open():
                        frame, self._first = self._first, None
                        ok = True
                        break
            if not ok:
                return False, None

        self._pace()
        return True, frame

    def _pace(self):
        """Release frames at the source FPS (real time)."""
        now = time.monotonic()
        if self.t0 is None:
            self.t0, self.n = now, 0
        self.n += 1
        target = self.t0 + self.n / self.fps
        delay = target - now
        if delay > 0:
            time.sleep(delay)
        elif delay < -2.0:
            # Source stalled (network hiccup): resync instead of rushing.
            self.t0, self.n = now, 0

    def set(self, *_args):
        return False

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        return self.cap.get(prop) if self.cap is not None else 0.0

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
