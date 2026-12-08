# CCTV test harness

Tests the violence-detection app on CCTV footage **without modifying
`../app.py`**. Everything here imports the app as-is and only overrides
things inside its own process. To go back to the plain app, just don't
run these scripts (or delete this folder).

Run everything with the GPU environment: `D:\FYP\.venv\Scripts\python.exe`.

## 1. Live CCTV in the app UI — `run_cctv_gui.py`

```
D:\FYP\.venv\Scripts\python.exe D:\FYP\cctv_test\run_cctv_gui.py
```

The normal app opens with an orange **CCTV TEST MODE** bar on top:

- **Search** + drop-down: 2,198 public Caltrans (California DOT) traffic
  cameras. Many are offline at any time (≈ 10 % were live in one test).
- **Find working cameras**: checks the cameras matching your search
  (up to 80, 6 at a time, ~1–2 min; click again to stop) without opening
  video. Working ones get ✓ and move to the top; **Only working** hides
  the rest. Results are remembered for 30 minutes.
- Tip: California daytime (9 am–6 pm PT) is ≈ 10:30 pm–7:30 am IST —
  that's when street cameras show pedestrians.
- **Stream URL…**: any public HLS / RTSP / HTTP stream.
- **Video file…**: plays a local CCTV clip as if it were live (looping).
- Extra sources can be listed in `my_sources.txt`.

Then use **Start Live Camera / Review Sessions** as usual. Sessions and
evidence go to `cctv_test/sessions/` and `cctv_test/detections/`, and each
session gets a `source.json` saying which camera it came from.

Notes
- Traffic cameras mostly show vehicles. When YOLO sees no people, X3D is
  skipped (status “NO PEOPLE”, compute saved 100 %). This is expected and
  is a good test of false-alarm behaviour, not of detection.
- Live public cameras almost never show violence. Use part 2 to measure
  detection.
- Only use cameras published for public viewing. Never use directories of
  unsecured private cameras (e.g. Insecam).

## 2. Accuracy on CCTV fight footage — `evaluate_dataset.py`

```
D:\FYP\.venv\Scripts\python.exe D:\FYP\cctv_test\evaluate_dataset.py
```

Downloads the *Surveillance Camera Fight Dataset* (Aktı et al., IPTA 2019,
MIT licence; 150 fight + 150 non-fight 2-s clips from real CCTV; not part
of RWF-2000) into `data/`, replays each clip through the app's live logic
(YOLO gate → X3D-M sliding windows → alert rule) and writes:

- `results/summary_<time>.txt` — accuracy, precision, recall, F1,
  false-alarm rate, ROC-AUC, YOLO-gate misses, threshold sweep
- `results/per_clip_<time>.csv` — every clip's window scores and decision

`--limit N` runs only N clips per class (quick check).

## Files

| File | Purpose |
|---|---|
| `stream_capture.py` | Reads HLS/RTSP/files at real-time pace, reconnects on drops |
| `feeds.py` | Caltrans camera directory (cached), stream lookup, `--probe` CLI |
| `run_cctv_gui.py` | The app UI on CCTV sources |
| `evaluate_dataset.py` | Batch evaluation of the live pipeline on the fight dataset |
| `evaluate_models.py` | Compares all models (X3D RWF, X3D RWF+RLVS, skeleton, ensembles) on held-out clips |
| `my_sources.txt` | Your own extra sources |
