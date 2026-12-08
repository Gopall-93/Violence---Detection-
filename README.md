# Violence Detection System (FYP)

Desktop app that detects violence in a **live webcam feed** or a **video file**.

Pipeline: **YOLOv8n person gate → violence classifier → alert rule**
(alert when one 3 s window > 0.85, or 2 windows in a row ≥ 0.50).

## Run

```
D:\FYP\.venv\Scripts\python.exe D:\FYP\app.py
```

`.venv` has the CUDA build of PyTorch, so the app runs on the GPU (RTX 4050).
If the GPU is not available, the app falls back to the CPU automatically.

## Models (choose in the **Model** drop-down)

| Option | Files in `models/` |
|---|---|
| X3D-M · RWF-2000 (original) | `rwf_x3d_bestest.pth` |
| X3D-M · RWF-2000 + RLVS | `x3dm_rwfrlvs_merged_best.pth` |
| Skeleton · YOLOv8s-pose + 2s-AGCN | `yolov8s-pose.pt` + `bone_agcn_state.pth` |
| **Ensemble** (default) · X3D-M RWF+RLVS + Skeleton | both of the above |

The YOLOv8n gate uses `yolov8n.pt`.

Results on 240 held-out CCTV clips, at the 0.50 threshold (from `cctv_test/results/`):

| Model | Accuracy | False alarms |
|---|---|---|
| Ensemble | 87.9 % | 4.2 % |
| X3D-M RWF+RLVS | 85.8 % | 5.8 % |
| X3D-M RWF | 80.8 % | 35.8 % |
| Skeleton | 76.7 % | 10.8 % |

## Folder layout

```
FYP/
├── app.py               main application (GUI, live + video analysis, review)
├── pose_model.py        2s-AGCN skeleton model + YOLOv8-pose helpers
├── requirements.txt
├── models/              loadable weights used by the app
├── original_weights/    weights as originally delivered (extracted zip folders);
│                        app.py rebuilds models/ from these if a file is missing
├── outputs/
│   ├── sessions/        live sessions (session_*) and video analyses (video_*),
│   │                    opened with "Review Sessions"
│   └── detections/      alert snapshots and clips from live mode
├── cctv_test/           CCTV test harness + dataset evaluation (see its README)
├── backups/             earlier versions of app.py
│   ├── app_fileonly_backup.py     original video-file-only app
│   └── app_before_multimodel.py   live + review, before the extra models
├── docs/                project report (FYP_final_print.pdf)
├── .venv/               Python environment (GPU)
└── .wheels/             downloaded CUDA PyTorch wheels (only needed to rebuild .venv)
```

## Notes

- To go back to an earlier version, copy a file from `backups/` over `app.py`.
  The backups use the old `sessions/` and `detections/` folders in the project
  root, not `outputs/`.
- The C: drive is nearly full. When installing packages, put the temp folder on D:
  (`set TEMP=D:\FYP\.piptmp`, `set PIP_NO_CACHE_DIR=1`).
