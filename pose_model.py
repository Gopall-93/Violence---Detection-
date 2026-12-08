"""
Skeleton-based violence classifier: YOLOv8-pose -> 2s-AGCN (bone stream).

The checkpoint `bone_best_checkpoint_30ep.pth` was trained with MMAction2
(RecognizerGCN + AAGCN backbone, gcn_attention=False, COCO-17 layout,
GCNHead with 2 classes) on RWF-2000 poses. To avoid installing
mmaction2/mmcv/mmengine, the network and its test pipeline are
re-implemented here in plain PyTorch, matching the checkpoint keys exactly:

    test_pipeline = [
        PreNormalize2D,                       # xy -> [-1, 1] by image size
        GenSkeFeat(dataset='coco', feats=['b']),   # bones (+ score) -> C=3
        UniformSampleFrames(clip_len=48, num_clips=1, test_mode=True),
        PoseDecode,
        FormatGCNInput(num_person=2),
    ]
"""

import os
import pickle
import types

import numpy as np
import torch
import torch.nn as nn

NUM_JOINTS = 17
NUM_PERSON = 2
CLIP_LEN = 48

# mmaction JointToBone pairs for the COCO layout (child, parent)
COCO_BONE_PAIRS = ((0, 0), (1, 0), (2, 0), (3, 1), (4, 2), (5, 0), (6, 0),
                   (7, 5), (8, 6), (9, 7), (10, 8), (11, 0), (12, 0),
                   (13, 11), (14, 12), (15, 13), (16, 14))

# Skeleton lines for drawing
COCO_LINES = ((15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11),
              (6, 12), (5, 6), (5, 7), (6, 8), (7, 9), (8, 10), (1, 2),
              (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6))


# ============================================================
# Checkpoint conversion (mmengine pickle -> plain state dict)
# ============================================================

def convert_mmengine_checkpoint(src, dst):
    """
    The MMAction2 checkpoint pickles mmengine objects (message hub etc.),
    so it cannot be loaded without mmengine. Load it once with stub
    classes, keep only the tensors + config text, and save a plain file
    that loads with torch.load(weights_only=True).
    """
    class StubMeta(type):
        def __getattr__(cls, name):
            return StubMeta(name, (Stub,), {})

    class Stub(metaclass=StubMeta):
        def __init__(self, *a, **k):
            pass

        def __setstate__(self, state):
            pass

        def __call__(self, *a, **k):
            return Stub()

    class StubUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            try:
                return super().find_class(module, name)
            except Exception:
                return StubMeta(name, (Stub,), {})

    pm = types.ModuleType("stub_pickle")
    pm.Unpickler = StubUnpickler
    pm.load = pickle.load
    ck = torch.load(src, map_location="cpu", weights_only=False, pickle_module=pm)

    state = {k: v.clone() for k, v in ck["state_dict"].items()}
    meta = ck.get("meta", {}) or {}
    torch.save({"state_dict": state,
                "cfg": str(meta.get("cfg", "")),
                "experiment": str(meta.get("experiment_name", "")),
                "epoch": int(meta.get("epoch", -1))}, dst)
    return dst


# ============================================================
# AAGCN (MMAction2 re-implementation)
# ============================================================

class UnitTCN(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=9, stride=1):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=(kernel_size, 1),
                              padding=(pad, 0), stride=(stride, 1))
        self.bn = nn.BatchNorm2d(out_c)

    def forward(self, x):
        return self.bn(self.conv(x))


class UnitAAGCN(nn.Module):
    """unit_aagcn with adaptive=True, attention=False."""

    def __init__(self, in_c, out_c, A, coff_embedding=4):
        super().__init__()
        self.inter_c = out_c // coff_embedding
        self.num_subset = A.shape[0]
        self.conv_d = nn.ModuleList(nn.Conv2d(in_c, out_c, 1) for _ in range(self.num_subset))
        self.A = nn.Parameter(A.clone())
        self.alpha = nn.Parameter(torch.zeros(1))
        self.conv_a = nn.ModuleList(nn.Conv2d(in_c, self.inter_c, 1) for _ in range(self.num_subset))
        self.conv_b = nn.ModuleList(nn.Conv2d(in_c, self.inter_c, 1) for _ in range(self.num_subset))
        self.down = (nn.Sequential(nn.Conv2d(in_c, out_c, 1), nn.BatchNorm2d(out_c))
                     if in_c != out_c else None)
        self.bn = nn.BatchNorm2d(out_c)
        self.tan = nn.Tanh()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        N, C, T, V = x.size()
        y = None
        for i in range(self.num_subset):
            A1 = self.conv_a[i](x).permute(0, 3, 1, 2).contiguous().view(N, V, self.inter_c * T)
            A2 = self.conv_b[i](x).view(N, self.inter_c * T, V)
            A1 = self.tan(torch.matmul(A1, A2) / A1.size(-1))
            A1 = self.A[i] + A1 * self.alpha
            A2 = x.view(N, C * T, V)
            z = self.conv_d[i](torch.matmul(A2, A1).view(N, C, T, V))
            y = z if y is None else y + z
        down = self.down(x) if self.down is not None else x
        return self.relu(self.bn(y) + down)


class AAGCNBlock(nn.Module):
    def __init__(self, in_c, out_c, A, stride=1, residual=True):
        super().__init__()
        self.gcn = UnitAAGCN(in_c, out_c, A)
        self.tcn = UnitTCN(out_c, out_c, 9, stride=stride)
        self.relu = nn.ReLU()
        if not residual:
            self.residual = None
            self._res_mode = "none"
        elif in_c == out_c and stride == 1:
            self.residual = None
            self._res_mode = "identity"
        else:
            self.residual = UnitTCN(in_c, out_c, kernel_size=1, stride=stride)
            self._res_mode = "conv"

    def forward(self, x):
        if self._res_mode == "none":
            res = 0
        elif self._res_mode == "identity":
            res = x
        else:
            res = self.residual(x)
        return self.relu(self.tcn(self.gcn(x)) + res)


class AAGCN(nn.Module):
    def __init__(self, in_channels=3, base_channels=64, num_person=NUM_PERSON,
                 num_stages=10, inflate_stages=(5, 8), down_stages=(5, 8),
                 num_point=NUM_JOINTS):
        super().__init__()
        A = torch.zeros(3, num_point, num_point)   # real values come from the checkpoint
        self.register_buffer("A", A)
        self.data_bn = nn.BatchNorm1d(num_person * in_channels * num_point)
        blocks = [AAGCNBlock(in_channels, base_channels, A, 1, residual=False)]
        c = base_channels
        for i in range(2, num_stages + 1):
            out_c = c * (1 + (i in inflate_stages))
            stride = 1 + (i in down_stages)
            blocks.append(AAGCNBlock(c, out_c, A, stride=stride))
            c = out_c
        self.gcn = nn.ModuleList(blocks)
        self.out_channels = c

    def forward(self, x):                     # x: (N, M, T, V, C)
        N, M, T, V, C = x.size()
        x = x.permute(0, 1, 3, 4, 2).contiguous()
        x = self.data_bn(x.view(N, M * V * C, T))
        x = x.view(N, M, V, C, T).permute(0, 1, 3, 4, 2).contiguous().view(N * M, C, T, V)
        for block in self.gcn:
            x = block(x)
        return x.reshape((N, M) + x.shape[1:])  # (N, M, C, T, V)


class GCNHead(nn.Module):
    def __init__(self, in_channels=256, num_classes=2):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(in_channels, num_classes)

    def forward(self, x):                     # (N, M, C, T, V)
        N, M, C, T, V = x.shape
        x = self.pool(x.view(N * M, C, T, V)).view(N, M, C).mean(dim=1)
        return self.fc(x)


class RecognizerGCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = AAGCN()
        self.cls_head = GCNHead(self.backbone.out_channels, 2)

    def forward(self, x):
        return self.cls_head(self.backbone(x))


# ============================================================
# Pose sequence -> GCN input (MMAction2 test pipeline)
# ============================================================

def build_gcn_input(frames, img_shape, num_person=NUM_PERSON, clip_len=CLIP_LEN):
    """
    frames: per-frame detections [(box, kps[17,3] as x, y, score)], in pixels,
            each frame's list ordered largest person first.
    Returns a (1, 2, clip_len, 17, 3) float tensor, or None if nobody seen.

    People are NOT tracked across frames: slot m holds the m-th largest
    person of each frame, which is how MMAction2's pose-extraction script
    stores them (and what this checkpoint was trained on). This was
    verified on a calibration split of the CCTV dataset: per-frame order
    gives AUC 0.89 vs ~0.6 with cross-frame tracking.
    """
    T = len(frames)
    if T == 0 or not any(frames):
        return None

    M = num_person
    kp = np.zeros((M, T, NUM_JOINTS, 3), np.float32)   # absent person: 0 (like extraction)
    for t, dets in enumerate(frames):
        for m, (_, k) in enumerate(dets[:M]):
            kp[m, t] = k

    # PreNormalize2D
    h, w = img_shape[:2]
    kp[..., 0] = (kp[..., 0] - w / 2) / (w / 2)
    kp[..., 1] = (kp[..., 1] - h / 2) / (h / 2)

    # GenSkeFeat(feats=['b']): JointToBone with averaged score channel
    bone = np.zeros_like(kp)
    for v1, v2 in COCO_BONE_PAIRS:
        bone[..., v1, :2] = kp[..., v1, :2] - kp[..., v2, :2]
        bone[..., v1, 2] = (kp[..., v1, 2] + kp[..., v2, 2]) / 2

    # UniformSampleFrames(test_mode): uniform segments (deterministic centre);
    # shorter sequences loop, as in MMAction2 (np.mod).
    if T >= clip_len:
        bids = np.array([i * T // clip_len for i in range(clip_len + 1)])
        inds = bids[:-1] + np.diff(bids) // 2
    else:
        inds = np.arange(clip_len) % T
    bone = bone[:, inds]

    # FormatGCNInput(num_person=2): slots already padded with zeros
    return torch.from_numpy(bone).unsqueeze(0)


# ============================================================
# Public classifier
# ============================================================

class PoseViolenceClassifier:
    """
    detect(frame_bgr) -> detections for one frame (run per frame).
    predict(frames, img_shape) -> probability of violence for a window.
    """

    # Class 1 = violence (RWF-2000 "Fight"); verified on calibration clips.
    def __init__(self, agcn_path, pose_weights, device, violence_index=1,
                 pose_conf=0.25, max_people=5):
        from ultralytics import YOLO

        ck = torch.load(agcn_path, map_location="cpu", weights_only=True)
        self.net = RecognizerGCN()
        self.net.load_state_dict(ck["state_dict"], strict=True)
        self.net = self.net.to(device).eval()
        self.device = device
        self.violence_index = violence_index
        self.pose = YOLO(pose_weights)
        self.pose_conf = pose_conf
        self.max_people = max_people
        self.info = ck.get("experiment", "")

    def detect(self, frame_bgr):
        res = self.pose(frame_bgr, conf=self.pose_conf, verbose=False,
                        device=self.device)[0]
        if res.keypoints is None or len(res.boxes) == 0:
            return []
        boxes = res.boxes.xyxy.cpu().numpy()
        xy = res.keypoints.xy.cpu().numpy()
        conf = res.keypoints.conf
        conf = conf.cpu().numpy() if conf is not None else np.ones(xy.shape[:2], np.float32)
        dets = []
        order = np.argsort(-(boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
        for i in order[: self.max_people]:
            k = np.concatenate([xy[i], conf[i][:, None]], 1).astype(np.float32)
            k[conf[i] <= 0] = 0                    # undetected joints -> 0
            dets.append((boxes[i].tolist(), k))
        return dets

    @torch.no_grad()
    def predict(self, frames, img_shape):
        x = build_gcn_input(frames, img_shape)
        if x is None:
            return None
        logits = self.net(x.to(self.device))
        return float(torch.softmax(logits, 1)[0, self.violence_index])


def draw_skeletons(frame_bgr, dets, color=(255, 200, 80)):
    import cv2
    for _, k in dets:
        for a, b in COCO_LINES:
            if k[a, 2] > 0.3 and k[b, 2] > 0.3:
                cv2.line(frame_bgr, (int(k[a, 0]), int(k[a, 1])),
                         (int(k[b, 0]), int(k[b, 1])), color, 2, cv2.LINE_AA)
        for j in range(NUM_JOINTS):
            if k[j, 2] > 0.3:
                cv2.circle(frame_bgr, (int(k[j, 0]), int(k[j, 1])), 3, color, -1, cv2.LINE_AA)
    return frame_bgr
