"""Ánh xạ COCO-17 → Shelf-14 cho điểm 2D (tracking) và 3D (GT)."""
from __future__ import annotations

import numpy as np

from ..config import COCO17_TO_SHELF12, COCO_L_SHOULDER, COCO_R_SHOULDER, N_JOINTS


def coco17_to_shelf14_2d(kp: np.ndarray, conf_thresh: float) -> np.ndarray:
    """kp (17, ≥3) = x, y, conf (pixel ảnh gốc) → (14, 2); khớp conf < conf_thresh → NaN.

    Không chỉnh toạ độ theo calib (P9): giá trị ra đúng bằng điểm của tracker."""
    kp = np.asarray(kp, dtype=float)
    out = np.full((N_JOINTS, 2), np.nan)
    xy, conf = kp[:, :2], kp[:, 2]
    ok = np.isfinite(xy).all(axis=1) & np.isfinite(conf) & (conf >= conf_thresh)
    for s, c in enumerate(COCO17_TO_SHELF12):
        if ok[c]:
            out[s] = xy[c]
    if ok[COCO_L_SHOULDER] and ok[COCO_R_SHOULDER]:
        out[12] = (xy[COCO_L_SHOULDER] + xy[COCO_R_SHOULDER]) / 2.0
    return out


def coco17_to_shelf14_3d(joints: np.ndarray) -> np.ndarray:
    """joints (17, 3 hoặc 4); cột 4 (nếu có) là cờ hợp lệ, ≤ 0 → NaN. Giữ nguyên đơn vị."""
    j = np.asarray(joints, dtype=float)
    xyz = j[:, :3].copy()
    ok = np.isfinite(xyz).all(axis=1)
    if j.shape[1] > 3:
        ok &= j[:, 3] > 0
    out = np.full((N_JOINTS, 3), np.nan)
    for s, c in enumerate(COCO17_TO_SHELF12):
        if ok[c]:
            out[s] = xyz[c]
    if ok[COCO_L_SHOULDER] and ok[COCO_R_SHOULDER]:
        out[12] = (xyz[COCO_L_SHOULDER] + xyz[COCO_R_SHOULDER]) / 2.0
    return out
