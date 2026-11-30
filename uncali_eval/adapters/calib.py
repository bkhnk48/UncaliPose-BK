"""Calib (P9).

- `k_wham`: K duy nhất lõi nhận (f = hypot(W, H), điểm chính ở tâm ảnh), distCoef = zeros(5).
- `parse_extrinsic`: extrinsic thật, CHỈ dùng để tính MPJPE (đưa GT về hệ cam ref, thang đo baseline).
  Intrinsic thật không bao giờ được đọc.

`parse_extrinsic` chép thuật toán từ OPT `evaluation_pipeline/extrinsics.py::extrinsic_from_config`.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvalCalib:
    """Extrinsic world→camera theo mm: X_cam = R·X_world + t, C = −Rᵀt."""
    R: np.ndarray
    t: np.ndarray
    C: np.ndarray


def k_wham(width: float, height: float) -> np.ndarray:
    f = float(np.hypot(width, height))
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


def probe_image_size(video: Optional[Path]) -> Optional[Tuple[int, int]]:
    """Kích thước khung hình của video (không đọc calib). None nếu không đọc được."""
    if video is None or not Path(video).is_file():
        return None
    try:
        import cv2
        cap = cv2.VideoCapture(str(video))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
    except Exception:  # pragma: no cover
        return None
    return (w, h) if w > 0 and h > 0 else None


def _qvec2rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ])


def parse_extrinsic(block, world_hint: str = "gt", cam: str = "?") -> Tuple[Optional[EvalCalib], str]:
    """(EvalCalib theo mm, lý do). EvalCalib = None khi không có extrinsic dùng được cho đánh giá."""
    if not isinstance(block, dict) or not block:
        return None, "missing"
    world = str(block.get("world", world_hint or "gt")).strip().lower()
    if world != "gt":
        return None, f"world={world}"
    unit = str(block.get("unit", "m")).strip().lower()
    if unit not in ("m", "mm"):
        raise ValueError(f"extrinsic của {cam}: unit='{unit}' (cần m hoặc mm)")
    to_mm = 1.0 if unit == "mm" else 1000.0

    R = np.asarray(block["R"], dtype=float) if "R" in block else None
    if "qvec_wxyz" in block:
        Rq = _qvec2rotmat(np.asarray(block["qvec_wxyz"], dtype=float))
        if R is not None and np.abs(R - Rq).max() > 1e-4:
            raise ValueError(f"extrinsic của {cam}: R và qvec_wxyz không khớp")
        R = Rq if R is None else R
    if R is None or R.shape != (3, 3):
        raise ValueError(f"extrinsic của {cam}: cần R (3x3) hoặc qvec_wxyz")
    if np.abs(R @ R.T - np.eye(3)).max() > 1e-3 or np.linalg.det(R) < 0:
        raise ValueError(f"extrinsic của {cam}: R không phải ma trận quay")

    t = np.asarray(block["t"], dtype=float) * to_mm if "t" in block else None
    if "C" in block:
        tC = -R @ (np.asarray(block["C"], dtype=float) * to_mm)
        if t is not None and np.linalg.norm(t - tC) > 1.0:   # 1 mm
            raise ValueError(f"extrinsic của {cam}: t và C không khớp (t ≠ −R·C)")
        t = tC if t is None else t
    if t is None or t.shape != (3,):
        raise ValueError(f"extrinsic của {cam}: cần t (3,) hoặc C (3,)")
    return EvalCalib(R=R, t=t, C=-R.T @ t), "ok"
