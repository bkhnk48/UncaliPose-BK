"""Gói lõi UncaliPose (`solveMultiView3DHumanPoses` + `bundleAdjustmentWrapper`) cho một frame của
một cặp camera có thứ tự (ref, other).

Bẫy (constitution §2): `preparePoseEstData` sắp xếp key camera rồi dùng `wrld_cam_id` như chỉ số.
Vì vậy luôn ánh xạ ref → key 0, other → key 1 và gọi với `wrld_cam_id = 0`.

P9: lõi chỉ nhận điểm 2D thô của tracker (đã đổi sang Shelf-14) và K của WHAM, distCoef = zeros(5),
R = I, t = 0. Không có đường nào đưa calib thật vào đây.
"""
from __future__ import annotations

import contextlib
import io
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.bundle_adjustment import bundleAdjustmentWrapper  # noqa: E402
from src.multiview_3d import solveMultiView3DHumanPoses  # noqa: E402

# Tham chiếu ở mức module để kiểm thử có thể thay bằng hàm theo dõi đối số (P9).
_core_solve = solveMultiView3DHumanPoses
_core_ba = bundleAdjustmentWrapper

REF_KEY, OTHER_KEY = 0, 1


def solver_cam_params(K: np.ndarray, resolution: Tuple[int, int]) -> dict:
    """cam_params_solver: K của WHAM, distCoef = zeros(5), M = [I|0]."""
    K = np.asarray(K, dtype=float)
    M = np.hstack([np.eye(3), np.zeros((3, 1))])
    return {"K": K, "distCoef": np.zeros(5), "R": np.eye(3), "t": np.zeros((3, 1)),
            "M": M, "P": K @ M, "resolution": tuple(resolution)}


@dataclass
class FusionResult:
    status: str
    message: str = ""
    pts: Optional[np.ndarray] = None     # (n_persons*14, 3) Pts_BA trong hệ cam ref, đơn vị tuỳ ý
    M2: Optional[np.ndarray] = None      # (3, 4) pose cam other so với ref sau BA
    n_covis: int = 0


def count_covis(pts_ref: np.ndarray, pts_oth: np.ndarray) -> int:
    return int((np.isfinite(pts_ref).all(axis=1) & np.isfinite(pts_oth).all(axis=1)).sum())


def fuse_pair_frame(pts_ref: np.ndarray, pts_oth: np.ndarray, n_persons: int,
                    cam_ref: dict, cam_oth: dict, *, min_persons: int = 1, min_covis_pts: int = 8,
                    M2_angle_thold: float = 15, ba_max_iter: int = 100, seed: int = 0) -> FusionResult:
    n_covis = count_covis(pts_ref, pts_oth)
    if n_persons < min_persons or n_covis < min_covis_pts:
        return FusionResult("insufficient_points", f"persons={n_persons} covis={n_covis}", n_covis=n_covis)

    pc = {REF_KEY: {"keypoints": np.asarray(pts_ref, dtype=np.float64), "box_files": [None] * n_persons},
          OTHER_KEY: {"keypoints": np.asarray(pts_oth, dtype=np.float64), "box_files": [None] * n_persons}}
    cp = {REF_KEY: cam_ref, OTHER_KEY: cam_oth}
    try:
        import cv2
        cv2.setRNGSeed(int(seed))     # RANSAC của OpenCV: kết quả không phụ thuộc thứ tự/số worker
    except Exception:  # pragma: no cover
        pass

    sink = io.StringIO()
    with warnings.catch_warnings(), contextlib.redirect_stdout(sink):
        warnings.simplefilter("ignore")
        try:
            _, ba_input, _ = _core_solve(pc, cp, n_persons, wrld_cam_id=0,
                                         M2_angle_thold=M2_angle_thold, Pts_prev=None, verbose=False)
        except Exception as e:
            return FusionResult("pose_failed", f"{type(e).__name__}: {e}", n_covis=n_covis)
        try:
            pts_ba, M2s = _core_ba(ba_input, max_iter=ba_max_iter, fix_cam_pose=False,
                                   wrld_cam_id=0, verbose=False)
        except Exception as e:
            return FusionResult("ba_failed", f"{type(e).__name__}: {e}", n_covis=n_covis)

    pts_ba = np.asarray(pts_ba, dtype=float)
    M2 = np.asarray(M2s[0], dtype=float)
    t_est = M2[:, 3]
    if not np.isfinite(M2).all() or np.linalg.norm(t_est) < 1e-9:
        return FusionResult("degenerate_pose", "||t_est|| < 1e-9", n_covis=n_covis)
    z = pts_ba[:, 2][np.isfinite(pts_ba[:, 2])]
    if len(z) == 0 or (z <= 0).sum() > len(z) / 2:
        return FusionResult("degenerate_pose", f"{int((z <= 0).sum())}/{len(z)} điểm có z <= 0",
                            n_covis=n_covis)
    return FusionResult("ok", pts=pts_ba, M2=M2, n_covis=n_covis)
