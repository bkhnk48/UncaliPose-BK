"""MPJPE (§6.1–6.2) và PA-MPJPE (§6.3) theo từng khớp, đơn vị mm.

MPJPE: GT → hệ cam ref bằng extrinsic thật; ước lượng nhân thang đo baseline
s = ‖C_other − C_ref‖ / ‖t_est‖; gốc = trung điểm hai hông; không xoay, không co giãn thêm.
PA-MPJPE: Procrustes đồng dạng trên các khớp hợp lệ (chép từ OPT `_compute_pa_mpjpe`), không cần calib.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..adapters.calib import EvalCalib
from ..config import EVAL_JOINTS, MIN_JOINTS_PA, ROOT_JOINTS


def baseline_scale(cal_ref: Optional[EvalCalib], cal_oth: Optional[EvalCalib],
                   t_est: np.ndarray) -> Optional[float]:
    if cal_ref is None or cal_oth is None:
        return None
    n = float(np.linalg.norm(t_est))
    if n < 1e-9:
        return None
    return float(np.linalg.norm(cal_oth.C - cal_ref.C)) / n


def pa_joint_errors(pred: np.ndarray, truth: np.ndarray) -> Optional[np.ndarray]:
    """Sai số từng khớp sau Procrustes đồng dạng (có xử lý phản xạ). None nếu tư thế suy biến."""
    P = np.asarray(pred, dtype=float)
    T = np.asarray(truth, dtype=float)
    P_c = P - P.mean(axis=0)
    T_c = T - T.mean(axis=0)
    nP, nT = np.linalg.norm(P_c), np.linalg.norm(T_c)
    if nP < 1e-9 or nT < 1e-9:
        return None
    U, s, Vt = np.linalg.svd((T_c / nT).T @ (P_c / nP))
    corr = np.eye(3)
    corr[-1, -1] = np.sign(np.linalg.det(U @ Vt))
    R = U @ corr @ Vt
    scale = np.sum(s * np.diag(corr)) * (nT / nP)
    P_al = (P_c @ R.T) * scale + T.mean(axis=0)
    return np.linalg.norm(P_al - T, axis=1)


@dataclass
class PersonEval:
    status: str
    mpjpe: np.ndarray        # (12,) mm, NaN nếu không tính được
    pa: np.ndarray           # (12,) mm
    n_valid_mpjpe: int
    n_valid_pa: int


def person_errors(pred14: np.ndarray, gt14_world: np.ndarray, cal_ref: Optional[EvalCalib],
                  s: Optional[float]) -> PersonEval:
    """pred14: (14, 3) Pts_BA thô của lõi (hệ cam ref); gt14_world: (14, 3) mm hệ thế giới."""
    J = EVAL_JOINTS
    pred = np.asarray(pred14, dtype=float)
    gt_cam = gt14_world @ cal_ref.R.T + cal_ref.t if cal_ref is not None else np.asarray(gt14_world, float)
    valid = np.isfinite(pred[J]).all(axis=1) & np.isfinite(gt_cam[J]).all(axis=1)
    n_valid = int(valid.sum())

    pa = np.full(len(J), np.nan)
    if n_valid >= MIN_JOINTS_PA:
        e = pa_joint_errors(pred[J][valid], gt_cam[J][valid])
        if e is not None:
            pa[valid] = e

    mpjpe = np.full(len(J), np.nan)
    r = list(ROOT_JOINTS)
    has_root = np.isfinite(pred[r]).all() and np.isfinite(gt_cam[r]).all()
    if cal_ref is None or s is None:
        status = "no_extrinsic"
    elif not has_root:
        status = "no_root"
    else:
        P = s * pred[J] - s * pred[r].mean(axis=0)
        T = gt_cam[J] - gt_cam[r].mean(axis=0)
        mpjpe[valid] = np.linalg.norm(P[valid] - T[valid], axis=1)
        status = "joint_missing" if n_valid < MIN_JOINTS_PA else "ok"
    return PersonEval(status=status, mpjpe=mpjpe, pa=pa,
                      n_valid_mpjpe=int(np.isfinite(mpjpe).sum()), n_valid_pa=int(np.isfinite(pa).sum()))
