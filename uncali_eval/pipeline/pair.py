"""Chạy một cặp camera có thứ tự (ref, other) trên mọi frame của action.

Luồng (xem uncali_eval/README.md):
  1. Người chung = uid có track đã gộp ở cả hai camera.
  2. Mỗi uid: tập frame both / paired / mask_excluded (pipeline/frames.py).
  3. Mỗi frame trong ∪ both: đưa vào lõi MỌI uid có track ở cả hai camera tại frame đó
     (không lọc theo GT hay mask). Lõi thất bại → frame được tính vào core_failed của các uid
     có frame đó trong paired.
  4. Mỗi uid có GT ở frame đó: tính MPJPE, PA-MPJPE; đánh dấu identity_masked.
  5. coverage: một dòng cho mỗi (uid, ref, other), gồm cả người GT không được ghép.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from ..adapters.calib import EvalCalib
from ..config import EVAL_JOINTS, N_JOINTS, SHELF_JOINT_NAMES
from ..metrics.errors import baseline_scale, person_errors
from .frames import FrameSets, eval_frame_sets
from .fusion import fuse_pair_frame, solver_cam_params


@dataclass
class CamData:
    cam: str
    K: np.ndarray
    resolution: Tuple[int, int]
    calib: Optional[EvalCalib]                       # chỉ dùng cho MPJPE (P9)
    merged: Dict[str, Dict[int, int]]                # uid -> {frame: track_id}
    kp2d: Dict[int, Tuple[Dict[int, int], np.ndarray]]   # track_id -> ({frame: row}, (N, 14, 2))
    mask: Optional[Dict[str, Set[int]]]              # uid -> frame bị loại; None = không có mask

    def points(self, uid: str, frame: int) -> np.ndarray:
        tid = self.merged[uid][frame]
        rows, arr = self.kp2d[tid]
        return arr[rows[frame]]

    def mask_of(self, uid: str) -> Optional[Set[int]]:
        return None if self.mask is None else self.mask.get(uid, set())


@dataclass
class RunContext:
    action: str
    cams: Dict[str, CamData]
    gt: Dict[int, Dict[str, np.ndarray]]
    gt_frames: Dict[str, Set[int]]
    params: dict
    frame_filter: Optional[Set[int]] = None
    save_poses: bool = False


@dataclass
class PairResult:
    per_joint: List[tuple] = field(default_factory=list)
    per_person_frame: List[tuple] = field(default_factory=list)
    coverage: List[tuple] = field(default_factory=list)
    errors: List[tuple] = field(default_factory=list)
    poses: Optional[dict] = None
    n_frames_run: int = 0
    n_frames_ok: int = 0


PER_JOINT_COLS = ["action", "cam_ref", "cam_other", "frame", "person_uid", "joint_idx", "joint_name",
                  "err_mpjpe_mm", "err_pa_mpjpe_mm", "status", "identity_masked"]
PPF_COLS = ["action", "cam_ref", "cam_other", "frame", "person_uid", "n_valid_joints_mpjpe",
            "n_valid_joints_pa", "mpjpe_mm", "pa_mpjpe_mm", "status", "identity_masked", "scale_s",
            "baseline_depth_ratio"]
COVERAGE_COLS = ["action", "cam_ref", "cam_other", "person_uid", "gt_frames", "ref_track_frames",
                 "other_track_frames", "paired_frames", "mask_ok", "mask_excluded", "core_failed",
                 "evaluated_unmasked", "evaluated_masked"]
ERROR_COLS = ["action", "cam_ref", "cam_other", "frame", "person_uid", "status", "message"]


def _nanmean(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else float("nan")


def run_pair(ctx: RunContext, ref: str, other: str) -> PairResult:
    R, O = ctx.cams[ref], ctx.cams[other]
    p = ctx.params
    act = ctx.action
    out = PairResult()

    uids = sorted(set(R.merged) & set(O.merged))
    fs: Dict[str, FrameSets] = {}
    for u in uids:
        rf, of = set(R.merged[u]), set(O.merged[u])
        if ctx.frame_filter is not None:
            rf &= ctx.frame_filter
            of &= ctx.frame_filter
        fs[u] = eval_frame_sets(rf, of, ctx.gt_frames.get(u, set()), R.mask_of(u), O.mask_of(u))
    failed: Dict[str, Set[int]] = {u: set() for u in uids}

    cam_ref = solver_cam_params(R.K, R.resolution)
    cam_oth = solver_cam_params(O.K, O.resolution)
    frames = sorted(set().union(*(fs[u].both for u in uids))) if uids else []

    pose_frames, pose_pts, pose_M2, pose_s, pose_status = [], [], [], [], []
    for f in frames:
        persons = [u for u in uids if f in fs[u].both]
        if not ctx.save_poses and not any(f in fs[u].gt for u in persons):
            continue        # không ai có GT: điểm chấm không đổi khi bỏ (mỗi frame độc lập)
        out.n_frames_run += 1
        pts_ref = np.concatenate([R.points(u, f) for u in persons], axis=0)
        pts_oth = np.concatenate([O.points(u, f) for u in persons], axis=0)
        res = fuse_pair_frame(pts_ref, pts_oth, len(persons), cam_ref, cam_oth,
                              min_persons=p["min_persons"], min_covis_pts=p["min_covis_pts"],
                              M2_angle_thold=p["M2_angle_thold"], ba_max_iter=p["ba_max_iter"],
                              seed=p["seed"])
        s = baseline_scale(R.calib, O.calib, res.M2[:, 3]) if res.status == "ok" else None
        if ctx.save_poses:
            arr = np.full((len(uids), N_JOINTS, 3), np.nan)
            if res.status == "ok":
                for k, u in enumerate(persons):
                    arr[uids.index(u)] = res.pts[k * N_JOINTS:(k + 1) * N_JOINTS]
            pose_frames.append(f)
            pose_pts.append(arr)
            pose_M2.append(res.M2 if res.M2 is not None else np.full((3, 4), np.nan))
            pose_s.append(np.nan if s is None else s)
            pose_status.append(res.status)
        if res.status != "ok":
            for u in persons:
                if f in fs[u].paired:
                    failed[u].add(f)
            out.errors.append((act, ref, other, f, "", res.status, res.message))
            continue
        out.n_frames_ok += 1
        # ‖t_est‖ / trung vị độ sâu: không dùng calib, nhỏ → nghiệm gần như không có baseline
        ratio = float(np.linalg.norm(res.M2[:, 3]) / np.nanmedian(res.pts[:, 2]))
        for k, u in enumerate(persons):
            gt_u = ctx.gt.get(f, {}).get(u)
            if gt_u is None:
                out.errors.append((act, ref, other, f, u, "no_gt", ""))
                continue
            pe = person_errors(res.pts[k * N_JOINTS:(k + 1) * N_JOINTS], gt_u, R.calib, s)
            masked = f in fs[u].mask_excluded
            out.per_person_frame.append((act, ref, other, f, u, pe.n_valid_mpjpe, pe.n_valid_pa,
                                         _nanmean(pe.mpjpe), _nanmean(pe.pa), pe.status, masked,
                                         np.nan if s is None else s, ratio))
            for j_i, j in enumerate(EVAL_JOINTS):
                out.per_joint.append((act, ref, other, f, u, j, SHELF_JOINT_NAMES[j],
                                      float(pe.mpjpe[j_i]), float(pe.pa[j_i]), pe.status, masked))

    for u in sorted(set(uids) | set(ctx.gt_frames)):
        gt_u = ctx.gt_frames.get(u, set())
        if u in fs:
            x = fs[u]
            row = (len(x.gt), len(x.ref_track & x.gt), len(x.other_track & x.gt), len(x.paired),
                   x.mask_ok, len(x.mask_excluded), len(failed[u]),
                   len(x.paired - failed[u]), len(x.paired - x.mask_excluded - failed[u]))
        else:   # người GT không được ghép ở cả hai camera
            rf = set(R.merged.get(u, {})) & gt_u
            of = set(O.merged.get(u, {})) & gt_u
            if ctx.frame_filter is not None:
                rf &= ctx.frame_filter
                of &= ctx.frame_filter
            row = (len(gt_u), len(rf), len(of), 0, R.mask is not None and O.mask is not None, 0, 0, 0, 0)
        out.coverage.append((act, ref, other, u) + row)

    if ctx.save_poses:
        out.poses = {
            "frames": np.asarray(pose_frames, dtype=np.int64),
            "uids": np.asarray(uids),
            "pts_ba": np.asarray(pose_pts).reshape(len(pose_frames), len(uids), N_JOINTS, 3),
            "M2": np.asarray(pose_M2).reshape(len(pose_frames), 3, 4),
            "scale_s": np.asarray(pose_s, dtype=float),
            "status": np.asarray(pose_status),
        }
    return out
