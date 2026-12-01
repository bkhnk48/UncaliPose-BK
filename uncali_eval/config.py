"""Hằng số và giá trị mặc định, khai báo một chỗ."""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Nguồn mặc định: h4d/ trong repo (config .yml, identity mask, mapping chép từ OPT) + data/h4d/ (tracking
# và GT tự tải từ Google Drive theo Drive ID trong .yml). Xem h4d/README.md.
H4D_DIR = REPO / "h4d"
DATA_DIR = Path(os.environ.get("UNCALI_DATA_DIR", str(REPO / "data" / "h4d"))).expanduser()

# Đọc thẳng repo optimization_model_monocular_3 (configs/<action>.yml, inputs/drive/<action>/,
# configs/identity_mask_<action>.json) thay cho h4d/: --opt-root hoặc biến môi trường UNCALI_OPT_ROOT.
_opt_env = os.environ.get("UNCALI_OPT_ROOT")
OPT_ROOT = Path(_opt_env).expanduser() if _opt_env else None

# Q14: None = mặc định của nguồn dữ liệu (h4d/mappings/<action>/, hoặc cạnh tracking_results.pth trong
# OPT). Ghi đè bằng --assoc-root.
ASSOC_ROOT = None

# Shelf-14 (thứ tự suy ra từ body_edges của src/dataset/shelf.py)
SHELF_JOINT_NAMES = [
    "r_ankle", "r_knee", "r_hip", "l_hip", "l_knee", "l_ankle",
    "r_wrist", "r_elbow", "r_shoulder", "l_shoulder", "l_elbow", "l_wrist",
    "neck", "head_top",
]
N_JOINTS = 14
EVAL_JOINTS = list(range(12))      # 2 vai, 2 khuỷu, 2 cổ tay, 2 hông, 2 gối, 2 cổ chân
ROOT_JOINTS = (2, 3)               # gốc = trung điểm hông phải và hông trái
MIN_JOINTS_PA = 4                  # < 4 khớp hợp lệ → joint_missing, PA = NaN

# COCO-17 → Shelf idx 0..11; idx 12 = trung điểm hai vai (5, 6); idx 13 = NaN
COCO17_TO_SHELF12 = [16, 14, 12, 11, 13, 15, 10, 8, 6, 5, 7, 9]
COCO_L_SHOULDER, COCO_R_SHOULDER = 5, 6

DEFAULT_IMAGE_SIZE = (3840, 2160)  # Harmony4D; chỉ dùng khi không đọc được kích thước video

DEFAULTS = {
    "conf_thresh": 0.3,
    "min_persons": 1,
    "min_covis_pts": 8,
    "mask_margin_mm": 10.0,
    "M2_angle_thold": 15,
    "ba_max_iter": 100,
    "gt_frame_id_offset": -1,      # poses3d/00001.npy = frame 0
    "seed": 0,
}

FRAME_STATUSES = ("insufficient_points", "pose_failed", "ba_failed", "degenerate_pose")
PERSON_STATUS_ORDER = ("no_extrinsic", "no_root", "joint_missing", "ok")
