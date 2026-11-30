"""GTAdapter: thư mục poses3d của Harmony4D → gt3d[frame][uid] = (14, 3) mm, hệ thế giới.

Mỗi tệp `<digits>.npy` là một frame (`00001.npy` = frame 0 với frame_id_offset = −1), nội dung là
dict {tên người: (17, 4)} COCO-17 theo mét, cột 4 là cờ hợp lệ (giống OPT `_load_npy_gt_cached`).
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict

import numpy as np

from ..config import EVAL_JOINTS
from ..errors import DataError
from .joints import coco17_to_shelf14_3d

log = logging.getLogger(__name__)

GT3D = Dict[int, Dict[str, np.ndarray]]


def parse_frame_stem(stem: str, offset: int):
    """'00001' → 0 (offset −1); tên không phải toàn chữ số → None."""
    return int(stem) + offset if re.fullmatch(r"\d+", stem) else None


def load_gt_dir(gt_dir: Path, frame_id_offset: int = -1, unit_to_mm: float = 1000.0) -> GT3D:
    gt_dir = Path(gt_dir)
    if not gt_dir.is_dir():
        raise DataError(f"Không có thư mục GT: {gt_dir}")
    gt: GT3D = {}
    for p in sorted(gt_dir.rglob("*.npy")):
        f = parse_frame_stem(p.stem, frame_id_offset)
        if f is None:
            log.warning("Bỏ tệp GT có tên không phải số: %s", p.name)
            continue
        d = np.load(p, allow_pickle=True)
        d = d.item() if d.dtype == object and d.shape == () else d
        if not isinstance(d, dict):
            raise DataError(f"{p}: GT không phải dict {{người: (17, 4)}}")
        persons = {}
        for name, arr in d.items():
            arr = np.asarray(arr, dtype=float)
            if arr.ndim != 2 or arr.shape[0] != 17 or arr.shape[1] < 3:
                raise DataError(f"{p}: người {name} có shape {arr.shape}, cần (17, ≥3)")
            j = coco17_to_shelf14_3d(arr) * unit_to_mm
            if np.isfinite(j[EVAL_JOINTS]).all(axis=1).any():
                persons[str(name).lower()] = j
        if persons:
            gt[f] = persons
    if not gt:
        raise DataError(f"Không đọc được frame GT nào trong {gt_dir}")
    return gt


def gt_frames_of(gt: GT3D, uid: str) -> set:
    return {f for f, persons in gt.items() if uid in persons}
