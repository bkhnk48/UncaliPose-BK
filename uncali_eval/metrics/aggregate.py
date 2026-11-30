"""Tổng hợp R7 (3 tầng) và trung bình theo đơn vị kiểu OPT, cho bản unmasked và masked.

(i)   e[c,p,f] = trung bình trên khớp hợp lệ          → per_person_frame (đã có từ pipeline)
(ii)  E[c,p]   = trung bình trên frame                 → per_person_sequence (một dòng = một đơn vị OPT)
(iii-a) E[c]   = trung bình trên người trong cặp       → per_pair
(iii-b) Ē      = trung bình trên cặp                   → summary["r7_mean"]
OPT:    trung bình phẳng trên mọi đơn vị (người, ref, other) → summary["unit_mean"]

Bản masked bỏ các dòng `identity_masked`. Không có giá trị hợp lệ → NaN (không tính là 0).
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import pandas as pd

UNIT_KEYS = ["action", "cam_ref", "cam_other", "person_uid"]
PAIR_KEYS = ["action", "cam_ref", "cam_other"]
METRICS = ("mpjpe_mm", "pa_mpjpe_mm")


def _nan_to_none(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def aggregate(ppf: pd.DataFrame, protocol: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    if protocol not in ("unmasked", "masked"):
        raise ValueError(protocol)
    df = ppf if protocol == "unmasked" else ppf[~ppf["identity_masked"].astype(bool)]

    seq = (df.groupby(UNIT_KEYS, sort=True)
             .agg(mpjpe_mm=("mpjpe_mm", "mean"), n_frames_mpjpe=("mpjpe_mm", "count"),
                  pa_mpjpe_mm=("pa_mpjpe_mm", "mean"), n_frames_pa=("pa_mpjpe_mm", "count"))
             .reset_index())
    pair = (seq.groupby(PAIR_KEYS, sort=True)
               .agg(mpjpe_mm=("mpjpe_mm", "mean"), n_persons_mpjpe=("mpjpe_mm", "count"),
                    pa_mpjpe_mm=("pa_mpjpe_mm", "mean"), n_persons_pa=("pa_mpjpe_mm", "count"))
               .reset_index())
    seq.insert(0, "protocol", protocol)
    pair.insert(0, "protocol", protocol)

    summary: Dict = {"protocol": protocol}
    for m in METRICS:
        summary[m] = {
            "r7_mean": _nan_to_none(pair[m].mean()) if len(pair) else None,
            "n_pairs": int(pair[m].count()),
            "unit_mean": _nan_to_none(seq[m].mean()) if len(seq) else None,
            "n_units": int(seq[m].count()),
            "n_person_frames": int(df[m].count()),
            # thống kê bền (không thuộc R7): vài frame nghiệm suy biến có thể kéo trung bình lên rất cao
            "median_person_frame": _nan_to_none(df[m].median()) if df[m].count() else None,
            "median_unit": _nan_to_none(seq[m].median()) if seq[m].count() else None,
        }
    return seq, pair, summary
