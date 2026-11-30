"""Tập frame được chấm cho một đơn vị (người, ref, other), theo quy ước của OPT:

    F_unmasked = F_ref(P) ∩ F_other(P) ∩ F_GT(P)
    F_masked   = F_unmasked − Bad_ref(P) − Bad_other(P)

Mọi tập theo frame_id tuyệt đối (giống `pose_pipeline/executor.py` của OPT: giao frame giữa hai
camera, không đánh số lại). Mask chỉ tác động phần chấm, không tác động đầu vào fusion.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Set


@dataclass
class FrameSets:
    gt: Set[int]
    ref_track: Set[int]
    other_track: Set[int]
    both: Set[int]            # ref_track ∩ other_track: người được đưa vào lõi ở các frame này
    paired: Set[int]          # both ∩ gt: frame được chấm (bản unmasked)
    mask_excluded: Set[int]   # paired ∩ (mask_ref ∪ mask_other)
    mask_ok: bool             # cả hai camera đều có thông tin mask


def eval_frame_sets(ref_frames: Set[int], other_frames: Set[int], gt_frames: Set[int],
                    mask_ref: Optional[Set[int]], mask_other: Optional[Set[int]]) -> FrameSets:
    both = set(ref_frames) & set(other_frames)
    paired = both & set(gt_frames)
    bad = (mask_ref or set()) | (mask_other or set())
    return FrameSets(gt=set(gt_frames), ref_track=set(ref_frames), other_track=set(other_frames),
                     both=both, paired=paired, mask_excluded=paired & bad,
                     mask_ok=mask_ref is not None and mask_other is not None)
