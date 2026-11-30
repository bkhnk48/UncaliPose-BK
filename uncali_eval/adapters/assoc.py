"""AssocAdapter: mapping track → người, gộp track của một người, identity mask.

Quy ước theo OPT (`compat.py`, `evaluation_pipeline/executor.py`):
- Tệp mapping: ưu tiên `wham_<action>_<cam>_person_mapping.txt`; không có thì phải có đúng một
  `*person_mapping.txt` (giống `compat.parse_person_mapping`).
- Nhiều track cùng một người được gộp theo frame_id tuyệt đối; chỗ chồng nhau thì track DÀI NHẤT
  (tổng số frame) thắng; hoà thì track đứng trước trong mapping thắng; không nội suy
  (giống `compat._merge_person_tracks`).
- Không thay bằng người khác: track không có trong mapping hoặc gán `x` bị bỏ.
- Identity mask: frame bị loại khi margin > margin_mm (giống `_identity_excluded_ids`).

Mở rộng so với OPT (OPT không hiểu, các tệp của OPT hiện không dùng): dòng `#` là chú thích và
cú pháp `id = tên @ a-b, c-d` (chỉ áp dụng cho frame a…b). Khi gặp `@` thì ghi cờ `uses_segments`.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from ..errors import DataError

log = logging.getLogger(__name__)

Entry = Tuple[str, Optional[int], Optional[int]]          # (uid, frame_đầu, frame_cuối)
Assoc = "OrderedDict[int, List[Entry]]"
Merged = Dict[str, Dict[int, int]]                        # uid -> {frame: track_id}


@dataclass
class MappingInfo:
    path: str
    sha1: str
    uses_segments: bool = False
    x_tracks: List[int] = field(default_factory=list)


def parse_mapping(path: Path) -> Tuple["OrderedDict[int, List[Entry]]", MappingInfo]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    info = MappingInfo(path=str(path), sha1=hashlib.sha1(text.encode()).hexdigest())
    assoc: "OrderedDict[int, List[Entry]]" = OrderedDict()
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, val = (s.strip() for s in line.split("=", 1))
        try:
            tid = int(key)
        except ValueError:
            log.warning("%s:%d: track id không phải số: %r", path, lineno, key)
            continue
        name, _, seg = val.partition("@")
        name = name.strip().lower()
        if name == "x":
            assoc.pop(tid, None)
            info.x_tracks.append(tid)
            continue
        if not seg.strip():
            assoc[tid] = [(name, None, None)]        # cả track; dòng sau ghi đè dòng trước (như OPT)
            continue
        info.uses_segments = True
        entries = [e for e in assoc.get(tid, []) if e[1] is not None]
        for part in seg.split(","):
            m = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", part)
            if not m:
                raise DataError(f"{path}:{lineno}: đoạn frame sai cú pháp: {part!r}")
            a, b = int(m.group(1)), int(m.group(2))
            entries.append((name, min(a, b), max(a, b)))
        assoc[tid] = entries
    return assoc, info


def find_mapping_file(search_dir: Path, action: str, cam: str) -> Path:
    search_dir = Path(search_dir)
    preferred = sorted(search_dir.rglob(f"wham_{action}_{cam}_person_mapping.txt"))
    if len(preferred) == 1:
        return preferred[0]
    if len(preferred) > 1:
        raise DataError(f"{cam}: nhiều tệp mapping: {[str(p) for p in preferred]}")
    anyfile = sorted(search_dir.rglob("*person_mapping.txt"))
    if len(anyfile) == 1:
        return anyfile[0]
    if not anyfile:
        raise DataError(f"{cam}: không có *person_mapping.txt trong {search_dir}")
    raise DataError(f"{cam}: nhiều *person_mapping.txt, không chọn được: {[str(p) for p in anyfile]}")


@dataclass
class MergeStats:
    unassigned_tracks: List[int] = field(default_factory=list)   # có trong tracking, không có trong mapping
    missing_tracks: List[int] = field(default_factory=list)      # có trong mapping, không có trong tracking
    overlap_frames: Dict[str, int] = field(default_factory=dict) # uid -> số frame có ≥ 2 track


def merge_person_tracks(tracks: Dict[int, Dict[str, np.ndarray]],
                        assoc: "OrderedDict[int, List[Entry]]") -> Tuple[Merged, MergeStats]:
    stats = MergeStats()
    stats.unassigned_tracks = sorted(t for t in tracks if t not in assoc)
    candidates: "OrderedDict[str, List[Tuple[int, np.ndarray]]]" = OrderedDict()
    for tid, entries in assoc.items():
        if tid not in tracks:
            stats.missing_tracks.append(tid)
            continue
        frames = np.asarray(tracks[tid]["frame_id"], dtype=np.int64)
        per_uid: "OrderedDict[str, List[np.ndarray]]" = OrderedDict()
        for uid, a, b in entries:
            sel = frames if a is None else frames[(frames >= a) & (frames <= b)]
            per_uid.setdefault(uid, []).append(sel)
        for uid, parts in per_uid.items():
            fr = np.unique(np.concatenate(parts)) if len(parts) > 1 else parts[0]
            if len(fr):
                candidates.setdefault(uid, []).append((tid, fr))
    merged: Merged = {}
    for uid, cands in candidates.items():
        cands = sorted(cands, key=lambda c: len(c[1]), reverse=True)   # sort ổn định
        chosen: Dict[int, int] = {}
        for tid, fr in cands:
            for f in fr.tolist():
                chosen.setdefault(int(f), tid)
        merged[uid] = dict(sorted(chosen.items()))
        stats.overlap_frames[uid] = sum(len(fr) for _, fr in cands) - len(chosen)
    return merged, stats


def load_identity_mask_file(path: Optional[Path]) -> Optional[dict]:
    """Trả về dict margins {stem: {uid: {frame: margin_mm}}}; None nếu không có tệp."""
    if path is None or not Path(path).is_file():
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data.get("margins", {})


def identity_excluded(margins: Optional[dict], stem: str, uid: str, margin_mm: float) -> Optional[Set[int]]:
    """Frame bị loại cho (camera, người). None = không có thông tin mask cho camera này."""
    if margins is None or stem not in margins:
        return None
    per_frame = margins[stem].get(str(uid).lower(), {})
    return {int(f) for f, v in per_frame.items() if float(v) > margin_mm}
