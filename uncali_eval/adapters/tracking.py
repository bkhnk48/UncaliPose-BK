"""TrackingAdapter: tracking_results.pth của WHAM (pickle joblib) → cache .npz.

Unpickle lần đầu cần `torch` (tệp có tensor torch). Các lần sau chỉ đọc .npz, không cần torch.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..errors import DataError

log = logging.getLogger(__name__)

Tracks = Dict[int, Dict[str, np.ndarray]]   # track_id -> {"frame_id": (N,), "keypoints": (N,17,3)}


def _cache_name(pth: Path) -> str:
    st = pth.stat()
    key = f"{pth.resolve()}|{st.st_size}|{int(st.st_mtime)}"
    return hashlib.sha1(key.encode()).hexdigest()[:16] + ".npz"


def _validate(tracks: Tracks, src: Path) -> None:
    for tid, t in tracks.items():
        fid, kp = t["frame_id"], t["keypoints"]
        if kp.ndim != 3 or kp.shape[1] != 17 or kp.shape[2] < 3:
            raise DataError(f"{src}: track {tid} có keypoints shape {kp.shape}, cần (N, 17, ≥3)")
        if len(fid) != len(kp):
            raise DataError(f"{src}: track {tid} có {len(fid)} frame_id nhưng {len(kp)} keypoints")
        if len(fid) and fid.min() < 0:
            raise DataError(f"{src}: track {tid} có frame_id âm")


def _from_pth(pth: Path) -> Tracks:
    try:
        import joblib
    except ImportError as e:  # pragma: no cover
        raise DataError("Đọc tracking_results.pth cần joblib (và torch)") from e
    try:
        raw = joblib.load(pth)
    except Exception as e:
        raise DataError(f"Không đọc được {pth} (cần torch để unpickle): {e}") from e
    tracks: Tracks = {}
    for tid, t in dict(raw).items():
        if not isinstance(t, dict) or "frame_id" not in t or "keypoints" not in t:
            continue
        tracks[int(tid)] = {
            "frame_id": np.asarray(t["frame_id"]).astype(np.int64).ravel(),
            "keypoints": np.asarray(t["keypoints"], dtype=np.float32)[..., :3],
        }
    return tracks


def load_tracking(pth: Path, cache_dir: Optional[Path] = None) -> Tracks:
    pth = Path(pth)
    cache = Path(cache_dir) / "tracking" / _cache_name(pth) if cache_dir else None
    if cache is not None and cache.is_file():
        z = np.load(cache)
        tids = [int(x) for x in z["track_ids"]]
        tracks = {t: {"frame_id": z[f"f{t}"], "keypoints": z[f"k{t}"]} for t in tids}
    else:
        tracks = _from_pth(pth)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            arrays = {"track_ids": np.asarray(sorted(tracks), dtype=np.int64)}
            for t, v in tracks.items():
                arrays[f"f{t}"] = v["frame_id"]
                arrays[f"k{t}"] = v["keypoints"]
            tmp = cache.with_name(cache.stem + ".tmp.npz")
            np.savez_compressed(tmp, **arrays)
            tmp.replace(cache)
            log.debug("cache tracking %s -> %s", pth, cache)
    _validate(tracks, pth)
    return tracks
