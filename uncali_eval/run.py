"""CLI: chạy UncaliPose 2 camera trên mọi frame × mọi cặp camera có thứ tự của một action Harmony4D.

    python -m uncali_eval.run --action 002_mma5 --cam-pool cam01,cam05,cam10,cam19 --workers 3

Mặc định đọc h4d/ trong repo (config, mapping, identity mask) và data/h4d/<action>/ (tracking, GT); phần
dữ liệu còn thiếu được tự tải từ Google Drive (uncali_eval.fetch). --opt-root đọc thẳng repo
optimization_model_monocular_3 thay cho hai thư mục này. Kết quả ở <out>/<action>_<thời gian>/.
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import __version__
from .adapters.assoc import identity_excluded, load_identity_mask_file, merge_person_tracks, parse_mapping
from .adapters.calib import k_wham, parse_extrinsic, probe_image_size
from .adapters.gt import gt_frames_of, load_gt_dir
from .adapters.joints import coco17_to_shelf14_2d
from .adapters.opt_layout import list_actions, list_h4d_actions, load_action, load_action_h4d
from .adapters.tracking import load_tracking
from .config import ASSOC_ROOT, DATA_DIR, DEFAULT_IMAGE_SIZE, DEFAULTS, H4D_DIR, N_JOINTS, OPT_ROOT
from .errors import ConfigError, DataError
from .fetch import fetch_action
from .metrics.aggregate import aggregate
from .pipeline.pair import (COVERAGE_COLS, ERROR_COLS, PER_JOINT_COLS, PPF_COLS, CamData, PairResult,
                            RunContext, run_pair)

log = logging.getLogger("uncali_eval")
REPO = Path(__file__).resolve().parents[1]
_CTX: Optional[RunContext] = None


# --------------------------------------------------------------------------- CLI
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m uncali_eval.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--action", help="tên action, ví dụ 002_mma5 (bỏ trống để liệt kê)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--cams", help="đúng một cặp có thứ tự ref,other (ví dụ cam01,cam02)")
    g.add_argument("--cam-pool", help="vét cạn mọi cặp có thứ tự trong tập con này (≥ 2 camera)")
    ap.add_argument("--h4d-dir", type=Path, default=H4D_DIR, help=f"config/mapping/mask (mặc định {H4D_DIR})")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR,
                    help=f"tracking và GT đã tải (mặc định {DATA_DIR}, hoặc biến môi trường UNCALI_DATA_DIR)")
    ap.add_argument("--no-fetch", action="store_true", help="không tải từ Drive; thiếu dữ liệu thì báo lỗi")
    ap.add_argument("--opt-root", type=Path, default=OPT_ROOT,
                    help="đọc thẳng repo OPT thay cho --h4d-dir/--data-dir (hoặc biến môi trường UNCALI_OPT_ROOT)")
    ap.add_argument("--assoc-root", type=Path, default=ASSOC_ROOT,
                    help="thư mục chứa wham_<action>_<cam>_person_mapping.txt "
                         "(mặc định h4d/mappings/<action>/, hoặc cạnh tracking khi dùng --opt-root)")
    ap.add_argument("--identity-mask", type=Path, default=None,
                    help="tệp identity mask (mặc định <h4d-dir hoặc opt-root>/configs/identity_mask_<action>.json)")
    ap.add_argument("--mask-margin", type=float, default=DEFAULTS["mask_margin_mm"], help="mm (mặc định 10)")
    ap.add_argument("--frames", default=None, help="lọc frame theo a:b[:step] (frame_id tuyệt đối, b không gồm)")
    ap.add_argument("--conf-thresh", type=float, default=DEFAULTS["conf_thresh"])
    ap.add_argument("--min-covis-pts", type=int, default=DEFAULTS["min_covis_pts"])
    ap.add_argument("--image-size", default=None,
                    help="WxH khi không đọc được kích thước video (mặc định %dx%d)" % DEFAULT_IMAGE_SIZE)
    ap.add_argument("--workers", type=int, default=1, help="số tiến trình song song theo cặp (Mac: ≤ 3)")
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    ap.add_argument("--save-poses", action="store_true", help="lưu Pts_BA thô, M2, s của mọi frame")
    ap.add_argument("--out", type=Path, default=REPO / "results")
    ap.add_argument("--cache", type=Path, default=REPO / "cache")
    ap.add_argument("--resume", type=Path, default=None, help="thư mục kết quả cũ: bỏ qua các cặp đã xong")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args(argv)


def _parse_frames(spec: Optional[str]):
    if not spec:
        return None
    parts = [int(x) if x else None for x in spec.split(":")]
    if len(parts) == 1:
        return {parts[0]}
    a, b = parts[0] or 0, parts[1]
    step = parts[2] if len(parts) > 2 and parts[2] else 1
    if b is None:
        raise ConfigError("--frames cần điểm cuối, ví dụ 0:200")
    return set(range(a, b, step))


def _parse_size(spec: Optional[str]) -> Tuple[int, int]:
    if not spec:
        return DEFAULT_IMAGE_SIZE
    w, h = spec.lower().replace(",", "x").split("x")
    return int(w), int(h)


def _git_commit() -> Optional[str]:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


# --------------------------------------------------------------------------- chuẩn bị
def prepare(args, cams_needed: List[str], src) -> Tuple[RunContext, dict]:
    margins = load_identity_mask_file(src.mask_path)
    fallback_size = _parse_size(args.image_size)
    cams: Dict[str, CamData] = {}
    meta_cams: Dict[str, dict] = {}
    for cam in cams_needed:
        cs = src.cams[cam]
        tracks = load_tracking(cs.tracking, args.cache)
        assoc, minfo = parse_mapping(cs.mapping)
        merged, mstats = merge_person_tracks(tracks, assoc)
        used = {tid for per in merged.values() for tid in per.values()}
        kp2d = {}
        for tid in used:
            t = tracks[tid]
            arr = np.stack([coco17_to_shelf14_2d(k, args.conf_thresh) for k in t["keypoints"]]) \
                if len(t["keypoints"]) else np.zeros((0, N_JOINTS, 2))
            kp2d[tid] = ({int(f): i for i, f in enumerate(t["frame_id"])}, arr)
        size = probe_image_size(cs.video)
        size_src = "video" if size else ("--image-size" if args.image_size else "default")
        size = size or fallback_size
        calib, reason = parse_extrinsic(cs.extrinsic, cs.world, cam)
        stem = f"wham_{src.action}_{cam}"
        mask = None
        if margins is not None and stem in margins:
            mask = {u: identity_excluded(margins, stem, u, args.mask_margin) for u in merged}
        cams[cam] = CamData(cam=cam, K=k_wham(*size), resolution=size, calib=calib,
                            merged=merged, kp2d=kp2d, mask=mask)
        if minfo.uses_segments:
            log.warning("%s: mapping dùng cú pháp '@ a-b' mà OPT không hiểu; kết quả có thể khác OPT", cam)
        meta_cams[cam] = {
            "K_wham": cams[cam].K.tolist(), "K_wham_source": f"hypot(W,H) từ {size_src}",
            "image_size": list(size), "eval_ok": calib is not None, "eval_reason": reason,
            "tracking": str(cs.tracking), "mapping": minfo.path, "mapping_sha1": minfo.sha1,
            "mapping_uses_segments": minfo.uses_segments, "x_tracks": minfo.x_tracks,
            "unassigned_tracks": mstats.unassigned_tracks, "missing_tracks": mstats.missing_tracks,
            "overlap_frames": mstats.overlap_frames, "mask_key_present": mask is not None,
            "persons": {u: len(v) for u, v in merged.items()},
        }
    gt = load_gt_dir(src.gt_dir, DEFAULTS["gt_frame_id_offset"])
    persons = sorted({u for f in gt.values() for u in f})
    params = {k: DEFAULTS[k] for k in ("min_persons", "M2_angle_thold", "ba_max_iter")}
    params.update(min_covis_pts=args.min_covis_pts, seed=args.seed)
    ctx = RunContext(action=src.action, cams=cams, gt=gt, gt_frames={u: gt_frames_of(gt, u) for u in persons},
                     params=params, frame_filter=_parse_frames(args.frames), save_poses=args.save_poses)
    meta = {"cameras": meta_cams, "mask_path": str(src.mask_path) if src.mask_path else None,
            "mask_available": margins is not None, "mask_margin_mm": args.mask_margin,
            "gt_dir": str(src.gt_dir), "gt_frames": len(gt), "gt_persons": persons,
            "skipped_cams": src.skipped_cams, "params": params, "conf_thresh": args.conf_thresh}
    return ctx, meta


# --------------------------------------------------------------------------- chạy theo cặp
def _write_part(part_dir: Path, res: PairResult) -> None:
    import pandas as pd
    part_dir.mkdir(parents=True, exist_ok=True)
    for name, cols, rows in (("per_joint", PER_JOINT_COLS, res.per_joint),
                             ("per_person_frame", PPF_COLS, res.per_person_frame),
                             ("coverage", COVERAGE_COLS, res.coverage),
                             ("errors", ERROR_COLS, res.errors)):
        pd.DataFrame(rows, columns=cols).to_csv(part_dir / f"{name}.csv", index=False)
    if res.poses is not None:
        np.savez_compressed(part_dir / "poses.npz", **res.poses)
    (part_dir / "done.json").write_text(json.dumps(
        {"n_frames_run": res.n_frames_run, "n_frames_ok": res.n_frames_ok}))


def _init_worker(ctx: RunContext) -> None:
    global _CTX
    _CTX = ctx


def _job(ref: str, other: str, part_dir: str) -> Tuple[str, str, int, int, float]:
    t0 = time.time()
    res = run_pair(_CTX, ref, other)
    _write_part(Path(part_dir), res)
    return ref, other, res.n_frames_run, res.n_frames_ok, time.time() - t0


def run_pairs(ctx: RunContext, pairs: List[Tuple[str, str]], run_dir: Path, workers: int) -> None:
    parts = run_dir / "parts"
    todo = [(r, o) for r, o in pairs if not (parts / f"{r}__{o}" / "done.json").is_file()]
    if len(todo) < len(pairs):
        log.info("Bỏ qua %d cặp đã xong (resume)", len(pairs) - len(todo))
    n = len(todo)
    if workers <= 1:
        _init_worker(ctx)
        for k, (r, o) in enumerate(todo, 1):
            _, _, nr, nok, dt = _job(r, o, str(parts / f"{r}__{o}"))
            log.info("[%d/%d] %s→%s: %d frame chạy, %d ok, %.1fs", k, n, r, o, nr, nok, dt)
        return
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, "1")
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=_init_worker, initargs=(ctx,)) as ex:
        futs = [ex.submit(_job, r, o, str(parts / f"{r}__{o}")) for r, o in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            r, o, nr, nok, dt = fut.result()
            log.info("[%d/%d] %s→%s: %d frame chạy, %d ok, %.1fs", k, n, r, o, nr, nok, dt)


# --------------------------------------------------------------------------- gộp và tổng hợp
def finalize(run_dir: Path, pairs: List[Tuple[str, str]], meta: dict) -> dict:
    import pandas as pd
    frames = {}
    for name, cols in (("per_joint", PER_JOINT_COLS), ("per_person_frame", PPF_COLS),
                       ("coverage", COVERAGE_COLS), ("errors", ERROR_COLS)):
        dfs = [pd.read_csv(run_dir / "parts" / f"{r}__{o}" / f"{name}.csv",
                           dtype={"person_uid": str}, keep_default_na=False, na_values=[""] )
               for r, o in pairs]
        dfs = [d for d in dfs if len(d)]
        df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=cols)
        sort_cols = [c for c in ("cam_ref", "cam_other", "frame", "person_uid", "joint_idx") if c in df.columns]
        df = df.sort_values(sort_cols, kind="stable").reset_index(drop=True)
        df.to_csv(run_dir / f"{name}.csv", index=False)
        frames[name] = df
    ppf = frames["per_person_frame"]
    if len(ppf):
        ppf["identity_masked"] = ppf["identity_masked"].astype(str).str.lower().eq("true")
    for c in ("mpjpe_mm", "pa_mpjpe_mm"):
        ppf[c] = pd.to_numeric(ppf[c], errors="coerce")

    protocols = ["unmasked"] + (["masked"] if meta.get("mask_available") else [])
    seqs, prs, summ = [], [], {}
    for proto in protocols:
        s, p, sm = aggregate(ppf, proto)
        seqs.append(s)
        prs.append(p)
        summ[proto] = sm
    pd.concat(seqs, ignore_index=True).to_csv(run_dir / "per_person_sequence.csv", index=False)
    pd.concat(prs, ignore_index=True).to_csv(run_dir / "per_pair.csv", index=False)

    cov = frames["coverage"]
    err = frames["errors"]
    cov_tot = {c: int(pd.to_numeric(cov[c]).sum()) for c in
               ("gt_frames", "paired_frames", "mask_excluded", "core_failed",
                "evaluated_unmasked", "evaluated_masked")} if len(cov) else {}
    summary = {
        "action": meta["action"], "version": __version__,
        "n_pairs": len(pairs), "protocols": summ, "coverage_total": cov_tot,
        "frame_status_counts": err[err["person_uid"].fillna("") == ""]["status"].value_counts().to_dict()
        if len(err) else {},
        "mask_available": meta.get("mask_available", False),
        "assoc_uses_gt_names": True,
        "notes": [
            "Ghép người theo mapping tạo nhờ GT (oracle ở mức track).",
            "Frame lõi thất bại không được chấm (không có fallback); xem coverage.csv cột core_failed.",
            "masked: bỏ frame có margin identity mask > mask_margin_mm ở ref hoặc other (như OPT).",
            "r7_mean: TB theo người trong cặp rồi theo cặp; unit_mean: TB phẳng trên (người, cặp) như OPT.",
        ],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


# --------------------------------------------------------------------------- main
def _setup_logging(run_dir: Optional[Path], verbose: bool) -> None:
    log.handlers.clear()
    log.setLevel(logging.DEBUG)
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG if verbose else logging.INFO)
    ch.setFormatter(fmt)
    log.addHandler(ch)
    if run_dir is not None:
        fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        log.addHandler(fh)


def select_pairs(args, cams: List[str]) -> List[Tuple[str, str]]:
    if args.cams:
        pair = [c.strip() for c in args.cams.split(",") if c.strip()]
        if len(pair) != 2 or pair[0] == pair[1]:
            raise ConfigError("--cams cần đúng hai camera khác nhau, ví dụ cam01,cam02")
        missing = [c for c in pair if c not in cams]
        if missing:
            raise ConfigError(f"Camera không dùng được: {missing}. Có: {cams}")
        return [tuple(pair)]
    pool = cams
    if args.cam_pool:
        pool = [c.strip() for c in args.cam_pool.split(",") if c.strip()]
        missing = [c for c in pool if c not in cams]
        if missing or len(pool) < 2:
            raise ConfigError(f"--cam-pool cần ≥ 2 camera dùng được; thiếu {missing}. Có: {cams}")
    return list(itertools.permutations(pool, 2))


def requested_cams(args) -> Optional[List[str]]:
    """Camera mà --cams / --cam-pool cần; None = mọi camera."""
    spec = args.cams or args.cam_pool
    return [c.strip() for c in spec.split(",") if c.strip()] if spec else None


def load_source(args):
    """(ActionSource, thông tin nguồn cho run_meta). Bố cục h4d tự tải phần còn thiếu."""
    if args.opt_root is not None:
        src = load_action(args.opt_root, args.action, args.assoc_root, args.identity_mask)
        return src, {"mode": "opt", "opt_root": str(args.opt_root)}
    fetched = fetch_action(args.action, args.h4d_dir, args.data_dir, requested_cams(args),
                           download=not args.no_fetch)
    src = load_action_h4d(args.h4d_dir, args.data_dir, args.action, args.assoc_root, args.identity_mask)
    return src, {"mode": "h4d", "h4d_dir": str(args.h4d_dir), "data_dir": str(args.data_dir), "fetch": fetched}


def main(argv=None) -> int:
    args = parse_args(argv)
    _setup_logging(None, args.verbose)
    try:
        if not args.action:
            if args.opt_root is not None:
                acts = ", ".join(list_actions(args.opt_root))
                print("Cần --action. Các action có trong %s/inputs/drive: %s" % (args.opt_root, acts))
            else:
                print("Cần --action. Action trong %s/configs (số camera có mapping):" % args.h4d_dir)
                for a, n in list_h4d_actions(args.h4d_dir).items():
                    print(f"  {a:16} {n}")
            return 2
        src, source_meta = load_source(args)
        pairs = select_pairs(args, sorted(src.cams))
        cams_needed = sorted({c for p in pairs for c in p})

        if args.resume:
            run_dir = args.resume
            if not (run_dir / "run_meta.json").is_file():
                raise ConfigError(f"--resume: không có run_meta.json trong {run_dir}")
        else:
            run_dir = args.out / f"{args.action}_{time.strftime('%Y%m%d-%H%M%S')}"
        run_dir.mkdir(parents=True, exist_ok=True)
        _setup_logging(run_dir, args.verbose)
        log.info("Action %s: %d camera, %d cặp có thứ tự → %s", args.action, len(cams_needed), len(pairs), run_dir)

        t0 = time.time()
        ctx, meta = prepare(args, cams_needed, src)
        meta.update({
            "action": args.action, "version": __version__, "git_commit": _git_commit(),
            "argv": sys.argv if argv is None else list(argv), "source": source_meta,
            "config_path": str(src.config_path) if src.config_path else None,
            "pairs": [list(p) for p in pairs], "frame_filter": args.frames,
            "python": platform.python_version(), "numpy": np.__version__,
        })
        try:
            import cv2
            meta["opencv"] = cv2.__version__
        except Exception:  # pragma: no cover
            pass
        no_mask = [c for c, m in meta["cameras"].items() if not m["mask_key_present"]]
        if not meta["mask_available"]:
            log.warning("Không có tệp identity mask: chỉ tính bản unmasked")
        elif no_mask:
            log.warning("Mask không có khoá cho %s: các frame của camera này không bị loại", no_mask)
        no_ext = [c for c, m in meta["cameras"].items() if not m["eval_ok"]]
        if no_ext:
            log.warning("Không có extrinsic đánh giá cho %s: MPJPE của mọi cặp chứa chúng là NaN", no_ext)
        (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        log.info("Chuẩn bị xong trong %.1fs", time.time() - t0)

        run_pairs(ctx, pairs, run_dir, args.workers)
        meta["elapsed_s"] = round(time.time() - t0, 1)
        (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        summary = finalize(run_dir, pairs, meta)
        for proto, sm in summary["protocols"].items():
            for m, label in (("mpjpe_mm", "MPJPE"), ("pa_mpjpe_mm", "PA-MPJPE")):
                x = sm[m]
                log.info("%-8s %-8s r7=%s unit=%s | trung vị: frame=%s unit=%s (mm)", proto, label,
                         _fmt(x["r7_mean"]), _fmt(x["unit_mean"]),
                         _fmt(x["median_person_frame"]), _fmt(x["median_unit"]))
        log.info("Xong: %s", run_dir)
        return 0
    except (ConfigError, DataError) as e:
        log.error("%s", e)
        return e.exit_code


def _fmt(x) -> str:
    return "NaN" if x is None else f"{x:.1f}"


if __name__ == "__main__":
    sys.exit(main())
