# `uncali_eval`: UncaliPose 2 camera trên Harmony4D

Nâng cấp `shelf_2cam.py` (một frame, một cặp camera cố định của Shelf) thành chương trình đánh giá
hàng loạt:

- chạy **mọi frame** của một action, trên **mọi cặp camera có thứ tự** `(ref, other)`;
- tính **MPJPE** và **PA-MPJPE** trên 12 khớp, đơn vị mm;
- tổng hợp 3 tầng, cho cả bản **unmasked** và **masked** (identity mask của OPT).

Lõi `src/` (`solveMultiView3DHumanPoses`, `bundleAdjustmentWrapper`) giữ nguyên. `shelf_2cam.py`
giữ nguyên làm tham chiếu.

Dữ liệu đọc thẳng từ repo `optimization_model_monocular_3` (OPT): tracking, mapping người, GT 3D,
extrinsic và identity mask của OPT. Các quy tắc chọn frame và gộp track được chép từ OPT, nên kết quả
so được với `run_method_comparison.py` (lượt `EXT=1`).

## Nguyên tắc P9: calib thật chỉ dùng để đánh giá

- Lõi chỉ nhận điểm 2D thô của tracker (COCO-17 → Shelf-14, khớp `conf < 0.3` → NaN) và `K` của WHAM:
  `f = hypot(W, H)`, điểm chính ở tâm ảnh, `distCoef = zeros(5)`. `W, H` lấy từ video; nếu không đọc
  được video thì dùng `--image-size`, mặc định 3840×2160.
- Không khử méo fisheye và không đọc intrinsic thật ở bất kỳ đâu.
- Extrinsic thật chỉ dùng để tính MPJPE: đưa GT về hệ cam ref và lấy thang đo
  `s = ‖C_other − C_ref‖ / ‖t_est‖`. PA-MPJPE không cần calib.
- Vì vậy sai số do `K` của WHAM (lệch khoảng 2,5 lần so với `fx` thật) và do méo fisheye được tính
  vào kết quả.

## Chạy

Không cần tạo môi trường mới. Dùng bất kỳ Python ≥ 3.9 nào có `numpy`, `scipy`, `opencv-python`,
`pandas`, `pyyaml` và `joblib`, ví dụ `venv311` của OPT. `torch` chỉ cần ở lần đầu đọc mỗi
`tracking_results.pth`; sau đó dữ liệu được cache sang `cache/tracking/*.npz`.

Chạy cả 4 camera nghiệm thu (12 cặp):

```bash
PY=~/Documents/research/optimization_model_monocular_3/venv311/bin/python
$PY -m uncali_eval.run --action 002_mma5 --cam-pool cam01,cam05,cam10,cam19 --workers 3
```

Chạy một cặp, chỉ frame 0–49:

```bash
$PY -m uncali_eval.run --action 002_mma5 --cams cam01,cam02 --frames 0:50
```

Chạy mọi cặp (20 camera → 380 cặp, tốn nhiều giờ):

```bash
$PY -m uncali_eval.run --action 002_mma5 --workers 3
```

`shelf_2cam_h4d.py` ở gốc repo là lối vào tương đương: `python shelf_2cam_h4d.py --action ...`.

| Tham số | Ý nghĩa |
|---|---|
| `--action` | Thư mục trong `<opt-root>/inputs/drive`. Thiếu tham số này thì chương trình liệt kê các action có sẵn. |
| `--cams ref,other` | Chỉ chạy đúng cặp có thứ tự này. |
| `--cam-pool c1,…` | Vét cạn mọi cặp có thứ tự trong tập con này. Không có cả hai tham số thì chạy mọi camera. |
| `--opt-root` | Repo OPT. Mặc định `~/Documents/research/optimization_model_monocular_3` hoặc biến môi trường `UNCALI_OPT_ROOT`. |
| `--assoc-root` | Thư mục chứa `wham_<action>_<cam>_person_mapping.txt`. Mặc định là thư mục cạnh `tracking_results.pth`. |
| `--identity-mask`, `--mask-margin` | Mặc định `<opt-root>/configs/identity_mask_<action>.json`, ngưỡng 10 mm. |
| `--frames a:b[:step]` | Lọc frame (frame_id tuyệt đối, không gồm `b`). |
| `--workers N` | Số tiến trình song song theo cặp. Trên Mac nên ≤ 3. Kết quả không phụ thuộc N, vì RANSAC được đặt seed theo từng frame. |
| `--save-poses` | Lưu `Pts_BA` thô, `M2` và `s` của mọi frame vào `parts/<ref>__<other>/poses.npz`. |
| `--resume <thư mục>` | Bỏ qua các cặp đã xong trong một lượt chạy cũ. |

Mã thoát: `0` là xong, `2` là lỗi cấu hình, `3` là lỗi dữ liệu.

## Dữ liệu đọc từ OPT

```
<opt>/configs/<action>.yml                                   cameras[].extrinsic (CHỈ khối này)
<opt>/inputs/drive/<action>/exo/<cam>/**/tracking_results.pth
<opt>/inputs/drive/<action>/exo/<cam>/**/wham_<action>_<cam>_person_mapping.txt
<opt>/inputs/drive/<action>/exo/<cam>/images/*.mp4           chỉ để lấy W, H
<opt>/inputs/drive/<action>/processed_data/poses3d/00001.npy  = frame 0, {aria0x: (17, 4)} mét
<opt>/configs/identity_mask_<action>.json                    khoá wham_<action>_<cam>
```

Camera không có extrinsic với `world = gt` (ví dụ cam15 của 002_mma5) vẫn chạy được. Khi đó MPJPE
của mọi cặp chứa camera này là NaN (`no_extrinsic`), còn PA-MPJPE vẫn được tính.

## Thuật toán

```text
# A. Mỗi camera, làm một lần
tracking → Shelf-14; đọc mapping (bỏ track không có trong mapping hoặc gán 'x'; '@ a-b' giới hạn frame)
gộp track của mỗi người theo frame_id tuyệt đối: track DÀI NHẤT thắng chỗ chồng nhau,
  hoà thì track đứng trước trong mapping thắng, không nội suy            (= OPT compat._merge_person_tracks)
mask[uid] = {f : margin > 10 mm}; camera không có khoá trong tệp mask → không có thông tin mask

# B. Mỗi cặp có thứ tự (ref, other)
uids  = người có track ở cả hai camera
both  = F_ref ∩ F_other;  paired = both ∩ F_GT;  mask_excluded = paired ∩ (mask_ref ∪ mask_other)
với mỗi frame f ∈ ∪ both, nếu ít nhất một người có GT ở f:
    đưa vào lõi MỌI uid có track ở cả hai camera tại f (KHÔNG lọc theo GT hay mask)
    ref → key 0, other → key 1, wrld_cam_id = 0
    lõi thất bại (insufficient_points / pose_failed / ba_failed / degenerate_pose)
        → tính vào core_failed của các uid có f trong paired
    ngược lại, với mỗi uid có GT ở f: MPJPE, PA-MPJPE; gắn cờ identity_masked = f ∈ mask_excluded
coverage.csv: một dòng cho mỗi (người, ref, other), kể cả người GT không được ghép

# C. Tổng hợp, làm cho cả bản unmasked và bản masked (bỏ dòng identity_masked)
e[c,p,f] = trung bình trên các khớp hợp lệ trong 12 khớp
E[c,p]   = trung bình trên frame                          → per_person_sequence.csv
E[c]     = trung bình trên người trong cặp                → per_pair.csv
summary  = r7_mean (trung bình trên cặp)
         + unit_mean (trung bình phẳng trên (người, cặp), giống OPT)
         + các trung vị
```

Bỏ qua frame không có người nào có GT không làm đổi điểm chấm, vì mỗi frame được ước lượng độc lập.
Riêng `--save-poses` thì vẫn chạy cả những frame này.

## Đầu ra: `results/<action>_<YYYYmmdd-HHMMSS>/`

| Tệp | Nội dung |
|---|---|
| `per_joint.csv` | Một dòng = (cặp, frame, người, khớp): `err_mpjpe_mm`, `err_pa_mpjpe_mm`, `status`, `identity_masked`. |
| `per_person_frame.csv` | Trung bình theo khớp, cùng `scale_s` và `baseline_depth_ratio` = ‖t_est‖ / trung vị độ sâu. Tỉ số này không dùng calib; giá trị nhỏ nghĩa là nghiệm gần như không có baseline. |
| `per_person_sequence.csv`, `per_pair.csv` | Tổng hợp R7, có cột `protocol`. |
| `coverage.csv` | `gt_frames`, `ref_track_frames`, `other_track_frames`, `paired_frames`, `mask_ok`, `mask_excluded`, `core_failed`, `evaluated_unmasked`, `evaluated_masked`. |
| `errors.csv` | Lỗi mức frame, ghi với `person_uid` rỗng, và `no_gt`. |
| `summary.json` | Con số cuối cho từng protocol, tổng độ phủ, số frame lỗi theo loại. |
| `run_meta.json` | `K_wham` và nguồn của nó; `eval_ok` của từng camera; đường dẫn và sha1 của mapping; track không được gán; số frame chồng track; `mask_key_present`; commit; phiên bản thư viện. |
| `parts/<ref>__<other>/` | Kết quả riêng của từng cặp, dùng cho `--resume`. |

## Khác biệt còn lại so với OPT (phải ghi trong báo cáo)

1. **Frame lõi thất bại không được chấm.** Ta không có fallback, còn OPT chấm cả frame fallback. Phần
   bị bỏ nằm ở cột `core_failed` của `coverage.csv`. Muốn so với AOTR hay naive thì phải so trên giao
   các frame.
2. **Bộ khớp.** Ta chấm 12 khớp Shelf, OPT chấm `coco17` (17 khớp). Trung bình MPJPE theo từng khớp có
   thể lấy lại trên 12 khớp chung; PA-MPJPE thì không, vì Procrustes phụ thuộc bộ khớp.
3. **Chỉ so với lượt OPT chạy `EXT=1`.** Lượt `EXT=0` xoay ước lượng theo GT, khác giao thức MPJPE ở đây.
4. Ghép người dựa vào mapping được tạo nhờ GT, tức là oracle ở mức track (`assoc_uses_gt_names: true`).

## So với bộ tài liệu spec-kit v0.6

Code đi theo phân tích ngày 2026-12-01 (v0.7, tài liệu chưa cập nhật):

- quy tắc chồng track đổi từ "conf cao hơn" sang "track dài nhất thắng" (như OPT);
- mask đọc từ `identity_mask_<action>.json` của OPT thay cho `frames_following_other_person`;
- thêm `coverage.csv`, `unit_mean` và các trung vị.

Chưa làm so với tài liệu: đọc spreadsheet và tải từ Drive (R1, R5; ở đây đọc thẳng bố cục OPT), hỏi
action/camera với timeout 10 s (R2), `tools/sanity_check.py`, `tools/recompute_summary.py`.

## Kiểm thử

```bash
$PY -m unittest discover -s uncali_eval/tests -t .     # hoặc: python -m pytest -q uncali_eval/tests
```

Các ca kiểm thử:

- Dữ liệu tổng hợp không nhiễu chạy qua lõi thật: MPJPE và PA-MPJPE < 1 mm ở cả hai chiều `(A,B)` và `(B,A)`.
- P9: dùng spy kiểm tra lõi chỉ nhận `K_wham`, `distCoef = 0`, `R = I` và điểm 2D thô.
- Gộp track theo đúng ví dụ ở `docs/danh_gia_frame_va_bodyid.md` của OPT: 270, 140 và 200 frame.
- Identity mask.
- Tổng hợp R7 tính tay.
- `coverage.csv` của `run_pair`.
- GT loader.
