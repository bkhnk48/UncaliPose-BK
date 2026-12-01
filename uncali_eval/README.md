# `uncali_eval`: UncaliPose 2 camera trên Harmony4D

Nâng cấp `shelf_2cam.py` (một frame, một cặp camera cố định của Shelf) thành chương trình đánh giá
hàng loạt:

- chạy **mọi frame** của một action, trên **mọi cặp camera có thứ tự** `(ref, other)`;
- tính **MPJPE** và **PA-MPJPE** trên 12 khớp, đơn vị mm;
- tổng hợp 3 tầng, cho cả bản **unmasked** và **masked** (identity mask của OPT).

Lõi `src/` (`solveMultiView3DHumanPoses`, `bundleAdjustmentWrapper`) giữ nguyên. `shelf_2cam.py`
giữ nguyên làm tham chiếu.

Config (Drive ID, extrinsic), mapping track → người và identity mask nằm sẵn trong `h4d/` của repo,
chép từ repo `optimization_model_monocular_3` (OPT). Tracking và GT được tự tải từ Google Drive ở lần
chạy đầu. Người dùng không cần OPT. Các quy tắc chọn frame và gộp track được chép từ OPT, nên kết quả
so được với `run_method_comparison.py` (lượt `EXT=1`).

## Chạy trên máy mới

```bash
git clone -b feature/uncali-eval-h4d https://github.com/bkhnk48/UncaliPose-BK.git
cd UncaliPose-BK
python3 -m venv .venv && .venv/bin/pip install -r uncali_eval/requirements.txt
.venv/bin/python -m uncali_eval.run --action 002_mma5 --cam-pool cam01,cam05,cam10,cam19 --workers 3
```

- Lần đầu, chương trình tải `tracking_results.pth` của đúng các camera cần dùng và GT 3D vào
  `data/h4d/<action>/` (4 camera của 002_mma5: khoảng 70 MB; cả 20 camera: khoảng 260 MB). Các lần sau
  dùng lại, trừ khi Drive ID trong `h4d/configs/<action>.yml` đổi.
- Không tải pkl WHAM, video hay GT 2D. Kích thước khung hình lấy mặc định 3840×2160 (mọi video
  Harmony4D đã kiểm tra đều cỡ này); đổi bằng `--image-size`.
- Chỉ tải trước, không chạy: `python -m uncali_eval.fetch --action 002_mma5 [--cams cam01,cam05]`.
- Chạy `python -m uncali_eval.run` không có `--action` để xem các action và số camera có mapping.
  Hiện đủ mapping: 001_sword3, 002_hugging, 002_mma5, 003_mma5, 025_grappling2. Action khác cần người
  duy trì tạo mapping từ OPT, xem [h4d/README.md](../h4d/README.md).
- Tệp trên Drive phải được chia sẻ "Anyone with the link".

Ví dụ khác:

```bash
.venv/bin/python -m uncali_eval.run --action 002_mma5 --cams cam01,cam02 --frames 0:50   # một cặp, frame 0–49
.venv/bin/python -m uncali_eval.run --action 002_mma5 --workers 3   # mọi camera có mapping (20 → 380 cặp, nhiều giờ)
```

`shelf_2cam_h4d.py` ở gốc repo là lối vào tương đương: `python shelf_2cam_h4d.py --action ...`.

### Trên máy đã có repo OPT

`--opt-root` (hoặc biến môi trường `UNCALI_OPT_ROOT`) đọc thẳng bố cục của OPT, không tải gì:

```bash
PY=~/Documents/research/optimization_model_monocular_3/venv311/bin/python
$PY -m uncali_eval.run --opt-root ~/Documents/research/optimization_model_monocular_3 --action 002_mma5 --cam-pool cam01,cam05,cam10,cam19 --workers 3
```

Khi đó config là `<opt>/configs/<action>.yml`, không phải `h4d/configs/<action>.yml`. Hai bản khác
nhau ở một số action (xem mục 6 của `h4d/README.md`); với 002_mma5 chúng trùng nhau.

## Nguyên tắc P9: calib thật chỉ dùng để đánh giá

- Lõi chỉ nhận điểm 2D thô của tracker (COCO-17 → Shelf-14, khớp `conf < 0.3` → NaN) và `K` của WHAM:
  `f = hypot(W, H)`, điểm chính ở tâm ảnh, `distCoef = zeros(5)`. `W, H` lấy từ video nếu có; nếu không
  thì dùng `--image-size`, mặc định 3840×2160.
- Không khử méo fisheye và không đọc intrinsic thật ở bất kỳ đâu.
- Extrinsic thật chỉ dùng để tính MPJPE: đưa GT về hệ cam ref và lấy thang đo
  `s = ‖C_other − C_ref‖ / ‖t_est‖`. PA-MPJPE không cần calib.
- Vì vậy sai số do `K` của WHAM (lệch khoảng 2,5 lần so với `fx` thật) và do méo fisheye được tính
  vào kết quả.

## Tham số

| Tham số | Ý nghĩa |
|---|---|
| `--action` | Ví dụ `002_mma5`. Thiếu tham số này thì chương trình liệt kê các action có sẵn. |
| `--cams ref,other` | Chỉ chạy đúng cặp có thứ tự này. |
| `--cam-pool c1,…` | Vét cạn mọi cặp có thứ tự trong tập con này. Không có cả hai tham số thì chạy mọi camera có mapping. |
| `--h4d-dir` | Thư mục config/mapping/mask. Mặc định `h4d/` của repo. |
| `--data-dir` | Nơi lưu tracking và GT đã tải. Mặc định `data/h4d/`, hoặc biến môi trường `UNCALI_DATA_DIR`. |
| `--no-fetch` | Không tải từ Drive; thiếu dữ liệu thì báo lỗi. |
| `--opt-root` | Đọc thẳng repo OPT thay cho `--h4d-dir` và `--data-dir`. Mặc định lấy biến môi trường `UNCALI_OPT_ROOT` nếu có. |
| `--assoc-root` | Thư mục chứa `wham_<action>_<cam>_person_mapping.txt`. Mặc định `h4d/mappings/<action>/`; với `--opt-root` là thư mục cạnh `tracking_results.pth`. |
| `--identity-mask`, `--mask-margin` | Mặc định `<h4d-dir hoặc opt-root>/configs/identity_mask_<action>.json`, ngưỡng 10 mm. |
| `--frames a:b[:step]` | Lọc frame (frame_id tuyệt đối, không gồm `b`). |
| `--workers N` | Số tiến trình song song theo cặp. Trên Mac nên ≤ 3. Kết quả không phụ thuộc N, vì RANSAC được đặt seed theo từng frame. |
| `--save-poses` | Lưu `Pts_BA` thô, `M2` và `s` của mọi frame vào `parts/<ref>__<other>/poses.npz`. |
| `--resume <thư mục>` | Bỏ qua các cặp đã xong trong một lượt chạy cũ. |

Mã thoát: `0` là xong, `2` là lỗi cấu hình, `3` là lỗi dữ liệu.

## Dữ liệu

Mặc định (`h4d/` + `data/h4d/`):

```
h4d/configs/<action>.yml                                  segments[].ground_truth_dir, cameras[].tracking_result
                                                          (Drive ID) và cameras[].extrinsic (CHỈ các khoá này)
h4d/configs/identity_mask_<action>.json                   khoá wham_<action>_<cam>
h4d/mappings/<action>/wham_<action>_<cam>_person_mapping.txt
data/h4d/<action>/exo/<cam>/tracking_results.pth          tải từ Drive
data/h4d/<action>/processed_data/poses3d/00001.npy        = frame 0, {aria0x: (17, 4)} mét; tải từ Drive
data/h4d/<action>/fetch_source.json                       Drive ID, số byte, sha1 của tệp đã tải
```

Với `--opt-root`:

```
<opt>/configs/<action>.yml                                   cameras[].extrinsic (CHỈ khối này)
<opt>/inputs/drive/<action>/exo/<cam>/**/tracking_results.pth
<opt>/inputs/drive/<action>/exo/<cam>/**/wham_<action>_<cam>_person_mapping.txt
<opt>/inputs/drive/<action>/exo/<cam>/images/*.mp4           chỉ để lấy W, H
<opt>/inputs/drive/<action>/processed_data/poses3d/00001.npy
<opt>/configs/identity_mask_<action>.json
```

Camera không có extrinsic với `world = gt` (ví dụ cam15 của 002_mma5) vẫn chạy được. Khi đó MPJPE
của mọi cặp chứa camera này là NaN (`no_extrinsic`), còn PA-MPJPE vẫn được tính.

Tệp tải về được coi là không tin cậy: zip GT chỉ lấy các tệp `.npy`, đường dẫn tuyệt đối hoặc có `..`
bị từ chối, dung lượng giải nén có giới hạn; trang HTML (khi Drive từ chối quyền) bị phát hiện và báo lỗi.
`tracking_results.pth` là pickle, nên chỉ tải theo Drive ID ghi trong `h4d/configs` của repo.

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
| `run_meta.json` | Nguồn dữ liệu (`source`: `h4d` kèm Drive ID và sha1 các tệp đã tải, hoặc `opt`); `K_wham` và nguồn của nó; `eval_ok` của từng camera; đường dẫn và sha1 của mapping; track không được gán; số frame chồng track; `mask_key_present`; commit; phiên bản thư viện. |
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
- thêm `coverage.csv`, `unit_mean` và các trung vị;
- tải từ Drive theo Drive ID trong `h4d/configs/<action>.yml` (chép từ OPT), thay cho đọc spreadsheet (R1, R5).

Chưa làm so với tài liệu: hỏi action/camera với timeout 10 s (R2), `tools/sanity_check.py`,
`tools/recompute_summary.py`.

## Kiểm thử

```bash
.venv/bin/python -m unittest discover -s uncali_eval/tests -t .     # hoặc: python -m pytest -q uncali_eval/tests
```

Các ca kiểm thử:

- Dữ liệu tổng hợp không nhiễu chạy qua lõi thật: MPJPE và PA-MPJPE < 1 mm ở cả hai chiều `(A,B)` và `(B,A)`.
- P9: dùng spy kiểm tra lõi chỉ nhận `K_wham`, `distCoef = 0`, `R = I` và điểm 2D thô.
- Gộp track theo đúng ví dụ ở `docs/danh_gia_frame_va_bodyid.md` của OPT: 270, 140 và 200 frame.
- Identity mask.
- Tổng hợp R7 tính tay.
- `coverage.csv` của `run_pair`.
- GT loader.
- Tải từ Drive (Drive giả, không cần mạng): chỉ tải camera có mapping, dùng lại khi Drive ID không đổi,
  tải lại khi ID đổi, `--no-fetch`, từ chối trang HTML và zip có đường dẫn `..` hoặc tuyệt đối.
