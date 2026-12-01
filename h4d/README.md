# `h4d/`: config, identity mask và mapping Harmony4D chép từ OPT

**Người dùng không cần đọc tệp này**: `python -m uncali_eval.run --action <action> ...` tự dùng `h4d/`
và tự tải phần còn lại từ Drive (xem `uncali_eval/README.md`). Tệp này dành cho **người duy trì**: khi cần
thêm action mới hoặc làm lại mapping/mask thì chạy các lệnh dưới đây trong repo
`optimization_model_monocular_3` (OPT), rồi chép kết quả vào đây và commit.

Thư mục này giữ trong repo các tệp nhỏ (khoảng 1,9 MB) mà chỉ OPT mới sinh ra được. Dữ liệu lớn
(`tracking_results.pth`, GT `poses3d.zip`) vẫn ở Google Drive; File ID của chúng nằm trong các tệp
`.yml` ở đây, và `uncali_eval.fetch` tải theo các ID đó.

```
h4d/
  configs/<action>.yml                                  24 action
  configs/identity_mask_<action>.json                   7 action
  mappings/<action>/wham_<action>_<cam>_person_mapping.txt   7 action
```

| Tệp | Sinh ra bởi (trong OPT) | Bản trong repo chép từ |
|---|---|---|
| `configs/<action>.yml` | notebook Colab `harmony4d_drive_index_colab_camera_params.ipynb` | `OPT/configs/harmony4d_yml (6)/` |
| `mappings/<action>/*.txt` | `python -m preprocessing_data.label_persons <yml>` | `OPT/inputs/drive/<action>/exo/<cam>/<action>_<cam>_wham/` |
| `configs/identity_mask_<action>.json` | `python build_identity_mask.py <yml> <json>` | `OPT/configs/` |

Mọi tệp được chép nguyên văn, không sửa. Khối `intrinsic` trong `.yml` không bao giờ được đọc (P9).

## 1. Bản chép hiện tại

Chép ngày 2026-12-01 từ OPT commit `65c34312` (nhánh `experiment/observability-aware-trust-region`),
lấy theo thư mục làm việc, kể cả tệp chưa commit. 124 tệp, đã so từng byte với nguồn.

| Action | mapping | identity mask | Ghi chú |
|---|---|---|---|
| 001_mma5 | 1/20 camera | có | mask đang sửa chưa commit trong OPT |
| 001_sword3 | 20/20 | có | mapping cam04, cam05 làm từ tracking có Drive ID khác ID trong `.yml` (xem mục 6) |
| 002_hugging | 3/3 | có | |
| 002_mma5 | 20/20 | có | |
| 003_mma5 | 20/20 | có | mask chưa commit trong OPT |
| 005_sword3 | không | có | OPT ghi chú mask này nghi bị ghi đè do pkl trùng tên |
| 008_ballroom2 | 10/20 | không | |
| 025_grappling2 | 19/19 | có | mask đang sửa chưa commit; GT ID trong `.yml` khác ID đã dùng (mục 6) |
| 16 action còn lại | không | không | chỉ có `.yml` |

Không chép:
- `identity_mask_grappling2_043.json`, `identity_mask_hugging_002.json`: tên kiểu cũ, không có `.yml` tương ứng.
- `OPT/output/person_labels/005_sword3/cam0{1,2}/wham_output_person_mapping.txt`: tên tệp không theo mẫu.
- `OPT/inputs/harmony4D/test_set/isolated/wham_harmony4D_041_grappling2_cam07_person_mapping.txt`: không có `.yml`.

## 2. Tạo `configs/<action>.yml` (notebook Colab)

1. Mở `harmony4d_drive_index_colab_camera_params.ipynb` trên Colab.
2. Ô cấu hình (ô thứ 3): `ROOT_FOLDER_ID = "1UX3jW_pA2FoJRNsXsjwHBUk5QjmSAlTK"` (thư mục Harmony4D trên
   Drive), `CAMERA_PARAMS = True` (để có khối `extrinsic`).
3. Chạy hết các ô, đăng nhập Google khi được hỏi. Ở câu hỏi phạm vi: Enter để quét mọi sequence, hoặc gõ
   tên một sequence (ví dụ `002_mma5`).
4. Notebook ghi mỗi action một tệp `/content/harmony4d_yml/<action>.yml` rồi nén thành
   `/content/harmony4d_yml.zip`. Tải zip về, giải nén vào một thư mục trong `OPT/configs/`
   (bản đang dùng: `configs/harmony4d_yml (6)/`).

Notebook chỉ ghi camera có đủ PKL, `tracking_results.pth`, video gốc, GT 3D và GT 2D. Mỗi lượt chạy
còn tạo một Google Sheet `Harmony4D Drive Index_<thời gian>` và một tệp JSON trong My Drive.

## 3. Tạo mapping (`label_persons.py`, trong OPT)

Mapping phải được làm từ đúng tệp tracking mà `.yml` trong `h4d/configs/` trỏ tới, nên chạy trên bản sao
của chính `.yml` đó. Script ghi thêm các khoá `*_local` vào tệp `.yml` nó đọc, nên dùng bản sao trong
`work_h4d/` để không đụng vào `configs/` của OPT:

```bash
cd ~/Documents/research/optimization_model_monocular_3
mkdir -p work_h4d && cp "configs/harmony4d_yml (6)/002_mma5.yml" work_h4d/
venv311/bin/python -m preprocessing_data.label_persons work_h4d/002_mma5.yml
```

- Tải bằng `gdown` vào `inputs/drive/002_mma5/`: pkl WHAM (khoảng 80 MB mỗi camera), tracking, video
  và GT. Tệp đã tải với cùng Drive ID thì không tải lại.
- Mỗi track WHAM được gán một người (`aria01`, `aria02`, ...) bằng cách bỏ phiếu theo PA-MPJPE so với GT.
  Tham số mặc định: `--margin-mm 10 --max-pa-mm 120 --min-vote-fraction 0.5`. GT chỉ dùng để đặt tên track.
- Kết quả: `inputs/drive/002_mma5/exo/camYY/002_mma5_camYY_wham/wham_002_mma5_camYY_person_mapping.txt`
  (kèm `_person_labels.json`).
- Mapping đã có thì được giữ nguyên; thêm `--overwrite` để làm lại.

## 4. Tạo identity mask (`build_identity_mask.py`, trong OPT)

Chạy sau bước 3, trên cùng tệp `.yml` (script đọc các khoá `pkl_local`, `ground_truth_dir_local` mà
bước 3 đã ghi vào). Ghi ra `work_h4d/` để không ghi đè mask đang có trong `OPT/configs/`:

```bash
cd ~/Documents/research/optimization_model_monocular_3
venv311/bin/python build_identity_mask.py work_h4d/002_mma5.yml work_h4d/identity_mask_002_mma5.json
```

Mask lưu, cho từng camera (khoá `wham_<action>_<cam>`), từng người và từng frame GT:
`margin = PA(pred, GT người đó) − PA(pred, GT người kia)` (mm). `uncali_eval` loại frame có
`margin > --mask-margin` (mặc định 10 mm) khỏi phép chấm `masked`.

## 5. Chép sang repo này

Đây đúng là lệnh đã dùng để tạo bản hiện tại. `YML` là thư mục `.yml` của bước 2; mask lấy từ
`OPT/configs/` (nếu dùng mask mới ở bước 4 thì chép thêm từ `work_h4d/`).

```bash
OPT=~/Documents/research/optimization_model_monocular_3
UP=~/Documents/research/UncalibPose/UncaliPose-BK
YML="$OPT/configs/harmony4d_yml (6)"
mkdir -p "$UP/h4d/configs" "$UP/h4d/mappings"
cp "$YML"/*.yml "$UP/h4d/configs/"
for a in $(ls "$UP/h4d/configs" | sed -n 's/\.yml$//p'); do
  [ -f "$OPT/configs/identity_mask_$a.json" ] && cp "$OPT/configs/identity_mask_$a.json" "$UP/h4d/configs/"
  for f in $(find "$OPT/inputs/drive/$a/exo" -name "wham_${a}_*_person_mapping.txt" 2>/dev/null); do
    mkdir -p "$UP/h4d/mappings/$a" && cp "$f" "$UP/h4d/mappings/$a/"
  done
done
```

Kiểm tra bản chép còn khớp với `.yml` nguồn (không in gì là khớp):

```bash
cd "$UP/h4d" && for f in configs/*.yml; do cmp -s "$f" "$YML/$(basename "$f")" || echo "khác: $f"; done
```

## 6. Khác biệt giữa `harmony4d_yml (6)` và `OPT/configs/<action>.yml`

OPT chạy `run_method_comparison.py` với `configs/<action>.yml`, không phải với `harmony4d_yml (6)`. Hai
nguồn trùng từng byte ở 8 action: 001_sword3, 002_mma5, 003_sword3, 007_ballroom2, 009_ballroom2,
010_sword2, 013_mma5, 016_mma4. `006_sword3` chỉ có trong `(6)`. Ở các action còn lại:

- **Extrinsic khác, MPJPE sẽ khác với OPT:**
  - phép quay lệch lớn: 002_hugging, 008_ballroom2, 010_ballroom2;
  - phép quay như nhau, `t` lệch khoảng 2 m: 002_sword3, 004_sword3, 005_sword3;
  - 001_mma5: cam15 có extrinsic trong OPT, không có trong `(6)`.
- **Drive ID khác:**
  - 025_grappling2: ID của GT (`ground_truth_dir`);
  - 005_sword3: tracking và pkl của cam10;
  - video của 001_mma5 cam20 và 003_mma5 cam09–cam19 (không ảnh hưởng: video chỉ dùng để đọc kích thước khung hình).
- **Camera:** OPT có 7 camera ở 005_sword3 và 14 ở 008_ballroom2; `(6)` có 20 ở cả hai.
- **Không ảnh hưởng:** `(6)` ghi `colmap_world: gt` cho mọi camera, OPT thường bỏ khoá này (`uncali_eval`
  mặc định `gt`); OPT có thêm segment `<action>_aria02` (do `label_persons --persons 2`) và các khoá `*_local`.

Ở 001_sword3, tệp tracking và pkl đã tải về cho cam04, cam05 có Drive ID khác cả hai nguồn `.yml`. Mapping
của hai camera này làm từ tệp đã tải, nên nếu tải lại theo `.yml` thì có thể không khớp track.

## 7. `uncali_eval` dùng các tệp này thế nào

- `configs/<action>.yml`: chỉ đọc `ground_truth_dir` và `cameras[].tracking_result` (Drive ID, để tải),
  `cameras[].extrinsic` và `colmap_world` (để tính MPJPE). Không đọc `intrinsic`, `pkl`, `video`.
- `mappings/<action>/`: camera nào có mapping thì mới được tải và chạy.
- `configs/identity_mask_<action>.json`: mặc định cho bản chấm `masked`.

Sau khi thêm hoặc đổi tệp ở đây, kiểm tra một action bằng:

```bash
python -m uncali_eval.run --action 002_mma5 --cams cam10,cam19 --frames 0:30:10
```

Đổi Drive ID trong `.yml` thì lần chạy sau tự tải lại tệp tương ứng (so với `data/h4d/<action>/fetch_source.json`).
