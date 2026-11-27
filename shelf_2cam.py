
import yaml
import numpy as np

# Dataset Shelf: cung cấp dữ liệu ảnh, bounding box,
# đặc trưng Re-ID và các tham số hiệu chuẩn camera.
from src.dataset.shelf import Shelf

# Ghép các bounding box giữa nhiều camera,
# xác định bounding box nào thuộc cùng một người.
from src.box_clustering import multiViewHumanBoxesClustering

# Giải bài toán Multi-view 3D Human Pose:
# sử dụng các điểm 2D tương ứng từ nhiều camera
# để khôi phục tọa độ 3D bằng hình học đa thị giác.
from src.multiview_3d import solveMultiView3DHumanPoses

# Bundle Adjustment:
# tối ưu lại tọa độ 3D và các tham số camera
# nhằm giảm sai số chiếu lại (reprojection error).
from src.bundle_adjustment import bundleAdjustmentWrapper


# ============================================================
# 1. CẤU HÌNH THÍ NGHIỆM
# ============================================================

# Chỉ sử dụng camera số 0 và camera số 1.
# Các camera khác sẽ bị loại khỏi thí nghiệm.
KEEP_CAMS = [0, 1]

# Thư mục chứa dữ liệu dataset Shelf.
data_dir = './data/shelf'

# Frame cần thực hiện tái tạo 3D.
frame_id = 576

# Camera được chọn làm camera thế giới (world reference camera).
# Camera này đóng vai trò hệ quy chiếu khi biểu diễn tọa độ 3D.
wrld_cam_id = 0


# ============================================================
# 2. HÀM XÁC ĐỊNH CAMERA TỪ TÊN FILE
# ============================================================

def cam_of(path):
    """
    Xác định camera ID từ đường dẫn file bounding box.

    Ví dụ:
        path = '.../Camera0_2_....'
        Kết quả: 0

    Giải thích:
        - split('/')[-1]: lấy tên file.
        - split('_')[0]: lấy phần đầu, ví dụ 'Camera0'.
        - [6:]: bỏ chuỗi 'Camera', còn lại '0'.
        - int(...): chuyển thành số nguyên.
    """
    return int(str(path).split('/')[-1].split('_')[0][6:])


# ============================================================
# 3. KHỞI TẠO DATASET VÀ LỌC CAMERA
# ============================================================

# Đọc cấu hình dataset từ file YAML.
config = yaml.safe_load(open('./config/panoptic.yml', 'r'))

# Khởi tạo dataset Shelf với cấu hình tương ứng.
dataset = Shelf(data_dir, config=config)

# Chỉ giữ lại tham số hiệu chuẩn của các camera trong KEEP_CAMS.
#
# cam_params_dict thường chứa các thông tin camera như:
#   - Intrinsic parameters: tiêu cự, tâm ảnh...
#   - Extrinsic parameters: vị trí và hướng camera.
#
# k là camera ID, v là bộ tham số camera tương ứng.
dataset.cam_params_dict = {
    k: v for k, v in dataset.cam_params_dict.items()
    if int(k) in KEEP_CAMS
}

# Cập nhật số lượng camera sử dụng trong thí nghiệm.
dataset.num_cam = len(KEEP_CAMS)


# ============================================================
# 4. LẤY BOUNDING BOX VÀ ĐẶC TRƯNG RE-ID
# ============================================================

# Lấy bounding box của người xuất hiện tại frame 576
# trong các camera của dataset.
dataset.getSingleFrameMultiViewBoxes(frame_id)

# Lấy đặc trưng Re-ID (Re-Identification Feature)
# của từng bounding box.
#
# Các đặc trưng này thường là vector embedding được trích xuất
# từ hình ảnh người, dùng để nhận diện cùng một người
# xuất hiện trong các camera khác nhau.
#
# Kết quả:
#   box_reid_feat = {
#       'Camera0_2_...': feature_vector,
#       'Camera1_2_...': feature_vector,
#       ...
#   }
box_reid_feat = dataset.getFrameReIDFeat(frame_id)

# Tiếp tục lọc bounding box:
# chỉ giữ những bounding box thuộc camera 0 hoặc camera 1.
#
# f: tên file bounding box.
# v: vector đặc trưng Re-ID tương ứng.
box_reid_feat = {
    f: v for f, v in box_reid_feat.items()
    if cam_of(f) in KEEP_CAMS
}

# In danh sách bounding box còn lại để kiểm tra.
print(
    'Box con lai:',
    sorted(f.split('/')[-1] for f in box_reid_feat)
)


# ============================================================
# 5. GHÉP BOUNDING BOX GIỮA CÁC CAMERA
# ============================================================

# size_min=1:
# cho phép một cụm chỉ chứa một bounding box.
# Điều này có nghĩa là một người có thể chỉ xuất hiện
# trong duy nhất một camera.
#
# size_max=dataset.num_cam:
# số bounding box tối đa trong một cụm bằng số camera.
#
# method='kmeans_ssc':
# phương pháp clustering được sử dụng để nhóm các bounding box
# dựa trên đặc trưng Re-ID.
#
# Kết quả dự kiến:
# boxfile_clusters = {
#     person_id_1: [box_camera_0, box_camera_1],
#     person_id_2: [box_camera_0, box_camera_1],
#     ...
# }
#
# Lưu ý: đoạn này đang bị comment nên không được thực thi.
#
# boxfile_clusters = multiViewHumanBoxesClustering(
#     box_reid_feat,
#     size_min=1,
#     size_max=dataset.num_cam,
#     method='kmeans_ssc'
# )
# print(boxfile_clusters)


# Loại bỏ các cụm chỉ có một bounding box vì:
# không đủ dữ liệu từ hai camera để thực hiện triangulation.
#
# Đoạn này cũng đang bị comment.
#
# boxfile_clusters = {
#     k: v for k, v in boxfile_clusters.items()
#     if len(v) >= 2
# }


# ============================================================
# 6. LỰA CHỌN CÁCH GHÉP NGƯỜI: GROUND TRUTH HOẶC CLUSTERING
# ============================================================

# True:
# sử dụng Ground Truth ID có sẵn trong tên file
# để xác định bounding box thuộc cùng một người.
#
# False:
# sử dụng thuật toán clustering dựa trên đặc trưng Re-ID.
#
# Đây là một lựa chọn quan trọng khi thiết kế thí nghiệm:
# GT clustering giúp loại bỏ sai số do nhận diện sai người,
# qua đó tập trung đánh giá chất lượng tái tạo 3D.
USE_GT_CLUSTER = True

if USE_GT_CLUSTER:

    from collections import defaultdict

    # Tạo dictionary:
    # key   = person ID
    # value = danh sách bounding box thuộc người đó.
    #
    # defaultdict(list) tự động tạo list rỗng
    # khi gặp một person ID chưa xuất hiện.
    gt = defaultdict(list)

    # Duyệt qua tất cả bounding box đã được lọc.
    for f in box_reid_feat:

        # Ví dụ tên file:
        # Camera0_2_...
        #
        # split('/')[-1]: lấy tên file.
        # split('_')[1]: lấy phần thứ hai, tức person ID = 2.
        #
        # Gom bounding box của cùng một người vào một nhóm.
        gt[int(f.split('/')[-1].split('_')[1])].append(f)

    # Chuyển defaultdict thành dictionary thông thường.
    boxfile_clusters = dict(gt)

else:

    # Nếu không dùng Ground Truth:
    # thực hiện clustering tự động dựa trên đặc trưng Re-ID.
    #
    # Mỗi cụm đại diện cho một người được nhận diện
    # qua một hoặc nhiều camera.
    boxfile_clusters = multiViewHumanBoxesClustering(
        box_reid_feat,
        size_min=1,
        size_max=dataset.num_cam,
        method='kmeans_ssc'
    )


# ============================================================
# 7. CHỈ GIỮ NHỮNG NGƯỜI ĐƯỢC QUAN SÁT BỞI CẢ HAI CAMERA
# ============================================================

# Một người cần có ít nhất hai bounding box trong cụm.
#
# Với thí nghiệm chỉ sử dụng hai camera:
# điều kiện này tương ứng với việc người đó được quan sát
# ở cả hai camera (giả sử mỗi camera chỉ có một box/người).
#
# Những người chỉ xuất hiện trong một camera bị loại bỏ
# vì không thể tái tạo 3D bằng triangulation hai view.
boxfile_clusters = {
    k: v for k, v in boxfile_clusters.items()
    if len(v) >= 2
}

# In danh sách person ID còn lại.
print(
    'Nguoi thay o ca 2 camera:',
    list(boxfile_clusters.keys())
)


# ============================================================
# 8. TẠO CÁC ĐIỂM 2D TƯƠNG ỨNG GIỮA HAI CAMERA
# ============================================================

# Từ các cụm bounding box đã xác định cùng một người,
# tạo các cặp điểm 2D tương ứng giữa các camera.
#
# genPtsCorrepFromBoxClus:
#   - Lấy các điểm 2D (keypoints) bên trong bounding box.
#   - Xác định correspondence giữa các camera.
#   - Sắp xếp dữ liệu theo camera và theo người.
#
# pts_corresp_dict:
#   Dictionary chứa các điểm 2D tương ứng của từng camera.
#
# n_persons:
#   Số lượng người được đưa vào quá trình tái tạo 3D.
pts_corresp_dict, n_persons = dataset.genPtsCorrepFromBoxClus(
    boxfile_clusters
)

# Chỉ giữ correspondence của camera 0 và camera 1.
pts_corresp_dict = {
    k: v for k, v in pts_corresp_dict.items()
    if int(k) in KEEP_CAMS
}

# Kiểm tra các camera thực sự tham gia tái tạo
# và số lượng người được xử lý.
print(
    'Camera dung:',
    list(pts_corresp_dict.keys()),
    '| so nguoi:',
    n_persons
)


# ============================================================
# 9. TÁI TẠO TƯ THẾ 3D TỪ NHIỀU CAMERA
# ============================================================

# Giải bài toán Multi-view 3D Human Pose Estimation.
#
# Đầu vào:
#   pts_corresp_dict:
#       Các điểm 2D tương ứng của người trong từng camera.
#
#   dataset.cam_params_dict:
#       Tham số hiệu chuẩn của camera.
#
#   n_persons:
#       Số lượng người cần tái tạo.
#
#   Pts_prev=None:
#       Không sử dụng kết quả tái tạo 3D từ frame trước.
#       Đây là xử lý độc lập tại frame 576.
#
#   wrld_cam_id=0:
#       Chọn camera 0 làm hệ quy chiếu thế giới.
#
# Đầu ra:
#   Pts:
#       Các tọa độ 3D ban đầu của các keypoint.
#
#   BA_input:
#       Dữ liệu được chuẩn bị để đưa vào Bundle Adjustment.
#
#   wrld_cam_name:
#       Tên camera được sử dụng làm world reference.
#
# Về bản chất, bước này sử dụng hình học đa thị giác
# để khôi phục tọa độ 3D từ các quan sát 2D.
Pts, BA_input, wrld_cam_name = solveMultiView3DHumanPoses(
    pts_corresp_dict,
    dataset.cam_params_dict,
    n_persons,
    Pts_prev=None,
    wrld_cam_id=wrld_cam_id
)


# ============================================================
# 10. TỐI ƯU BẰNG BUNDLE ADJUSTMENT
# ============================================================

# Tối ưu lại nghiệm 3D và các tham số camera.
#
# BA thường tối thiểu hóa reprojection error:
#
#   E = sum || x_ij - project(P_i, Camera_j) ||^2
#
# Trong đó:
#   x_ij: điểm 2D quan sát được của keypoint i tại camera j.
#   P_i : tọa độ 3D của keypoint i.
#   Camera_j: tham số camera j.
#   project(...): phép chiếu điểm 3D lên mặt phẳng ảnh.
#
# fix_cam_pose=False:
# không cố định pose camera trong quá trình BA.
# Tùy cách triển khai của bundleAdjustmentWrapper,
# pose camera có thể được phép điều chỉnh.
#
# wrld_cam_id=0:
# sử dụng camera 0 làm hệ quy chiếu.
#
# Đầu ra:
#   Pts_BA: tọa độ 3D sau tối ưu.
#   M2s_BA: các tham số camera sau tối ưu.
Pts_BA, M2s_BA = bundleAdjustmentWrapper(
    BA_input,
    fix_cam_pose=False,
    wrld_cam_id=wrld_cam_id
)


# ============================================================
# 11. LƯU KẾT QUẢ VÀ KIỂM TRA
# ============================================================

# Lưu tọa độ 3D sau Bundle Adjustment thành file NumPy.
#
# Tên file:
#   shelf_2cam_frame576.npy
#
# File này có thể được đọc lại bằng:
#   Pts_BA = np.load('result/shelf_2cam_frame576.npy')
np.save(
    'result/shelf_2cam_frame%d.npy' % frame_id,
    Pts_BA
)

# In kích thước tensor tọa độ 3D.
# Shape cụ thể phụ thuộc vào cách triển khai của dataset
# và hàm solveMultiView3DHumanPoses.
print('Pts_BA shape:', np.shape(Pts_BA))
