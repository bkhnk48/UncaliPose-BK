import yaml, numpy as np
from src.dataset.shelf import Shelf
from src.box_clustering import multiViewHumanBoxesClustering
from src.multiview_3d import solveMultiView3DHumanPoses
from src.bundle_adjustment import bundleAdjustmentWrapper

KEEP_CAMS = [0, 1]
data_dir  = './data/shelf'
frame_id  = 576
wrld_cam_id = 0

def cam_of(path):
    return int(str(path).split('/')[-1].split('_')[0][6:])

config  = yaml.safe_load(open('./config/panoptic.yml', 'r'))
dataset = Shelf(data_dir, config=config)
dataset.cam_params_dict = {k: v for k, v in dataset.cam_params_dict.items()
                           if int(k) in KEEP_CAMS}
dataset.num_cam = len(KEEP_CAMS)

dataset.getSingleFrameMultiViewBoxes(frame_id)
box_reid_feat = dataset.getFrameReIDFeat(frame_id)
box_reid_feat = {f: v for f, v in box_reid_feat.items() if cam_of(f) in KEEP_CAMS}
print('Box con lai:', sorted(f.split('/')[-1] for f in box_reid_feat))

# size_min=1: cho phép người chỉ thấy ở 1 camera
#boxfile_clusters = multiViewHumanBoxesClustering(
#    box_reid_feat, size_min=1, size_max=dataset.num_cam, method='kmeans_ssc')
#print(boxfile_clusters)

# Bỏ người chỉ thấy ở 1 camera (không tam giác hóa được)
#boxfile_clusters = {k: v for k, v in boxfile_clusters.items() if len(v) >= 2}
USE_GT_CLUSTER = True

if USE_GT_CLUSTER:
    from collections import defaultdict
    gt = defaultdict(list)
    for f in box_reid_feat:
        gt[int(f.split('/')[-1].split('_')[1])].append(f)   # 'Camera0_2_...' -> người 2
    boxfile_clusters = dict(gt)
else:
    boxfile_clusters = multiViewHumanBoxesClustering(
        box_reid_feat, size_min=1, size_max=dataset.num_cam, method='kmeans_ssc')

boxfile_clusters = {k: v for k, v in boxfile_clusters.items() if len(v) >= 2}
print('Nguoi thay o ca 2 camera:', list(boxfile_clusters.keys()))

pts_corresp_dict, n_persons = dataset.genPtsCorrepFromBoxClus(boxfile_clusters)
pts_corresp_dict = {k: v for k, v in pts_corresp_dict.items() if int(k) in KEEP_CAMS}
print('Camera dung:', list(pts_corresp_dict.keys()), '| so nguoi:', n_persons)

Pts, BA_input, wrld_cam_name = solveMultiView3DHumanPoses(
    pts_corresp_dict, dataset.cam_params_dict, n_persons,
    Pts_prev=None, wrld_cam_id=wrld_cam_id)
Pts_BA, M2s_BA = bundleAdjustmentWrapper(
    BA_input, fix_cam_pose=False, wrld_cam_id=wrld_cam_id)

np.save('result/shelf_2cam_frame%d.npy' % frame_id, Pts_BA)
print('Pts_BA shape:', np.shape(Pts_BA))
