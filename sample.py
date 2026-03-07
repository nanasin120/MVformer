import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights
from get_extrinsic import get_extrinsic
from poseNetwork import poseNetwork
from Voxformer import VoxFormer
from projector import projector
from Loss import Minimum_Reprojection_Loss, Smooth_Loss
from tumblerDataset import sDataset
import random
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
from draw_voxel import drawVoxel

# B, C, H, W = 8, 3, 192, 640

img_dir = r'data\tumbler'
dataset = sDataset(img_dir=img_dir)
sample_idx = random.randint(0, len(dataset))
sample = dataset[0]

images = sample['images']
intrinsic = sample['intrinsic']

# print(images.shape)
# print(intrinsic.shape)

source_image1 = images[0, ...].unsqueeze(0)
target_image = images[1, ...].unsqueeze(0)
source_image2 = images[2, ...].unsqueeze(0)
intrinsic = intrinsic.unsqueeze(0)

pose_model = poseNetwork()
# pose_model.load_state_dict(torch.load(r'pose_model_save\pose_model_epoch_20.pth', weights_only=True))
pose_model.load_state_dict(torch.load(r'pose_model_save\best_pose_model_epoch.pth', weights_only=True))

pose1 = pose_model(target_image, source_image1) # target에서 source로의 회전과 이동
pose2 = pose_model(target_image, source_image2) # target에서 source로의 회전과 이동

extrinsic1 = get_extrinsic(pose1) # target에서 source로의 외부행렬
extrinsic2 = get_extrinsic(pose2) # target에서 source로의 외부행렬

depth_voxel_moxel = VoxFormer(d_model = 128, pred_num=1, image_height=192, image_width=640)
# depth_voxel_moxel.load_state_dict(torch.load(r'depth_model_save\depth_model_epoch_20.pth', weights_only=True))
depth_voxel_moxel.load_state_dict(torch.load(r'depth_model_save\best_depth_model_epoch.pth', weights_only=True))

input_image = torch.stack([source_image1, target_image, source_image2], dim=1)
input_intrinsic = torch.stack([intrinsic, intrinsic, intrinsic], dim=1)
input_extrinsic = torch.stack([extrinsic1, torch.eye(4).unsqueeze(0), extrinsic2], dim=1)

# print(input_image.shape)
# print(input_intrinsic.shape)
# print(input_extrinsic.shape)

fine_depth, voxel, voxelised = depth_voxel_moxel(input_image, input_intrinsic, input_extrinsic)

print(voxel.shape)
print(voxelised.shape)

# project_model = projector()
# projected_image_1 = project_model(dummy_source_image1, fine_depth, pose1, dummy_intrinsic)
# projected_image_2 = project_model(dummy_source_image2, fine_depth, pose2, dummy_intrinsic)

# criterion_reprojection = Minimum_Reprojection_Loss()
# criereion_smooth = Smooth_Loss()

# loss_p = criterion_reprojection(dummy_target_image, dummy_source_image1, dummy_source_image2, projected_image_1, projected_image_2)
# loss_s = criereion_smooth(fine_depth, dummy_target_image)

# print(projected_image_1.shape)

target_image = target_image.squeeze(0).permute(1, 2, 0).cpu().numpy()
mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])
target_image = target_image * std + mean
target_image = (target_image * 255).astype(np.uint8)

disp = fine_depth[0].squeeze(0).detach().cpu().numpy()
disp = (disp - disp.min()) / (disp.max() - disp.min() + 1e-7)
#disp = (disp * 255).astype(np.uint8)
magma_map = matplotlib.colormaps['magma']
disp_magma = magma_map(disp) # [H, W, 4]
disp_magma = (disp_magma[:, :, :3] * 255).astype(np.uint8)

combined_img = np.hstack((target_image, disp_magma))

pil_img = Image.fromarray(combined_img)
pil_img.show()

pred_voxel = F.softmax(voxel[0, 0], dim=-1).detach().cpu()
pred_voxel = (pred_voxel > 0.3).numpy()

# prob_dist = F.softmax(voxel[0, 0], dim=-1).detach().cpu()

# # Z축(깊이) 방향으로 가장 확률이 높은 인덱스를 찾음 [Y, X]
# max_indices = torch.argmax(prob_dist, dim=-1)

# # 빈 복셀 맵 생성
# clean_voxel = np.zeros_like(prob_dist.numpy())

# # Y, X 좌표를 돌면서 가장 확률이 높은 Z 위치에만 1을 찍음 (노이즈 필터링 0.1)
# Y, X = max_indices.shape
# for y in range(Y):
#     for x in range(X):
#         z = max_indices[y, x]
#         if prob_dist[y, x, z] > 0.1: # 최소 10% 이상의 확신이 있을 때만
#             clean_voxel[y, x, z] = 1

# pred_voxel = clean_voxel

drawVoxel(pred_voxel)