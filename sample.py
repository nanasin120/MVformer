import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights
from get_extrinsic import get_extrinsic
from poseNetwork import poseNetwork
from Voxformer import VoxFormer
from projector import projector
from Loss import Minimum_Reprojection_Loss, Smooth_Loss
from tumblerDataset import tumblerDataset
import random
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
from draw_voxel import drawVoxel

# B, C, H, W = 8, 3, 192, 640

img_dir = r'data\frames'
dataset = tumblerDataset(img_dir=img_dir)
sample_idx = random.randint(0, len(dataset))
sample = dataset[sample_idx]

images = sample['images']
intrinsic = sample['intrinsic']

# print(images.shape)
# print(intrinsic.shape)

source_image1 = images[0, ...].unsqueeze(0)
target_image = images[1, ...].unsqueeze(0)
source_image2 = images[2, ...].unsqueeze(0)
intrinsic = intrinsic.unsqueeze(0)

pose_model = poseNetwork()
pose_model.load_state_dict(torch.load(r'pose_model_save\pose_model_epoch_5.pth', weights_only=True))

pose1 = pose_model(target_image, source_image1) # target에서 source로의 회전과 이동
pose2 = pose_model(target_image, source_image2) # target에서 source로의 회전과 이동

extrinsic1 = get_extrinsic(pose1) # target에서 source로의 외부행렬
extrinsic2 = get_extrinsic(pose2) # target에서 source로의 외부행렬

voxFormer = VoxFormer(d_model = 128, pred_num=1, image_height=192, image_width=640)
voxFormer.load_state_dict(torch.load(r'depth_model_save\depth_model_epoch_5.pth', weights_only=True))

input_image = torch.stack([source_image1, target_image, source_image2], dim=1)
input_intrinsic = torch.stack([intrinsic, intrinsic, intrinsic], dim=1)
input_extrinsic = torch.stack([extrinsic1, torch.eye(4).unsqueeze(0), extrinsic2], dim=1)

# print(input_image.shape)
# print(input_intrinsic.shape)
# print(input_extrinsic.shape)

fine_depth, voxel = voxFormer(input_image, input_intrinsic, input_extrinsic)


print(voxel.shape)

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

pred_voxel = torch.sigmoid(voxel[0, 0]).detach().cpu()
pred_voxel = (pred_voxel > 0.5).numpy()
print(pred_voxel.shape)
drawVoxel(pred_voxel)