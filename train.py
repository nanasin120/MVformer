import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from Voxformer import VoxFormer
from poseNetwork import poseNetwork
from projector import projector
from tumblerDataset import sDataset
from Loss import Minimum_Reprojection_Loss, Smooth_Loss
from get_extrinsic import get_extrinsic
import time
import os
import matplotlib
from PIL import Image
import numpy as np

depth_voxel_model_save_path = r'./depth_model_save'
if not os.path.exists(depth_voxel_model_save_path): os.makedirs(depth_voxel_model_save_path)
pose_model_save_path = r'./pose_model_save'
if not os.path.exists(pose_model_save_path): os.makedirs(pose_model_save_path)
img_save_path = r'./image_save'
if not os.path.exists(img_save_path): os.makedirs(img_save_path)

# --- Hyperparameter ---
batch_size = 4 # if batch_size = 8 : one batch 70 second
Epochs = 70
learning_rate = 0.0001
save_interval = 25
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# --- Hyperparameter ---

# --- data setting ---
img_dir = r'data\tumbler'
full_dataset = sDataset(img_dir)

# dataset_size = len(full_dataset)

# train_size = int(0.8 * dataset_size)
# test_size = dataset_size - train_size

# train_indices = list(range(0, train_size))
# test_indices = list(range(train_size, dataset_size))

# train_dataset = Subset(full_dataset, train_indices)
# test_dataset = Subset(full_dataset, test_indices)

train_dataset = full_dataset
test_dataset = full_dataset

train_loader = DataLoader(
    dataset= train_dataset,
    batch_size= batch_size,
    shuffle=True, # 과적합이 목적이니 False로
    pin_memory=True
)

test_loader = DataLoader(
    dataset= test_dataset,
    batch_size= batch_size,
    shuffle=False,
    pin_memory=True
)
# --- data setting ---

depth_voxel_moxel = VoxFormer(d_model = 128, pred_num=1, image_height=192, image_width=640).to(device)
pose_model = poseNetwork().to(device)
project_model = projector().to(device)

pose_model.load_state_dict(torch.load(r'pose_model_save\best_pose_model_epoch.pth', weights_only=True))
depth_voxel_moxel.load_state_dict(torch.load(r'depth_model_save\best_depth_model_epoch.pth', weights_only=True))

optimizer = optim.Adam(list(depth_voxel_moxel.parameters()) + list(pose_model.parameters()), lr=learning_rate)
scheduler = optim.lr_scheduler.MultiStepLR(optimizer, [150, 200], 0.1)

criterion_reprojection = Minimum_Reprojection_Loss().to(device)
criterion_smooth = Smooth_Loss().to(device)

def train():
    print('Train Start')
    best_avg_test_loss = float('inf')

    for epoch in range(0, Epochs + 1):
        epoch_start_time = time.time()

        depth_voxel_moxel.train()
        pose_model.train()
        project_model.train()

        train_loss = 0.0

        batch_start_time = time.time()
        for batch_idx, batch in enumerate(train_loader):
            images = batch['images'].to(device) # [B, 3, 3, 182, 640]
            intrinsic = batch['intrinsic'].to(device) # [B, 3, 3]
            B = images.shape[0]

            optimizer.zero_grad()

            source1_image = images[:, 0, ...]
            target_image = images[:, 1, ...]
            source2_image = images[:, 2, ...]

            pose1 = pose_model(target_image, source1_image)
            pose2 = pose_model(target_image, source2_image)

            extrinsic1 = get_extrinsic(pose1)
            extrinsic2 = get_extrinsic(pose2)
            target_extrinsic = torch.eye(4).to(device).unsqueeze(0).repeat(B, 1, 1)

            input_images = images
            input_intrinsic = torch.stack([intrinsic, intrinsic, intrinsic], dim=1)
            input_extrinsic = torch.stack([extrinsic1, target_extrinsic, extrinsic2], dim=1)

            fine_depth, out_voxels, pseudo_gt = depth_voxel_moxel(input_images, input_intrinsic, input_extrinsic)

            projected_image_1 = project_model(source1_image, fine_depth, pose1, intrinsic)
            projected_image_2 = project_model(source2_image, fine_depth, pose2, intrinsic)

            loss_p = criterion_reprojection(target_image, source1_image, source2_image, projected_image_1, projected_image_2)
            loss_s = criterion_smooth(fine_depth, target_image)

            with torch.no_grad():
                num_pos = torch.sum(pseudo_gt).clamp(min=1.0) 
                num_neg = torch.sum(1.0 - pseudo_gt)
                
                pos_weight = (num_neg / num_pos).detach()

            loss_voxel = torch.nn.functional.binary_cross_entropy_with_logits(out_voxels, pseudo_gt.detach(), pos_weight=pos_weight)

            total_loss = (loss_p + 0.01 * loss_s + 0.01 * loss_voxel)

            total_loss.backward()
            optimizer.step()

            if batch_idx % 10 == 0:
                batch_end_time = time.time()
                print(f'Epoch [{epoch}/{Epochs}] Batch [{batch_idx}/{len(train_loader)}] Loss_total : {total_loss.item():.4f} Time : {batch_end_time-batch_start_time:.4f}')
                batch_start_time = time.time()

            train_loss += total_loss.item()

        
        depth_voxel_moxel.eval()
        pose_model.eval()
        project_model.eval()
        test_loss = 0.0

        if epoch % 10 == 0:
            with torch.no_grad():
                sample = test_dataset[0]

                images = sample['images'].to(device)
                intrinsic = sample['intrinsic'].to(device)

                source_image1 = images[0, ...].unsqueeze(0)
                target_image = images[1, ...].unsqueeze(0)
                source_image2 = images[2, ...].unsqueeze(0)
                intrinsic = intrinsic.unsqueeze(0)

                pose1 = pose_model(target_image, source_image1) # target에서 source로의 회전과 이동
                pose2 = pose_model(target_image, source_image2) # target에서 source로의 회전과 이동

                extrinsic1 = get_extrinsic(pose1) # target에서 source로의 외부행렬
                extrinsic2 = get_extrinsic(pose2) # target에서 source로의 외부행렬

                input_image = torch.stack([source_image1, target_image, source_image2], dim=1)
                input_intrinsic = torch.stack([intrinsic, intrinsic, intrinsic], dim=1)
                input_extrinsic = torch.stack([extrinsic1, torch.eye(4).to(device).unsqueeze(0), extrinsic2], dim=1)

                fine_depth, _, _ = depth_voxel_moxel(input_image, input_intrinsic, input_extrinsic)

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

                save_path = os.path.join(img_save_path, f'epoch_{epoch:03d}_result.png')
                pil_img.save(save_path)
                
                print(f'==> Visualization saved: {save_path}')
                
                

                for batch in test_loader:
                    images = batch['images'].to(device) # [B, 3, 3, 182, 640]
                    intrinsic = batch['intrinsic'].to(device) # [B, 3, 3]
                    B = images.shape[0]

                    source1_image = images[:, 0, ...]
                    target_image = images[:, 1, ...]
                    source2_image = images[:, 2, ...]

                    pose1 = pose_model(target_image, source1_image)
                    pose2 = pose_model(target_image, source2_image)

                    extrinsic1 = get_extrinsic(pose1)
                    extrinsic2 = get_extrinsic(pose2)
                    target_extrinsic = torch.eye(4).to(device).unsqueeze(0).repeat(B, 1, 1)

                    input_images = images
                    input_intrinsic = torch.stack([intrinsic, intrinsic, intrinsic], dim=1)
                    input_extrinsic = torch.stack([extrinsic1, target_extrinsic, extrinsic2], dim=1)

                    fine_depth, _, _ = depth_voxel_moxel(input_images, input_intrinsic, input_extrinsic)

                    projected_image_1 = project_model(source1_image, fine_depth, pose1, intrinsic)
                    projected_image_2 = project_model(source2_image, fine_depth, pose2, intrinsic)

                    loss_p = criterion_reprojection(target_image, source1_image, source2_image, projected_image_1, projected_image_2)
                    loss_s = criterion_smooth(fine_depth, target_image)

                    total_loss = (loss_p + 0.001 * loss_s)

                    test_loss += total_loss.item()

        avg_train_loss = train_loss / len(train_loader)
        avg_test_loss = test_loss / len(test_loader)

        epoch_end_time = time.time()

        print(f'==> Epoch {epoch} 완료 Train Loss : {avg_train_loss:.4f} Test Loss : {avg_test_loss:.4f} Time : {epoch_end_time-epoch_start_time:.4f}')

        if epoch % save_interval == 0:
            depth_save_path = os.path.join(depth_voxel_model_save_path, f'depth_model_epoch_{epoch}.pth')
            torch.save(depth_voxel_moxel.state_dict(), depth_save_path)

            pose_save_path = os.path.join(pose_model_save_path, f'pose_model_epoch_{epoch}.pth')
            torch.save(pose_model.state_dict(), pose_save_path)
            
            print(f'Saved : {depth_save_path}, {pose_save_path}')
        
        if epoch % 10 == 0 and avg_test_loss < best_avg_test_loss:
            best_avg_test_loss = avg_test_loss
            depth_save_path = os.path.join(depth_voxel_model_save_path, f'best_depth_model_epoch.pth')
            torch.save(depth_voxel_moxel.state_dict(), depth_save_path)

            pose_save_path = os.path.join(pose_model_save_path, f'best_pose_model_epoch.pth')
            torch.save(pose_model.state_dict(), pose_save_path)

            print(f'New Best Model Saved! Loss : {best_avg_test_loss:.4f}')    

        scheduler.step()    

if __name__ == "__main__":
    train()