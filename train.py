import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from Voxformer import VoxFormer
from poseNetwork import poseNetwork
from projector import projector
from tumblerDataset import tumblerDataset
from Loss import Minimum_Reprojection_Loss, Smooth_Loss
from get_extrinsic import get_extrinsic
import time
import os

depth_voxel_model_save_path = r'./depth_model_save'
if not os.path.exists(depth_voxel_model_save_path): os.makedirs(depth_voxel_model_save_path)
pose_model_save_path = r'./pose_model_save'
if not os.path.exists(pose_model_save_path): os.makedirs(pose_model_save_path)

# --- Hyperparameter ---
batch_size = 4 # if batch_size = 8 : one batch 70 second
Epochs = 5
learning_rate = 0.0001
save_interval = 5
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# --- Hyperparameter ---

# --- data setting ---
img_dir = r'data\frames'
full_dataset = tumblerDataset(img_dir)
dataset_size = len(full_dataset)

train_size = int(0.8 * dataset_size)
test_size = dataset_size - train_size

train_indices = list(range(0, train_size))
test_indices = list(range(train_size, dataset_size))

train_dataset = Subset(full_dataset, train_indices)
test_dataset = Subset(full_dataset, test_indices)

train_loader = DataLoader(
    dataset= train_dataset,
    batch_size= batch_size,
    shuffle=True,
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

optimizer = optim.Adam(list(depth_voxel_moxel.parameters()) + list(pose_model.parameters()), lr=learning_rate)
scheduler = optim.lr_scheduler.MultiStepLR(optimizer, [150, 200], 0.1)

criterion_reprojection = Minimum_Reprojection_Loss().to(device)
criterion_smooth = Smooth_Loss().to(device)

def train():
    print('Train Start')
    best_avg_test_loss = float('inf')

    for epoch in range(Epochs + 1):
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

            fine_depth, _ = depth_voxel_moxel(input_images, input_intrinsic, input_extrinsic)

            projected_image_1 = project_model(source1_image, fine_depth, pose1, intrinsic)
            projected_image_2 = project_model(source2_image, fine_depth, pose2, intrinsic)

            loss_p = criterion_reprojection(target_image, source1_image, source2_image, projected_image_1, projected_image_2)
            loss_s = criterion_smooth(fine_depth, target_image)

            total_loss = (loss_p + 0.001 * loss_s)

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

        with torch.no_grad():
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

                fine_depth, _ = depth_voxel_moxel(input_images, input_intrinsic, input_extrinsic)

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
        
        if avg_test_loss < best_avg_test_loss:
            best_avg_test_loss = avg_test_loss
            depth_save_path = os.path.join(depth_voxel_model_save_path, f'best_depth_model_epoch.pth')
            torch.save(depth_voxel_moxel.state_dict(), depth_save_path)

            pose_save_path = os.path.join(pose_model_save_path, f'best_pose_model_epoch.pth')
            torch.save(pose_model.state_dict(), pose_save_path)

            print(f'New Best Model Saved! Loss : {best_avg_test_loss:.4f}')    

        scheduler.step()    

if __name__ == "__main__":
    train()