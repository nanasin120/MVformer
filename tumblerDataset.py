import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import numpy as np
import os

class sDataset(Dataset):
    def __init__(self, img_dir):
        self.img_dir = img_dir
        self.img_files = sorted(os.listdir(img_dir))

        self.K = torch.tensor([
                [600.0,   0.0, 320.0],
                [  0.0, 600.0,  96.0],
                [  0.0,   0.0,   1.0]
            ], dtype=torch.float32)
        # self.K = torch.stack([K, K, K], dim=0)
        self.transform = transforms.Compose([
            transforms.Resize((192, 640)), # 혹시 모르니 리사이즈 추가
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    def __len__(self):
        return len(self.img_files)-2 # 3개씩 하니 맨뒤 두개 날림
    
    def __getitem__(self, idx):
        src1_path = os.path.join(self.img_dir, self.img_files[idx])
        target_path = os.path.join(self.img_dir, self.img_files[idx+1])
        src2_path = os.path.join(self.img_dir, self.img_files[idx+2])

        imgs = [self.transform(Image.open(p).convert('RGB')) for p in [src1_path, target_path, src2_path]]

        imgs_tensor = torch.stack(imgs, dim=0) # [3, 3, H, W]

        return {
            'images' : imgs_tensor, 
            'intrinsic' : self.K
        }