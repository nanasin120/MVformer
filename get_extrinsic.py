import torch
import torch.nn as nn
import torch.nn.functional as F

def get_extrinsic(pose):
    B = pose.shape[0]
    axisangle = pose[:, :3] # [B, 3]
    translation = pose[:, 3:] # [B, 3]

    rotation = rot_from_axisangle(axisangle) # [B, 3, 3]
    under = torch.tensor([0, 0, 0, 1], dtype=torch.float32, device=pose.device) # [4]
    under = under.unsqueeze(0).unsqueeze(0).expand(B, 1, 4) #[B, 4]

    extrinsic = torch.cat([rotation, translation.unsqueeze(2)], dim=2) # [B, 3, 4]
    extrinsic = torch.cat([extrinsic, under], dim=1) # [B, 4, 4]

    return extrinsic

def rot_from_axisangle(axisangle):
    # axisangle : [B, 3]
    theta = torch.norm(axisangle, p=2, dim=-1, keepdim=True)
    axis = axisangle / (theta + 1e-7)

    c = torch.cos(theta)
    s = torch.sin(theta)
    t = 1-c

    x = axis[:, 0:1] # [B, 1]
    y = axis[:, 1:2] # [B, 1]
    z = axis[:, 2:3] # [B, 1]

    row0 = torch.cat([t * x * x + c, t * x * y - s * z, t * z * x + s * y], dim=1) # [B, 3]
    row1 = torch.cat([t * x * y + s * z, t * y * y + c, t * y * z - s * x], dim=1) # [B, 3]
    row2 = torch.cat([t * z * x - s * y, t * y * z + s * x, t * z * z + c], dim=1) # [B, 3]

    rot = torch.stack([row0, row1, row2], dim=1) # [B, 3, 3]

    return rot