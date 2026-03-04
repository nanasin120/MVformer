import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

class DepthEncoder(nn.Module):
    def __init__(self):
        super(DepthEncoder, self).__init__()

        resnet = resnet18(weights=ResNet18_Weights.DEFAULT)

        self.conv1 = resnet.conv1 # 64, 1/2, 1/2
        self.bn1 = resnet.bn1 # 64, 1/2, 1/2
        self.relu = resnet.relu # 64, 1/2, 1/2
        self.maxpool = resnet.maxpool # 64, 1/4, 1/4
        self.layer1 = resnet.layer1 # 64, 1/4, 1/4
        self.layer2 = resnet.layer2 # 128, 1/8, 1/8
        self.layer3 = resnet.layer3 # 256, 1/16, 1/16
        self.layer4 = resnet.layer4 # 512, 1/32, 1/32

    def forward(self, x):
        # x : [B, 3, H, W]
        econv1 = self.conv1(x) # [B, 64, H/2, W/2]
        econv1 = self.bn1(econv1) # [B, 64, H/2, W/2]
        econv1 = self.relu(econv1) # [B, 64, H/2, W/2]

        econv2 = self.maxpool(econv1) # [B, 64, H/4, W/4] 
        econv2 = self.layer1(econv2) # [B, 64, H/4, W/4] 

        econv3 = self.layer2(econv2) # [B, 128, H/8, W/8] 

        econv4 = self.layer3(econv3) # [B, 256, H/16, W/16] 

        econv5 = self.layer4(econv4) # [B, 512, H/32, W/32] 

        return [econv1, econv2, econv3, econv4, econv5]

class DepthDecoder(nn.Module):
    def __init__(self, encoder_channel): # encoder_channel = [64, 64, 128, 256, 512]
        super(DepthDecoder, self).__init__()
        self.layers = nn.ModuleDict({
            'upconv5': nn.Conv2d(in_channels=encoder_channel[4], out_channels=256, kernel_size=3, stride=1, padding=1),
            'iconv5' : nn.Conv2d(in_channels=256 + encoder_channel[3], out_channels=256, kernel_size=3, stride=1, padding=1),

            'upconv4': nn.Conv2d(in_channels=256, out_channels=128, kernel_size=3, stride=1, padding=1),
            'iconv4' : nn.Conv2d(in_channels=128 + encoder_channel[2], out_channels=128, kernel_size=3, stride=1, padding=1),
            'disp4'  : nn.Conv2d(in_channels=128, out_channels=1, kernel_size=3, stride=1, padding=1),

            'upconv3': nn.Conv2d(in_channels=128, out_channels=64, kernel_size=3, stride=1, padding=1),
            'iconv3' : nn.Conv2d(in_channels=64 + encoder_channel[1], out_channels=64, kernel_size=3, stride=1, padding=1),
            'disp3'  : nn.Conv2d(in_channels=64, out_channels=1, kernel_size=3, stride=1, padding=1),

            'upconv2': nn.Conv2d(in_channels=64, out_channels=32, kernel_size=3, stride=1, padding=1),
            'iconv2' : nn.Conv2d(in_channels=32 + encoder_channel[0], out_channels=32, kernel_size=3, stride=1, padding=1),
            'disp2'  : nn.Conv2d(in_channels=32, out_channels=1, kernel_size=3, stride=1, padding=1),

            'upconv1': nn.Conv2d(in_channels=32, out_channels=16, kernel_size=3, stride=1, padding=1),
            'iconv1' : nn.Conv2d(in_channels=16, out_channels=16, kernel_size=3, stride=1, padding=1),
            'disp1'  : nn.Conv2d(in_channels=16, out_channels=1, kernel_size=3, stride=1, padding=1)
        })
        self.ELU = nn.ELU()
        self.Sigmoid = nn.Sigmoid()

    def forward(self, encoder_features):
        econv1, econv2, econv3, econv4, econv5 = encoder_features
        # econv1 : [B, 64, H/2, W/2]
        # econv2 : [B, 64, H/4, W/4] 
        # econv3 : [B, 128, H/8, W/8] 
        # econv4 : [B, 256, H/16, W/16] 
        # econv5 : [B, 512, H/32, W/32] 

        # --- Stage 5 ---
        upconv5 = self.layers['upconv5'](econv5)
        upconv5 = self.ELU(upconv5)
        upconv5 = F.interpolate(upconv5, scale_factor=2, mode='nearest')

        iconv5 = torch.cat([upconv5, econv4], dim=1)
        iconv5 = self.layers['iconv5'](iconv5)
        iconv5 = self.ELU(iconv5)

        # --- Stage 4 ---
        upconv4 = self.layers['upconv4'](iconv5)
        upconv4 = self.ELU(upconv4)
        upconv4 = F.interpolate(upconv4, scale_factor=2, mode='nearest')

        iconv4 = torch.cat([upconv4, econv3], dim=1)
        iconv4 = self.layers['iconv4'](iconv4)
        iconv4 = self.ELU(iconv4)

        disp4 = self.layers['disp4'](iconv4)
        disp4 = self.Sigmoid(disp4) # [B, 1, H/8, W/8]

        # --- Stage 3 ---
        upconv3 = self.layers['upconv3'](iconv4)
        upconv3 = self.ELU(upconv3)
        upconv3 = F.interpolate(upconv3, scale_factor=2, mode='nearest')

        iconv3 = torch.cat([upconv3, econv2], dim=1)
        iconv3 = self.layers['iconv3'](iconv3)
        iconv3 = self.ELU(iconv3)

        disp3 = self.layers['disp3'](iconv3)
        disp3 = self.Sigmoid(disp3) # [B, 1, H/4, W/4]

        # --- Stage 2 ---
        upconv2 = self.layers['upconv2'](iconv3)
        upconv2 = self.ELU(upconv2)
        upconv2 = F.interpolate(upconv2, scale_factor=2, mode='nearest')

        iconv2 = torch.cat([upconv2, econv1], dim=1)
        iconv2 = self.layers['iconv2'](iconv2)
        iconv2 = self.ELU(iconv2)

        disp2 = self.layers['disp2'](iconv2)
        disp2 = self.Sigmoid(disp2) # [B, 1, H/2, W/2]

        # --- Stage 1 ---
        upconv1 = self.layers['upconv1'](iconv2)
        upconv1 = self.ELU(upconv1)
        upconv1 = F.interpolate(upconv1, scale_factor=2, mode='nearest')

        iconv1 = self.layers['iconv1'](upconv1)
        iconv1 = self.ELU(iconv1)

        disp1 = self.layers['disp1'](iconv1)
        disp1 = self.Sigmoid(disp1) # [B, 1, H/1, W/1]

        # disp1 : [B, 1, H/1, W/1]
        # disp2 : [B, 1, H/2, W/2]
        # disp3 : [B, 1, H/4, W/4]
        # disp4 : [B, 1, H/8, W/8]

        return [disp1, disp2, disp3, disp4]
        
class depthNetwork(nn.Module):
    def __init__(self):
        super(depthNetwork, self).__init__()

        self.encoder = DepthEncoder()
        self.decoder = DepthDecoder([64, 64, 128, 256, 512])

    def forward(self, x):
        encoder_features = self.encoder(x)
        disparity = self.decoder(encoder_features)

        return disparity