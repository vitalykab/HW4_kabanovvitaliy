"""ResNet-18 U-Net for binary segmentation. The output contains foreground logits."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


def conv_bn_relu(in_channels, out_channels, kernel_size=3):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class Encoder(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, image):
        stem = self.stem(image)  # 64 channels, stride 2
        level1 = self.layer1(self.pool(stem))  # 64 channels, stride 4
        level2 = self.layer2(level1)  # 128 channels, stride 8
        level3 = self.layer3(level2)  # 256 channels, stride 16
        level4 = self.layer4(level3)  # 512 channels, stride 32
        return stem, level1, level2, level3, level4


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.project = conv_bn_relu(in_channels, out_channels, kernel_size=1)
        self.mix = nn.Sequential(
            conv_bn_relu(out_channels + skip_channels, out_channels),
            conv_bn_relu(out_channels, out_channels),
        )

    def forward(self, feature, skip):
        feature = self.project(feature)
        feature = F.interpolate(
            feature, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.mix(torch.cat([feature, skip], dim=1))


class BirdUNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.encoder = Encoder(pretrained)
        self.up3 = DecoderBlock(512, 256, 128)
        self.up2 = DecoderBlock(128, 128, 64)
        self.up1 = DecoderBlock(64, 64, 32)
        self.up0 = DecoderBlock(32, 64, 24)
        self.head = nn.Conv2d(24, 1, kernel_size=1)

    def forward(self, image):
        stem, level1, level2, level3, level4 = self.encoder(image)
        feature = self.up3(level4, level3)
        feature = self.up2(feature, level2)
        feature = self.up1(feature, level1)
        feature = self.up0(feature, stem)
        return F.interpolate(
            self.head(feature),
            size=image.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )


def create_model(pretrained=False):
    return BirdUNet(pretrained=pretrained)
