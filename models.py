from typing import Literal

import torch
import torch.nn as nn
from torchvision import models


class CNNClassifier(nn.Module):
    """
    Simple CNN inspired by the paper’s CNN diagram:
    - 4 convolutional blocks with pooling
    - 2 fully-connected layers
    - Sigmoid output for binary classification
    """

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 75 -> 37

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 37 -> 18

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 18 -> 9

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 9 -> 4
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 1),  # binary logit
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x.squeeze(1)  # (B,)


class VGG16Classifier(nn.Module):
    """
    VGG16-based feature extractor + small binary classifier head.
    Uses ImageNet-pretrained weights by default.
    """

    def __init__(self, freeze_features: bool = True) -> None:
        super().__init__()

        try:
            vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        except Exception:
            vgg = models.vgg16(pretrained=True)

        self.features = vgg.features
        if freeze_features:
            for p in self.features.parameters():
                p.requires_grad = False

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x.squeeze(1)


class ResNet50Classifier(nn.Module):
    """
    ResNet50 transfer-learning model with binary classifier head.
    """

    def __init__(self, freeze_backbone: bool = True) -> None:
        super().__init__()

        try:
            backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        except Exception:
            backbone = models.resnet50(pretrained=True)

        if freeze_backbone:
            for p in backbone.parameters():
                p.requires_grad = False

        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, 1)
        self.model = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.model(x)
        return x.squeeze(1)


def build_model(name: Literal["cnn", "vgg16", "resnet50"]) -> nn.Module:
    name = name.lower()
    if name == "cnn":
        return CNNClassifier()
    if name == "vgg16":
        return VGG16Classifier()
    if name == "resnet50":
        return ResNet50Classifier()
    raise ValueError(f"Unknown model name: {name}")
