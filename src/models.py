"""Model definitions and checkpoint loading for BasicCNN and ResNet18."""

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from src.metadata import NUM_CLASSES


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, pool=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class BasicCNN(nn.Module):
    """4-stage CNN baseline trained from scratch on 224x224 galaxy cutouts."""

    def __init__(self, num_classes=NUM_CLASSES, dropout=0.4):
        super().__init__()
        self.stage1 = ConvBlock(3, 32)
        self.stage2 = ConvBlock(32, 64)
        self.stage3 = ConvBlock(64, 128)
        self.stage4 = ConvBlock(128, 256)
        self.target_layer = self.stage4.block[0]  # 14x14 feature map for Grad-CAM
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x)
        return self.classifier(x)


def build_resnet18(num_classes=NUM_CLASSES, pretrained=True, dropout=0.3):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_model(model_name, num_classes=NUM_CLASSES, pretrained=True):
    name = model_name.lower()
    if name == "cnn":
        return BasicCNN(num_classes=num_classes)
    if name == "resnet18":
        return build_resnet18(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unknown model '{model_name}', expected 'cnn' or 'resnet18'.")


def get_gradcam_target_layer(model, model_name):
    name = model_name.lower()
    if name == "cnn":
        return model.target_layer
    if name == "resnet18":
        return model.layer4[-1].conv2
    raise ValueError(f"Unknown model '{model_name}'.")


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_trained_model(model_name, checkpoint_path, device=None):
    if device is None:
        device = get_device()
    model = build_model(model_name, num_classes=NUM_CLASSES, pretrained=False)
    ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, ckpt if isinstance(ckpt, dict) else {}
