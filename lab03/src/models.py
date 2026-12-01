from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class ConvBlock(nn.Module):
    """Two 3x3 convolutions followed by max pooling (32 -> 16 -> 8 -> 4)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return self.pool(x)


class SmallCNN(nn.Module):
    """Configurable CIFAR-10 CNN used as the scratch-trained baseline."""

    def __init__(
        self,
        widths: tuple[int, ...] = (64, 128, 256),
        num_classes: int = 10,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        in_channels = 3
        for width in widths:
            blocks.append(ConvBlock(in_channels, width))
            in_channels = width
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(widths[-1], num_classes),
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_resnet18_cifar(
    num_classes: int = 10, pretrained: bool = True
) -> nn.Module:
    """ResNet18 adapted to 32x32 CIFAR images.

    The standard 7x7 stride-2 stem plus max pooling would reduce a 32x32 image
    to a 1x1 feature map before the final block. That is poor for both
    fine-tuning and Grad-CAM. The CIFAR adaptation uses a 3x3 stride-1 stem and
    removes the max pooling, so layer4 still has a 4x4 feature map.
    """

    if pretrained:
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    else:
        model = resnet18(weights=None, num_classes=num_classes)

    model.conv1 = nn.Conv2d(
        3, 64, kernel_size=3, stride=1, padding=1, bias=False
    )
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    nn.init.kaiming_normal_(
        model.conv1.weight, mode="fan_out", nonlinearity="relu"
    )
    nn.init.normal_(model.fc.weight, mean=0.0, std=0.01)
    nn.init.zeros_(model.fc.bias)
    return model


def build_model(model_cfg: dict[str, Any], pretrained: bool | None = None) -> nn.Module:
    name = str(model_cfg.get("name", "small_cnn")).lower()
    num_classes = int(model_cfg.get("num_classes", 10))

    if name in {"small_cnn", "cnn", "baseline_cnn"}:
        widths = tuple(int(w) for w in model_cfg.get("widths", [64, 128, 256]))
        return SmallCNN(
            widths=widths,
            num_classes=num_classes,
            dropout=float(model_cfg.get("dropout", 0.5)),
        )

    if name == "resnet18":
        use_pretrained = (
            bool(model_cfg.get("pretrained", True))
            if pretrained is None
            else pretrained
        )
        return build_resnet18_cifar(
            num_classes=num_classes, pretrained=use_pretrained
        )

    raise ValueError(f"Unsupported model: {name}")


def get_gradcam_target_layer(model: nn.Module) -> nn.Module:
    if isinstance(model, SmallCNN):
        return model.features[-1].conv2
    if hasattr(model, "layer4"):
        return model.layer4[-1].conv2
    raise ValueError(f"No Grad-CAM target layer configured for {type(model).__name__}")
