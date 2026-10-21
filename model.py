"""Model factory with transfer learning helpers."""
import torch.nn as nn
from torchvision import models


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    name = name.lower()
    if name == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        m = models.efficientnet_b0(weights=w)
        m.classifier = nn.Sequential(nn.Dropout(0.3),
                                     nn.Linear(m.classifier[1].in_features, num_classes))
    elif name == "resnet50":
        w = models.ResNet50_Weights.DEFAULT if pretrained else None
        m = models.resnet50(weights=w)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, num_classes))
    elif name == "mobilenet_v3_large":
        w = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        m = models.mobilenet_v3_large(weights=w)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    else:
        raise ValueError(f"Unknown model '{name}'. Use efficientnet_b0, resnet50 or mobilenet_v3_large.")
    return m


def _head(model: nn.Module) -> nn.Module:
    return model.fc if hasattr(model, "fc") else model.classifier


def freeze_backbone(model: nn.Module) -> None:
    """Train only the classification head."""
    for p in model.parameters():
        p.requires_grad = False
    for p in _head(model).parameters():
        p.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = True
