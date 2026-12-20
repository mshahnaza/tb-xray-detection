from torch import nn


def build_model(
    name: str, pretrained: bool = True, num_classes: int = 2
) -> tuple[nn.Module, nn.Module]:
    from torchvision import models

    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        target_layer = model.layer4[-1]
    elif name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features, num_classes
        )
        target_layer = model.features[-1]
    else:
        raise ValueError(f"Unsupported model: {name}")
    return model, target_layer
