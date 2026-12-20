import torch
from torch import nn
from torchvision import models

# ResNet-50 from TorchXRayVision, trained on 512x512 chest X-rays from the PadChest,
# NIH, RSNA, SIIM and VinDr datasets.
CHEST_WEIGHTS_URL = (
    "https://github.com/mlmed/torchxrayvision/releases/download/v1/"
    "pc-nih-rsna-siim-vin-resnet50-test512-e400-state.pt"
)


class ChestResNet50(nn.Module):
    def __init__(self, pretrained: bool, num_classes: int) -> None:
        super().__init__()
        self.network = models.resnet50(num_classes=18)
        self.network.conv1 = nn.Conv2d(
            1, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        if pretrained:
            self.network.load_state_dict(
                torch.hub.load_state_dict_from_url(
                    CHEST_WEIGHTS_URL, map_location="cpu", weights_only=True
                )
            )
        self.network.fc = nn.Linear(self.network.fc.in_features, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # The weights expect one channel between -1024 and 1024. The loader gives three
        # equal gray channels with ImageNet normalization, so it is undone here.
        gray = images[:, :1] * 0.229 + 0.485
        return self.network(gray * 2048 - 1024)


class AverageModel(nn.Module):
    """Averages the TB probabilities of its members."""

    def __init__(self, members: list[nn.Module]) -> None:
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        probabilities = [member(images).softmax(dim=1) for member in self.members]
        # A softmax of the logarithm returns the average itself.
        return torch.stack(probabilities).mean(dim=0).clamp_min(1e-12).log()


def build_model(
    name: str, pretrained: bool = True, num_classes: int = 2
) -> tuple[nn.Module, nn.Module]:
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
    elif name == "chest_resnet50":
        model = ChestResNet50(pretrained, num_classes)
        target_layer = model.network.layer4[-1]
    else:
        raise ValueError(f"Unsupported model: {name}")
    return model, target_layer
