"""Frozen ImageNet backbone returning intermediate feature maps (no torchvision feature_extraction magic,
so every step is visible)."""
import torch
import torch.nn as nn
import torchvision.models as tvm

_WEIGHTS = {
    "wide_resnet50_2": "Wide_ResNet50_2_Weights",
    "resnet18": "ResNet18_Weights",
    "resnet50": "ResNet50_Weights",
}


class FeatureExtractor(nn.Module):
    def __init__(self, name="wide_resnet50_2", layers=("layer2", "layer3"), pretrained=True):
        super().__init__()
        weights = getattr(tvm, _WEIGHTS[name]).IMAGENET1K_V1 if pretrained else None
        net = getattr(tvm, name)(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3 = net.layer1, net.layer2, net.layer3
        self.layers = list(layers)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):
        out = {}
        x = self.stem(x)
        for name in ("layer1", "layer2", "layer3"):
            x = getattr(self, name)(x)
            if name in self.layers:
                out[name] = x
            if name == self.layers[-1]:
                break
        return out

    def train(self, mode=True):  # backbone always stays in eval mode (frozen BN statistics)
        return super().train(False)
