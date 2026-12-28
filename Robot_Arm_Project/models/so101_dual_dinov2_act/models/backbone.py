"""DINOv2 및 ResNet-18 기반 시각적 특징 추출 백본 모듈 (양안 카메라 ACT용)."""

from typing import Dict, List, Tuple
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from .position_encoding import build_position_encoding


def get_backbone_input_spec(backbone_name: str) -> Tuple[Tuple[int, int], int]:
    """백본 이름에 따른 권장 입력 해상도(H, W) 및 공간 stride(패치 크기) 반환."""
    name = (backbone_name or "").lower()
    if name in ("resnet18", "resnet18_frozen"):
        return (480, 640), 32
    return (210, 280), 14


class ResNet18Backbone(nn.Module):
    """ImageNet 사전학습 ResNet-18 layer4 특징 맵 추출 백본 (480x640 -> 15x20, 512-D)."""

    def __init__(self, name: str = "resnet18", train_backbone: bool = False):
        super().__init__()
        self.name = "resnet18"
        self.train_backbone = bool(train_backbone)
        self.is_trainable = self.train_backbone
        self.patch_size = 32
        self.num_channels = 512

        net = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4

        for p in self.parameters():
            p.requires_grad = self.train_backbone
        if not self.train_backbone:
            self._set_backbone_eval()

    def _set_backbone_eval(self):
        self.stem.eval()
        self.layer1.eval()
        self.layer2.eval()
        self.layer3.eval()
        self.layer4.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.train_backbone:
            self._set_backbone_eval()
        return self

    def forward(self, tensor: torch.Tensor) -> Dict[str, torch.Tensor]:
        _, _, h, w = tensor.shape
        assert h % self.patch_size == 0 and w % self.patch_size == 0, (
            f"입력 이미지 크기 ({h}x{w})는 ResNet-18 stride ({self.patch_size})의 배수여야 합니다."
        )
        if not self.is_trainable:
            with torch.no_grad():
                x = self.stem(tensor)
                x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
            return {"0": x}
        x = self.stem(tensor)
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return {"0": x}


class DINOv2Backbone(nn.Module):
    """DINOv2 ViT 패치 토큰을 2D Feature Map으로 변환하는 백본."""

    def __init__(self, name: str = "dinov2_vits14", train_backbone: bool = False, unfreeze_blocks: int = 0):
        super().__init__()
        self.name = name
        self.train_backbone = train_backbone
        self.unfreeze_blocks = int(max(0, unfreeze_blocks))
        self.is_trainable = bool(self.train_backbone or self.unfreeze_blocks > 0)
        self.patch_size = 14

        # PyTorch Hub를 통해 공식 사전학습 DINOv2 로드
        self.dinov2 = torch.hub.load("facebookresearch/dinov2", name)

        # 모델별 채널 수 파악 (vits14: 384, vitb14: 768, vitl14: 1024)
        self.num_channels = self.dinov2.embed_dim

        # 전체 고정 후 전체 해제(train_backbone) 또는 마지막 N개 블록만 부분 해제(unfreeze_blocks)
        for param in self.dinov2.parameters():
            param.requires_grad = False

        if self.train_backbone:
            for param in self.dinov2.parameters():
                param.requires_grad = True
        elif self.unfreeze_blocks > 0:
            n_blocks = len(self.dinov2.blocks)
            k = min(self.unfreeze_blocks, n_blocks)
            for block in self.dinov2.blocks[-k:]:
                for param in block.parameters():
                    param.requires_grad = True
            if hasattr(self.dinov2, "norm"):
                for param in self.dinov2.norm.parameters():
                    param.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.is_trainable:
            self.dinov2.eval()
        elif not self.train_backbone and self.unfreeze_blocks > 0:
            self.dinov2.eval()
            k = min(self.unfreeze_blocks, len(self.dinov2.blocks))
            for block in self.dinov2.blocks[-k:]:
                block.train(mode)
            if hasattr(self.dinov2, "norm"):
                self.dinov2.norm.train(mode)
        return self

    def forward(self, tensor: torch.Tensor):
        """
        tensor: (B, 3, H, W) -> H, W는 14의 배수여야 함
        return: dict {"0": (B, num_channels, H // 14, W // 14)}
        """
        B, C, H, W = tensor.shape
        assert H % self.patch_size == 0 and W % self.patch_size == 0, (
            f"입력 이미지 크기 ({H}x{W})는 DINOv2 패치 크기 ({self.patch_size})의 배수여야 합니다."
        )
        patch_h = H // self.patch_size
        patch_w = W // self.patch_size

        if not self.is_trainable:
            with torch.no_grad():
                features = self.dinov2.forward_features(tensor)
                patch_tokens = features["x_norm_patchtokens"]
        else:
            features = self.dinov2.forward_features(tensor)
            patch_tokens = features["x_norm_patchtokens"]

        # (B, patch_h * patch_w, embed_dim) -> (B, embed_dim, patch_h, patch_w)
        feature_map = patch_tokens.reshape(B, patch_h, patch_w, self.num_channels).permute(0, 3, 1, 2)
        return {"0": feature_map}


class Joiner(nn.Sequential):
    """백본 특징 맵과 2D 위치 임베딩을 결합하는 모듈."""

    def __init__(self, backbone: nn.Module, position_embedding: nn.Module):
        super().__init__(backbone, position_embedding)

    def forward(self, tensor: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        xs = self[0](tensor)
        out = []
        pos = []
        for name, x in xs.items():
            out.append(x)
            pos.append(self[1](x).to(x.dtype))
        return out, pos


def build_backbone(
    backbone_name: str = "dinov2_vits14",
    hidden_dim: int = 512,
    train_backbone: bool = False,
    unfreeze_blocks: int = 0,
) -> Joiner:
    """DINOv2 또는 ResNet-18 백본 및 2D 위치 임베딩 생성기."""
    position_embedding = build_position_encoding(hidden_dim)
    if (backbone_name or "").lower() in ("resnet18", "resnet18_frozen"):
        backbone = ResNet18Backbone(name=backbone_name, train_backbone=train_backbone)
    else:
        backbone = DINOv2Backbone(name=backbone_name, train_backbone=train_backbone, unfreeze_blocks=unfreeze_blocks)
    model = Joiner(backbone, position_embedding)
    model.num_channels = backbone.num_channels
    model.patch_size = backbone.patch_size
    return model
