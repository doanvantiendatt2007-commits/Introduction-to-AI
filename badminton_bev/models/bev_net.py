\
\
\
\
\
\


import torch
import torch.nn as nn
import torchvision.models as models


class SpatialMLPBridge(nn.Module):


    def __init__(
        self,
        in_h: int = 8,
        in_w: int = 8,
        bev_h: int = 10,
        bev_w: int = 5,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.mlp = nn.Sequential(
            nn.Linear(in_h * in_w, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, bev_h * bev_w),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        b, c, h, w = x.shape
        flat = x.reshape(b, c, h * w)
        projected = self.mlp(flat)
        return projected.reshape(b, c, self.bev_h, self.bev_w)


class UpBlock(nn.Module):


    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BadmintonBEVNetV1(nn.Module):


    def __init__(
        self,
        pretrained: bool = True,
        bridge_channels: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)


        self.encoder = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )

        self.reduce = nn.Sequential(
            nn.Conv2d(512, bridge_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(bridge_channels),
            nn.ReLU(inplace=True),
        )


        self.bridge = SpatialMLPBridge(
            in_h=8, in_w=8, bev_h=10, bev_w=5, hidden_dim=128, dropout=dropout
        )


        self.decoder = nn.Sequential(
            UpBlock(bridge_channels, 128),
            UpBlock(128, 64),
            UpBlock(64, 32),
            UpBlock(32, 32),
        )

        self.head = nn.Conv2d(32, 2, kernel_size=1)

        nn.init.constant_(self.head.bias, -2.19)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        feat = self.reduce(feat)
        bev_feat = self.bridge(feat)
        dec = self.decoder(bev_feat)
        logits = self.head(dec)
        return logits


class BadmintonBEVNetV2(nn.Module):
\
\
\
\
\
\
\
\
\


    def __init__(
        self,
        pretrained: bool = True,
        bridge_channels: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)

        self.encoder = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )


        self.temporal_fuse = nn.Sequential(
            nn.Conv2d(512 * 3, bridge_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(bridge_channels),
            nn.ReLU(inplace=True),
        )


        self.bridge = SpatialMLPBridge(
            in_h=8, in_w=8, bev_h=10, bev_w=5, hidden_dim=128, dropout=dropout
        )
        self.decoder = nn.Sequential(
            UpBlock(bridge_channels, 128),
            UpBlock(128, 64),
            UpBlock(64, 32),
            UpBlock(32, 32),
        )
        self.head = nn.Conv2d(32, 2, kernel_size=1)
        nn.init.constant_(self.head.bias, -2.19)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:

        b, t, c, h, w = x_seq.shape
        feat = self.encoder(x_seq.reshape(b * t, c, h, w))
        _, fc, fh, fw = feat.shape
        feat_cat = feat.reshape(b, t * fc, fh, fw)
        fused = self.temporal_fuse(feat_cat)
        bev_feat = self.bridge(fused)
        dec = self.decoder(bev_feat)
        return self.head(dec)
