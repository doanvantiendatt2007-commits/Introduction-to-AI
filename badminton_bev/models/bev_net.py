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


def append_coord_channels(x: torch.Tensor) -> torch.Tensor:
    b, _, h, w = x.shape
    ys = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype)
    xs = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([xx, yy], dim=0).unsqueeze(0).expand(b, -1, -1, -1)
    return torch.cat([x, coords], dim=1)


def build_2d_sincos_pos_embed(h: int, w: int, dim: int) -> torch.Tensor:
    assert dim % 4 == 0
    quarter = dim // 4
    omega = torch.arange(quarter, dtype=torch.float32) / quarter
    omega = 1.0 / (10000.0 ** omega)

    ys = torch.linspace(-1.0, 1.0, h, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, w, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    out_y = torch.einsum("m,d->md", yy.reshape(-1), omega)
    out_x = torch.einsum("m,d->md", xx.reshape(-1), omega)
    pos = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=1)
    return pos.unsqueeze(0)


class CrossAttentionBEVBridge(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        in_h: int = 8,
        in_w: int = 8,
        bev_h: int = 10,
        bev_w: int = 5,
        num_heads: int = 4,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.register_buffer("bev_pos", build_2d_sincos_pos_embed(bev_h, bev_w, dim))
        self.register_buffer("img_pos", build_2d_sincos_pos_embed(in_h, in_w, dim))

        self.bev_queries = nn.Parameter(torch.zeros(1, bev_h * bev_w, dim))
        self.base_proj = SpatialMLPBridge(
            in_h=in_h, in_w=in_w, bev_h=bev_h, bev_w=bev_w, hidden_dim=128, dropout=dropout
        )

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )
        self.attn_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        base_bev = self.base_proj(x).reshape(b, c, self.bev_h * self.bev_w).transpose(1, 2)

        q = self.norm_q(base_bev + self.bev_queries + self.bev_pos)
        kv_in = x.reshape(b, c, h * w).transpose(1, 2)
        k = self.norm_kv(kv_in + self.img_pos)
        v = self.norm_kv(kv_in)

        attn_out, _ = self.attn(q, k, v, need_weights=False)
        out = base_bev + self.attn_scale * attn_out
        out = out + self.attn_scale * self.ffn(self.norm_ffn(out))
        return out.transpose(1, 2).reshape(b, c, self.bev_h, self.bev_w)


class BadmintonBEVNetV3(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        bridge_channels: int = 256,
        use_coordconv: bool = True,
        use_cross_attn: bool = True,
        num_heads: int = 4,
        num_attn_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.use_coordconv = use_coordconv
        self.use_cross_attn = use_cross_attn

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

        in_reduce = 512 + (2 if use_coordconv else 0)
        self.reduce = nn.Sequential(
            nn.Conv2d(in_reduce, bridge_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(bridge_channels),
            nn.ReLU(inplace=True),
        )

        if use_cross_attn:
            self.bridge = CrossAttentionBEVBridge(
                dim=bridge_channels,
                in_h=8,
                in_w=8,
                bev_h=10,
                bev_w=5,
                num_heads=num_heads,
                num_layers=num_attn_layers,
                dropout=dropout,
            )
        else:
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
        if self.use_coordconv:
            feat = append_coord_channels(feat)
        feat = self.reduce(feat)
        bev_feat = self.bridge(feat)
        dec = self.decoder(bev_feat)
        return self.head(dec)
