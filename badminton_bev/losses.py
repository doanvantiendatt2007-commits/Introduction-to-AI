from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_argmax_2d(logits: torch.Tensor) -> torch.Tensor:
\
\
\
\

    b, c, h, w = logits.shape
    probs = F.softmax(logits.reshape(b, c, -1), dim=-1).reshape(b, c, h, w)

    xs = torch.arange(w, device=logits.device, dtype=logits.dtype)
    ys = torch.arange(h, device=logits.device, dtype=logits.dtype)

    exp_x = (probs.sum(dim=2) * xs.view(1, 1, w)).sum(dim=-1)
    exp_y = (probs.sum(dim=3) * ys.view(1, 1, h)).sum(dim=-1)
    return torch.stack([exp_x, exp_y], dim=-1)


class BEVHeatmapLoss(nn.Module):
\
\
\
\
\
\


    def __init__(
        self,
        alpha: float = 2.0,
        beta: float = 4.0,
        coord_weight: float = 0.05,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.coord_weight = coord_weight

    def forward(
        self,
        logits: torch.Tensor,
        target_hm: torch.Tensor,
        target_xy_px: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:

        logits_f = logits.float()
        target_f = target_hm.float()
        weights_f = sample_weights.float()

        pred = torch.sigmoid(logits_f).clamp(1e-6, 1.0 - 1e-6)


        peak_val = target_f.amax(dim=(2, 3), keepdim=True)
        pos_mask = ((target_f >= peak_val - 1e-4) & (peak_val > 0.5)).float()
        neg_mask = 1.0 - pos_mask
        neg_weights = torch.pow(1.0 - target_f, self.beta)

        pos_loss = -torch.log(pred) * torch.pow(1.0 - pred, self.alpha) * pos_mask
        neg_loss = (
            -torch.log(1.0 - pred)
            * torch.pow(pred, self.alpha)
            * neg_weights
            * neg_mask
        )


        num_pos = pos_mask.sum(dim=(2, 3)).clamp(min=1.0)
        per_channel_focal = (pos_loss + neg_loss).sum(dim=(2, 3)) / num_pos
        valid_sum = weights_f.sum().clamp(min=1.0)
        focal_loss = (per_channel_focal * weights_f).sum() / valid_sum


        pred_xy = soft_argmax_2d(logits_f)
        coord_err = F.smooth_l1_loss(pred_xy, target_xy_px.float(), reduction="none").sum(dim=-1)
        coord_loss = (coord_err * weights_f).sum() / valid_sum

        total = focal_loss + self.coord_weight * coord_loss
        return total, {
            "total": float(total.detach().item()),
            "focal": float(focal_loss.detach().item()),
            "coord": float(coord_loss.detach().item()),
        }
