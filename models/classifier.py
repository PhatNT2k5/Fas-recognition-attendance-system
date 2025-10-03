import torch
import torch.nn as nn
import torch.nn.functional as F

from models.resnet18_improved import ResNet18WithHybridAttention
from models.fusion import GatedFeatureFusion
from models.arcface import ArcMarginProduct

class FRModel(nn.Module):
    def __init__(self, num_classes: int, feat_dim_backbone: int = 512, feat_dim_fused: int = 256,
                 pretrained: bool = True, reject_threshold: float = 0.35):
        super().__init__()
        self.rgb_backbone = ResNet18WithHybridAttention(out_dim=feat_dim_backbone, pretrained=pretrained)
        self.dep_backbone = ResNet18WithHybridAttention(out_dim=feat_dim_backbone, pretrained=pretrained)
        self.fusion = GatedFeatureFusion(in_dim=feat_dim_backbone, hid=feat_dim_fused, out_dim=feat_dim_fused)
        self.head = ArcMarginProduct(in_features=feat_dim_fused, out_features=num_classes, s=30.0, m=0.5)
        self.reject_threshold = reject_threshold  # cosine threshold for open-set

    def extract(self, rgb: torch.Tensor, dep: torch.Tensor) -> torch.Tensor:
        f_rgb = self.rgb_backbone(rgb)
        f_dep = self.dep_backbone(dep)
        return self.fusion(f_rgb, f_dep)  # [B, feat_dim_fused]

    def forward(self, rgb: torch.Tensor, dep: torch.Tensor, labels: torch.Tensor = None):
        feats = self.extract(rgb, dep)
        if labels is None:
            # inference: cosine logits (no margin), scale to match CE
            logits = self.head.infer_logits(feats) * 30.0
        else:
            logits = self.head(feats, labels)
        return logits

    @torch.no_grad()
    def predict(self, rgb, dep):
        # returns (pred_idx, confidence, reject_bool)
        logits = self.forward(rgb, dep, labels=None)
        cos = torch.clamp(logits / 30.0, -1, 1)  # back to cosine
        conf, pred = cos.max(dim=1)
        reject = (conf < self.reject_threshold)
        return pred, conf, reject