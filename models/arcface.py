
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class ArcMarginProduct(nn.Module):
    """
    Additive Angular Margin (ArcFace) head.
    Args:
        in_features: feature dimension from backbone/fusion
        out_features: number of identities
        s: feature scale
        m: angular margin (radians)
        easy_margin: use easy-margin trick
    """
    def __init__(self, in_features, out_features, s: float = 30.0, m: float = 0.50, easy_margin: bool = False):
        super().__init__()
        self.in_features = in_features      # Kích thước của vector đặc trưng đầu vào (từ GatedFeatureFusion)
        self.out_features = out_features    # Số lớp (identities) trong bài toán nhận diện khuôn mặt (số người trong dataset)
        self.s = s                          # Hệ số scale để phóng to logits, giúp gradient ổn định khi dùng với cross-entropy loss
        self.m = m                          # Margin góc (radians), thêm vào góc cosine để tăng khoảng cách giữa các lớp    
        self.easy_margin = easy_margin

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # L2-normalize features and weights
        emb = F.normalize(embeddings, dim=1)
        W = F.normalize(self.weight, dim=1)

        # Cosine similarity
        cosine = F.linear(emb, W)  # [B, C]
        sine = torch.sqrt(torch.clamp(1.0 - cosine**2, min=0.0))
        phi = cosine * self.cos_m - sine * self.sin_m

        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = F.one_hot(labels, num_classes=cosine.size(1)).to(cosine.dtype)
        # Combine margin for target classes
        logits = one_hot * phi + (1.0 - one_hot) * cosine
        logits *= self.s
        return logits
    
    
    def infer_logits(self, embeddings: torch.Tensor) -> torch.Tensor:
        emb = F.normalize(embeddings, dim=1)
        W = F.normalize(self.weight, dim=1)
        return F.linear(emb, W)  # cosine logits in [-1, 1]
