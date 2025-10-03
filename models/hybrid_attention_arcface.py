"""
Hybrid Attention Model với ArcFace Loss for Face Recognition
Extended từ HybridAttentionFaceRecognitionModel để sử dụng ArcFace
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.hybrid_attention_model import (
    ResNet18WithHybridAttention, 
    GatedFeatureFusion,
    HybridAttentionFaceRecognitionModel
)
from models.arcface import ArcMarginProduct


class HybridAttentionArcFaceModel(nn.Module):
    """
    Model chính kết hợp RGB + Depth với Hybrid Attention + ArcFace Loss
    """
    def __init__(self, num_classes, feature_dim=512, arcface_s=30.0, arcface_m=0.50):
        super(HybridAttentionArcFaceModel, self).__init__()
        
        # Dual ResNet18 backbones với Hybrid Attention
        self.rgb_backbone = ResNet18WithHybridAttention(num_classes=feature_dim, pretrained=True, input_channels=3)
        self.depth_backbone = ResNet18WithHybridAttention(num_classes=feature_dim, pretrained=True, input_channels=1)
        
        # Feature fusion
        self.fusion = GatedFeatureFusion(feature_dim, feature_dim, feature_dim)
        
        # Feature projection layer (ArcFace requires normalized features)
        self.feature_projection = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(feature_dim // 2, feature_dim // 2)
        )
        
        # ArcFace head
        self.arcface = ArcMarginProduct(
            in_features=feature_dim // 2,
            out_features=num_classes,
            s=arcface_s,
            m=arcface_m
        )
        
        self.num_classes = num_classes
        self.feature_dim = feature_dim // 2  # Final feature dimension
        
        print(f" ArcFace Model initialized:")
        print(f"    Classes: {num_classes}")
        print(f"    Feature dim: {self.feature_dim}")
        print(f"    ArcFace s: {arcface_s}, m: {arcface_m}")
        
    def extract_features(self, rgb, depth):
        """Extract fused features from RGB and Depth inputs"""
        # Extract features from both modalities  
        rgb_feat = self.rgb_backbone(rgb)
        depth_feat = self.depth_backbone(depth)
        
        # Fuse features
        fused_feat = self.fusion(rgb_feat, depth_feat)
        
        # Project to final feature space
        features = self.feature_projection(fused_feat)
        
        return features
    
    def forward(self, rgb, depth, labels=None):
        """
        Forward pass
        - Training: labels required for ArcFace margin
        - Inference: labels=None, returns normalized features
        """
        features = self.extract_features(rgb, depth)
        
        if labels is not None:
            # Training mode: apply ArcFace margin
            logits = self.arcface(features, labels)
            return logits
        else:
            # Inference mode: return cosine similarities
            logits = self.arcface.infer_logits(features)
            # Scale to match CrossEntropy range for compatibility
            logits = logits * self.arcface.s
            return logits
    
    def get_embeddings(self, rgb, depth):
        """Get L2-normalized feature embeddings for analysis"""
        features = self.extract_features(rgb, depth)
        embeddings = F.normalize(features, dim=1)
        return embeddings


# Conversion utility để load weights từ model cũ
def load_weights_from_standard_model(arcface_model, standard_checkpoint_path):
    """
    Load weights từ HybridAttentionFaceRecognitionModel vào ArcFace model
    Chỉ load backbone và fusion weights, bỏ qua classifier
    """
    print(f" Loading backbone weights from {standard_checkpoint_path}")
    
    # Load standard model checkpoint
    checkpoint = torch.load(standard_checkpoint_path, map_location='cpu', weights_only=False)
    standard_state_dict = checkpoint['model_state_dict']
    
    # Get ArcFace model state dict
    arcface_state_dict = arcface_model.state_dict()
    
    # Map compatible weights
    compatible_weights = {}
    skipped_keys = []
    
    for key in standard_state_dict:
        if key in arcface_state_dict:
            # Direct mapping for backbone and fusion
            if key.startswith(('rgb_backbone.', 'depth_backbone.', 'fusion.')):
                compatible_weights[key] = standard_state_dict[key]
            # Map classifier first layers to feature_projection
            elif key.startswith('classifier.0.'):  # First Linear layer
                new_key = key.replace('classifier.0.', 'feature_projection.0.')
                if new_key in arcface_state_dict:
                    compatible_weights[new_key] = standard_state_dict[key]
            elif key.startswith('classifier.3.'):  # Fourth Linear layer (after ReLU, Dropout)
                new_key = key.replace('classifier.3.', 'feature_projection.3.')
                if new_key in arcface_state_dict:
                    compatible_weights[new_key] = standard_state_dict[key]
            else:
                skipped_keys.append(key)
        else:
            skipped_keys.append(key)
    
    # Load compatible weights
    arcface_model.load_state_dict(compatible_weights, strict=False)
    
    print(f" Loaded {len(compatible_weights)} compatible weight tensors")
    print(f" Skipped {len(skipped_keys)} incompatible keys: {skipped_keys[:5]}...")
    print(f" ArcFace head will be trained from scratch")
    
    return arcface_model