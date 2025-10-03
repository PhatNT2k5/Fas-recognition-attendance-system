"""
Hybrid Attention Mechanisms for ResNet18
Implementing Channel-Domain (CD) and Spatial-Domain (SD) Attention
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    """
    Channel-Domain Attention Mechanism (CD)
    Gán trọng số khác nhau cho từng kênh trong feature map
    """
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        
        # Global Average Pooling và Max Pooling
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # Shared MLP
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # Global pooling
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        
        # Attention weights
        attention = self.sigmoid(avg_out + max_out)
        
        # Apply attention
        out = x * attention
        return out

class SpatialAttention(nn.Module):
    """
    Spatial-Domain Attention Mechanism (SD)  
    Tập trung vào tầm quan trọng của các vị trí không gian khác nhau
    """
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # Channel-wise pooling
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        
        # Concatenate
        combined = torch.cat([avg_out, max_out], dim=1)
        
        # Spatial attention map
        attention = self.sigmoid(self.conv(combined))
        
        # Apply attention
        out = x * attention
        return out

class HybridAttentionBlock(nn.Module):
    """
    Hybrid Attention Block kết hợp CD và SD theo thứ tự nối tiếp
    """
    def __init__(self, in_channels, reduction=16):
        super(HybridAttentionBlock, self).__init__()
        
        # Channel Attention trước, Spatial Attention sau
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention()
        
    def forward(self, x):
        # Apply channel attention first
        x = self.channel_attention(x)
        
        # Then apply spatial attention
        x = self.spatial_attention(x)
        
        return x

class AttentionBasicBlock(nn.Module):
    """
    ResNet Basic Block với Hybrid Attention Mechanism được nhúng vào
    """
    expansion = 1
    
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(AttentionBasicBlock, self).__init__()
        
        # Standard conv layers
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, 
                              padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1,
                              padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        
        # Hybrid Attention Mechanism
        self.attention = HybridAttentionBlock(planes)
        
        self.downsample = downsample
        self.stride = stride
        
    def forward(self, x):
        residual = x
        
        # First conv
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        # Second conv
        out = self.conv2(out)
        out = self.bn2(out)
        
        # Apply Hybrid Attention
        out = self.attention(out)
        
        # Residual connection
        if self.downsample is not None:
            residual = self.downsample(x)
            
        out += residual
        out = self.relu(out)
        
        return out

class ResNet18WithHybridAttention(nn.Module):
    """
    ResNet18 cải tiến với Hybrid Attention Mechanism
    """
    def __init__(self, num_classes=1000, pretrained=False, input_channels=3):
        super(ResNet18WithHybridAttention, self).__init__()
        
        self.inplanes = 64
        
        # Initial layers - handle different input channels
        if input_channels == 3:
            self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        else:
            # For depth (1 channel) or other inputs
            self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # ResNet layers với Attention
        self.layer1 = self._make_layer(AttentionBasicBlock, 64, 2)
        self.layer2 = self._make_layer(AttentionBasicBlock, 128, 2, stride=2)
        self.layer3 = self._make_layer(AttentionBasicBlock, 256, 2, stride=2)
        self.layer4 = self._make_layer(AttentionBasicBlock, 512, 2, stride=2)
        
        # Final layers
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        
        # Initialize weights
        self._initialize_weights()
        
        # Load pretrained weights if requested
        if pretrained:
            self._load_pretrained_weights()
    
    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                         kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def _load_pretrained_weights(self):
        """Load pretrained ResNet18 weights, skipping attention modules"""
        try:
            import torchvision.models as models
            pretrained_dict = models.resnet18(pretrained=True).state_dict()
            model_dict = self.state_dict()
            
            # Filter out attention-related parameters
            pretrained_dict = {k: v for k, v in pretrained_dict.items() 
                             if k in model_dict and 'attention' not in k}
            
            model_dict.update(pretrained_dict)
            self.load_state_dict(model_dict)
            print(" Loaded pretrained ResNet18 weights (excluding attention modules)")
        except Exception as e:
            print(f" Could not load pretrained weights: {e}")
    
    def forward(self, x):
        # Initial processing
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # ResNet layers với Hybrid Attention
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # Global pooling và classification
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x

class GatedFeatureFusion(nn.Module):
    """
    Gated Feature Fusion cho việc kết hợp RGB và Depth features
    """
    def __init__(self, rgb_dim, depth_dim, output_dim):
        super(GatedFeatureFusion, self).__init__()
        
        # Transform features to same dimension
        self.rgb_transform = nn.Linear(rgb_dim, output_dim)
        self.depth_transform = nn.Linear(depth_dim, output_dim)
        
        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.ReLU(inplace=True),
            nn.Linear(output_dim, output_dim),
            nn.Sigmoid()
        )
        
        # Final fusion
        self.fusion = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )
    
    def forward(self, rgb_feat, depth_feat):
        # Transform to same dimension
        rgb_feat = self.rgb_transform(rgb_feat)
        depth_feat = self.depth_transform(depth_feat)
        
        # Concatenate for gating
        combined = torch.cat([rgb_feat, depth_feat], dim=1)
        
        # Compute gate weights
        gate_weights = self.gate(combined)
        
        # Apply gating
        gated_rgb = rgb_feat * gate_weights
        gated_depth = depth_feat * (1 - gate_weights)
        
        # Final fusion
        fused = self.fusion(torch.cat([gated_rgb, gated_depth], dim=1))
        
        return fused

class HybridAttentionFaceRecognitionModel(nn.Module):
    """
    Model chính kết hợp RGB + Depth với Hybrid Attention
    """
    def __init__(self, num_classes, feature_dim=512):
        super(HybridAttentionFaceRecognitionModel, self).__init__()
        
        # Dual ResNet18 backbones với Hybrid Attention
        self.rgb_backbone = ResNet18WithHybridAttention(num_classes=feature_dim, pretrained=True, input_channels=3)    # RGB: 3 channels
        self.depth_backbone = ResNet18WithHybridAttention(num_classes=feature_dim, pretrained=True, input_channels=1)  # Depth: 1 channel
        
        # Feature fusion
        self.fusion = GatedFeatureFusion(feature_dim, feature_dim, feature_dim)
        
        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(feature_dim // 2, num_classes)
        )
        
        self.num_classes = num_classes
        
    def extract_features(self, rgb, depth):
        """Extract fused features from RGB and Depth inputs"""
        # Extract features from both modalities
        rgb_feat = self.rgb_backbone(rgb)
        depth_feat = self.depth_backbone(depth)
        
        # Fuse features
        fused_feat = self.fusion(rgb_feat, depth_feat)
        
        return fused_feat
    
    def forward(self, rgb, depth):
        """Forward pass for training"""
        features = self.extract_features(rgb, depth)
        logits = self.classifier(features)
        return logits
    
    @torch.no_grad()
    def predict(self, rgb, depth, confidence_threshold=0.5):
        """Inference với confidence thresholding"""
        self.eval()
        
        logits = self.forward(rgb, depth)
        probs = F.softmax(logits, dim=1)
        
        confidence, predictions = torch.max(probs, dim=1)
        
        # Rejection based on confidence
        reject = confidence < confidence_threshold
        
        return predictions, confidence, reject

# Test function
def test_hybrid_attention_model():
    """Test function để kiểm tra model"""
    print(" Testing Hybrid Attention Model...")
    
    # Create model
    model = HybridAttentionFaceRecognitionModel(num_classes=50)
    
    # Test inputs
    batch_size = 4
    rgb = torch.randn(batch_size, 3, 224, 224)
    depth = torch.randn(batch_size, 3, 224, 224)
    
    # Forward pass
    with torch.no_grad():
        logits = model(rgb, depth)
        features = model.extract_features(rgb, depth)
        pred, conf, reject = model.predict(rgb, depth)
    
    print(f" Input shape: RGB {rgb.shape}, Depth {depth.shape}")
    print(f" Output logits: {logits.shape}")
    print(f" Features: {features.shape}")
    print(f" Predictions: {pred.shape}, Confidence: {conf.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f" Total parameters: {total_params:,}")
    print(f" Trainable parameters: {trainable_params:,}")
    
    return model

if __name__ == "__main__":
    model = test_hybrid_attention_model()