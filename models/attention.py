import torch
import torch.nn as nn
import torch.nn.functional as F     

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16): # reduction=16 để giảm kích thước tính toán
        super().__init__()
        # Adaptive pooling để giảm kích thước không gian về 1x1 -> [B, C, 1, 1], giữ nguyên channels, tính average và max trên toàn bộ feature map
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction, in_channels, 1)
        )
        # đưa output về [0,1] làm trọng số attention
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):   # x là feature map [B,C,H,W]
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        # Cộng hai output và áp sigmoid để tạo mask attention [B, C, 1, 1]
        # Output sẽ được nhân với feature map gốc để nhấn mạnh channels quan trọng
        return self.sigmoid(avg_out + max_out)
    
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        # input là 2 channels (avg và max), output là 1 channel, kernel_size=7 (dùng để capture local context), padding để giữ kích thước
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)    # keepdim=True để giữ shape [B,1,H,W]
        max_out, _ = torch.max(x, dim=1, keepdim=True)  
        x_cat = torch.cat([avg_out, max_out], dim=1)    # Ghép hai tensor thành [B,2,H,W]
        # Áp conv và sigmoid để tạo mask spatial [B,1,H,W]
        # Output sẽ nhân với feature map, nhấn mạnh vị trí không gian quan trọng
        return self.sigmoid(self.conv(x_cat))