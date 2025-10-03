from typing import List
import torch
import torch.nn as nn
import torchvision.models as tvm
from models.attention import ChannelAttention, SpatialAttention


def _wrap_block_with_cbam(block: nn.Module, reduction: int = 16) -> nn.Module:
    """
    "Wrap" (bao bọc) một BasicBlock của ResNet18 để thêm CBAM (channel + spatial attention) mà không làm mất trọng số pretrained của block gốc
    """
    class WrappedBlock(nn.Module):
        def __init__(self, orig: nn.Module):    # input là một BasicBlock từ ResNet18 (từ torchvision)
            super().__init__()
            self.block = orig
            # Lấy số channels từ bn2 (batch norm cuối của block)
            C = orig.bn2.num_features
            # Điều chỉnh reduction để không quá nhỏ (tối thiểu 4)
            red = max(4, C // reduction)
            self.ca = ChannelAttention(C, reduction= C // red if C // red >= 1 else 1)
            self.sa = SpatialAttention(kernel_size=7)

        def forward(self, x):
            identity = x
            # block gốc của ResNet18
            out = self.block.conv1(x)
            out = self.block.bn1(out)
            out = self.block.relu(out)
            out = self.block.conv2(out)
            out = self.block.bn2(out)

            # Nhân feature map với output của self.ca (mask channel [B, C, 1, 1]) rồi nhân với self.sa (mask spatial [B, 1, H, W])
            out = self.ca(out) * out
            out = self.sa(out) * out

            if self.block.downsample is not None:
                identity = self.block.downsample(x)

            # Thêm residual (identity) và relu cuối cùng
            out += identity
            out = self.block.relu(out)
            return out
    # Trả về WrappedBlock, thay thế block gốc nhưng giữ trọng số pretrained
    return WrappedBlock(block)

class ResNet18WithHybridAttention(nn.Module):
    """
    ResNet18 pretrained backbone with CBAM-like channel+spatial attention (CD then SD)
    inserted into every BasicBlock without reinitializing pretrained weights.
    """
    def __init__(self, out_dim: int = 512, pretrained: bool = True):
        super().__init__()
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        base = tvm.resnet18(weights=weights)

        # Stem (sao chép trực tiếp từ mô hình gốc (base) để giữ nguyên cấu trúc và trọng số pretrained)
        self.conv1 = base.conv1     # Áp dụng bộ lọc để trích xuất các đặc trưng cơ bản (như cạnh, góc); Kernel size: 7x7; Stride: 2; Input: [B,3,224,224]; Output: [B,64,112,112], 64 feature map
        self.bn1 = base.bn1         # Chuẩn hóa đầu ra để ổn định huấn luyện
        self.relu = base.relu       # Thêm phi tuyến tính để mô hình học được các mẫu phức tạp
        self.maxpool = base.maxpool # Giảm kích thước không gian, giảm chi phí tính toán; Kernel size: 3x3; Stride: 2; [B, 64, 112, 112] -> [B, 64, 56, 56]

        # Hàm này áp dụng _wrap_block_with_cbam cho từng BasicBlock trong các layer của ResNet18, tạo các layer mới với CBAM tích hợp
        def wrap_layer(layer: nn.Sequential) -> nn.Sequential:
            new_blocks: List[nn.Module] = []
            for b in layer:
                new_blocks.append(_wrap_block_with_cbam(b))
            return nn.Sequential(*new_blocks)

        # Áp wrap cho layer1 đến layer4
        self.layer1 = wrap_layer(base.layer1)
        self.layer2 = wrap_layer(base.layer2)
        self.layer3 = wrap_layer(base.layer3)
        self.layer4 = wrap_layer(base.layer4)

        self.avgpool = base.avgpool
        # Nếu đầu ra cần vector có kích thước != 512 thì dùng Linear để hạ từ 512 chiều xuống out_dim mong muốn
        self.out_proj = nn.Identity() if out_dim == 512 else nn.Linear(512, out_dim)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)  # [B, 512, 1, 1]
        x = torch.flatten(x, 1)  # [B, 512]
        x = self.out_proj(x)
        return x

"""
Trong code, từ "wrap" được sử dụng trong hàm _wrap_block_with_cbam và có nghĩa là "bao bọc" hoặc "tăng cường" một module (BasicBlock) bằng cách thêm chức năng mới (CBAM) mà vẫn giữ nguyên cấu trúc và trọng số của module gốc. Cụ thể:

Ý nghĩa kỹ thuật:

    BasicBlock gốc: Là một block của ResNet18 (từ torchvision), gồm 2 lớp conv, batch norm, và residual connection.
    Wrap: Tạo một lớp mới (WrappedBlock) bao quanh block gốc, sao chép toàn bộ cấu trúc và trọng số của block, nhưng thêm các bước xử lý attention (CBAM) trước khi thêm residual.
    Việc này giống như bọc một lớp vỏ mới (CBAM) quanh lõi (block gốc) để tăng cường khả năng mà không phá hủy lõi.

Tại sao cần wrap?

    Giữ trọng số pretrained: ResNet18 được tải với trọng số pretrained từ ImageNet (tvm.ResNet18_Weights.IMAGENET1K_V1). Nếu thay đổi cấu trúc block trực tiếp, trọng số sẽ bị mất hoặc không tương thích. Wrapping giữ nguyên trọng số conv/bn gốc, chỉ thêm attention.
    Tính mô-đun: Wrapping cho phép thêm CBAM mà không cần sửa đổi code của ResNet18 gốc, giúp dễ bảo trì và mở rộng.
    Tăng cường hiệu suất: CBAM giúp mô hình tập trung vào thông tin quan trọng, cải thiện độ chính xác trong face recognition mà không tăng quá nhiều tham số.

Ví dụ minh họa:

    Không wrap: BasicBlock gốc chỉ có conv1 -> bn1 -> relu -> conv2 -> bn2 -> residual -> relu.
    Sau wrap: Thêm out = self.ca(out) * out; out = self.sa(out) * out trước residual, tức là thêm CBAM vào pipeline mà vẫn giữ các bước gốc.

Tóm tắt cách CBAM hoạt động trong code:

- Pipeline CBAM:

    1. Input: Feature map từ BasicBlock [B, C, H, W].
    2. Channel Attention:
        Pooling (avg/max) để tổng hợp thông tin kênh.
        Qua FC nhỏ và sigmoid để tạo mask channel [B, C, 1, 1].
        Nhân mask với feature map để nhấn mạnh kênh quan trọng.
    3. Spatial Attention:
        Tính avg/max theo kênh, ghép thành tensor [B, 2, H, W].
        Qua conv và sigmoid để tạo mask spatial [B, 1, H, W].
        Nhân mask với feature map để nhấn mạnh vùng quan trọng.
    4. Output: Feature map đã được tăng cường, tiếp tục residual connection.

- Tích hợp vào ResNet18:
    Mỗi BasicBlock trong layer1, layer2, layer3, layer4 được wrap bởi _wrap_block_with_cbam, thêm CBAM (gọi ChannelAttention và SpatialAttention từ attention.py).
    Điều này làm cho ResNet18 trở thành ResNet18WithHybridAttention, mạnh hơn trong việc trích xuất đặc trưng cho face recognition (RGB và depth).

- Liên kết với FRModel:
    Trong classifier.py, ResNet18WithHybridAttention được sử dụng làm backbone (self.rgb_backbone và self.dep_backbone), nghĩa là CBAM được áp dụng cho cả dữ liệu RGB và depth, giúp trích xuất đặc trưng tốt hơn trước khi fusion và phân loại.
"""