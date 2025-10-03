import torch
import torch.nn as nn
import torch.nn.functional as F

class GatedFeatureFusion(nn.Module):
    def __init__(self, in_dim: int = 512, hid: int = 256, out_dim: int = 256, pdrop: float = 0.2):
        super().__init__()
        self.proj_rgb = nn.Linear(in_dim, hid)  # [B, 512] -> [B, 256]
        self.proj_dep = nn.Linear(in_dim, hid)  # [B, 512] -> [B, 256]

        # học cách cân bằng giữa thông tin từ RGB và depth dựa trên dữ liệu đầu vào
        self.gate = nn.Sequential(
            nn.Linear(hid * 2, hid),    # Ghép vector RGB và depth (mỗi vector 256 chiều, ghép thành 512 chiều) rồi chiếu xuống 256 chiều
            nn.ReLU(inplace=True),      # Hàm kích hoạt ReLU để thêm phi tuyến tính, giúp mô hình học các mối quan hệ phức tạp
            nn.Linear(hid, 1),          # Chiếu từ 256 chiều xuống 1 chiều (một giá trị cho mỗi mẫu trong batch)
            nn.Sigmoid()                # Đưa giá trị vào khoảng [0, 1], tạo ra alpha làm trọng số
        )
        self.head = nn.Sequential(
            nn.Linear(hid, out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(pdrop)
        )

    def forward(self, f_rgb: torch.Tensor, f_dep: torch.Tensor):
        # Đưa cả hai vector vào cùng không gian chiều thấp hơn để chuẩn hóa và giảm chi phí tính toán
        r = self.proj_rgb(f_rgb)
        d = self.proj_dep(f_dep)
        # alpha quyết định tỷ lệ kết hợp giữa RGB và depth (nếu alpha gần 1, ưu tiên RGB; nếu gần 0, ưu tiên depth)
        alpha = self.gate(torch.cat([r, d], dim=1))  # [B,1]
        # Vector fused là sự kết hợp của thông tin từ RGB và depth, với trọng số được học tự động bởi gate
        fused = alpha * r + (1 - alpha) * d
        return self.head(fused)


"""
Module này fusion hai vector đặc trưng (từ RGB và depth) bằng cách chiếu chúng xuống không gian thấp hơn, tính gate (trọng số) để kết hợp, rồi dự án ra output. Nhẹ và ổn định cho sequence length=1 (không cần attention phức tạp).

Tham số:

    in_dim=512: Kích thước của vector đặc trưng đầu vào (từ backbone, ví dụ: ResNet18WithHybridAttention trả về vector 512 chiều).
    hid=256: Kích thước trung gian (hidden dimension) sau khi chiếu (project) vector đầu vào.
    out_dim=256: Kích thước của vector đặc trưng đầu ra (sau fusion).
    pdrop=0.2: Xác suất dropout để regularization (20% node bị ngắt ngẫu nhiên trong huấn luyện để tránh overfitting).

Giả sử batch size là 2 (B=2), in_dim=512, hid=256, out_dim=256. Tôi sẽ đi qua từng bước của forward với dữ liệu giả lập:

1. Input:

    f_rgb: Tensor [2, 512] (2 mẫu, mỗi mẫu là vector 512 chiều từ RGB backbone).
    f_dep: Tensor [2, 512] (tương tự, từ depth backbone).


2. Chiếu vector:

    r = self.proj_rgb(f_rgb): [2, 512] -> [2, 256].
    d = self.proj_dep(f_dep): [2, 512] -> [2, 256].
    Giả sử r = [[r1_1, r1_2, ..., r1_256], [r2_1, r2_2, ..., r2_256]], tương tự cho d.


3. Tính alpha:

    Ghép r và d: torch.cat([r, d], dim=1) -> [2, 512] (512 = 256*2).
    Qua gate: [2, 512] -> Linear -> ReLU -> Linear -> Sigmoid -> [2, 1].
    Giả sử alpha = [[0.7], [0.3]] (mẫu 1 ưu tiên RGB hơn, mẫu 2 ưu tiên depth hơn).


4. Fusion:

    fused = alpha * r + (1 - alpha) * d:
    Mẫu 1: fused_1 = 0.7 * r_1 + 0.3 * d_1 (256 chiều).
    Mẫu 2: fused_2 = 0.3 * r_2 + 0.7 * d_2 (256 chiều).
    Kết quả: fused = [fused_1, fused_2] shape [2, 256].


5. Qua head:

    self.head(fused): [2, 256] -> Linear -> ReLU -> Dropout -> [2, 256].
    Output cuối: Tensor [2, 256], là vector đặc trưng fused cho 2 mẫu.

Lý do chọn gated fusion:

    Tự động học trọng số: Thay vì cố định tỷ lệ RGB/depth (như cộng đều 0.5/0.5), gate học cách phân bổ trọng số alpha dựa trên dữ liệu, giúp mô hình linh hoạt hơn.
    Nhẹ hơn MHA: Ghi chú trong code ("More stable than MHA when sequence length = 1 per modality") chỉ ra rằng Multi-Head Attention (MHA) phức tạp hơn và không cần thiết khi mỗi modality chỉ có một vector đặc trưng (sequence length=1). Gated fusion đơn giản, ít tham số, và ổn định hơn.
    Hiệu quả cho face recognition: Kết hợp RGB (màu sắc, texture) và depth (cấu trúc 3D) một cách thông minh giúp mô hình tận dụng thông tin bổ sung từ cả hai, cải thiện độ chính xác.


So sánh với cách khác:

    Cộng đơn giản: fused = f_rgb + f_dep không phân bổ trọng số, có thể làm mất thông tin quan trọng nếu một modality nhiễu nhiều.
    Concatenation: Ghép f_rgb và f_dep thành [B, 1024], nhưng làm tăng chiều, tốn tính toán hơn.
"""