"""Test trích xuất vector đặc trưng từ khuôn mặt sử dụng model đã train"""
import torch
from PIL import Image
import cv2
import numpy as np
from models.hybrid_attention_model import HybridAttentionFaceRecognitionModel
from models.face_detection import FaceDetector
import torchvision.transforms as transforms

# Các thông số
CHECKPOINT = "checkpoints/celeba_full_best.pt"
IMAGE_PATH = "datastore/Phat/sample_0.jpg"  # Đường dẫn tới ảnh test
MEAN = [0.508, 0.426, 0.383]
STD = [0.308, 0.288, 0.287]

def load_model():
    """Load model từ checkpoint"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Khởi tạo model với số class đúng (366 thay vì 1000)
    model = HybridAttentionFaceRecognitionModel(num_classes=366)
    model.to(device)
    model.eval()
    
    # Load checkpoint và lọc các weight không khớp
    ck = torch.load(CHECKPOINT, map_location=device)
    state = ck.get('model_state_dict', ck)
    
    # Filter các key để tránh lỗi size mismatch
    model_state = model.state_dict()
    filtered = {}
    skipped = []
    for k, v in state.items():
        if k in model_state and model_state[k].shape == v.shape:
            filtered[k] = v
        else:
            skipped.append(k)
    
    # Load state dict đã lọc
    model.load_state_dict(filtered, strict=False)
    
    if skipped:
        print(f"\nBỏ qua {len(skipped)} key do không khớp kích thước:")
        for k in skipped[:5]:  # Chỉ in 5 key đầu tiên
            print(f"- {k}")
            
    return model, device

def process_image(img_path):
    """Xử lý ảnh và tạo depth map"""
    # Đọc ảnh gốc
    img = Image.open(img_path)
    print(f"Original image size: {img.size}")
    
    # Chuyển sang grayscale để tạo depth map
    gray = np.array(img.convert('L'))
    depth = Image.fromarray(255 - gray)
    
    # Transform cho ảnh RGB
    t_rgb = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])
    
    # Transform cho depth map
    t_depth = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    
    # Chuyển thành tensor và thêm batch dimension
    rgb_tensor = t_rgb(img).unsqueeze(0)
    depth_tensor = t_depth(depth).unsqueeze(0)
    
    return rgb_tensor, depth_tensor

def main():
    # Load model
    model, device = load_model()
    
    # Xử lý ảnh
    print("\nXử lý ảnh đầu vào...")
    rgb_tensor, depth_tensor = process_image(IMAGE_PATH)
    print(f"RGB tensor shape: {rgb_tensor.shape}")
    print(f"RGB tensor range: [{rgb_tensor.min():.3f}, {rgb_tensor.max():.3f}]")
    print(f"Depth tensor shape: {depth_tensor.shape}")
    print(f"Depth tensor range: [{depth_tensor.min():.3f}, {depth_tensor.max():.3f}]")
    
    # Trích xuất vector đặc trưng
    print("\nTrích xuất vector đặc trưng...")
    with torch.no_grad():
        rgb_tensor = rgb_tensor.to(device)
        depth_tensor = depth_tensor.to(device)
        
        # Lấy vector đặc trưng từ model
        print("Đưa ảnh qua model...")
        feat = model.extract_features(rgb_tensor, depth_tensor)
        print(f"Feature shape trước khi chuẩn hóa: {feat.shape}")
        
        # Chuẩn hóa vector
        feat = torch.nn.functional.normalize(feat, dim=1)
        print("Đã chuẩn hóa vector (L2 norm)")
        
        # Chuyển về numpy
        feat = feat.cpu().numpy()[0]
    
    print("\nVector đặc trưng:")
    print(f"Shape: {feat.shape}")
    print(f"Mean: {feat.mean():.4f}")
    print(f"Std: {feat.std():.4f}")
    print(f"Min: {feat.min():.4f}")
    print(f"Max: {feat.max():.4f}")
    print("\nFirst 10 values:")
    print(feat)

if __name__ == "__main__":
    main()