import os
import torch
import numpy as np
import cv2
from PIL import Image
import torch.nn.functional as F

# Load model 1 lần dùng chung
_midas_model = None
_midas_transform = None

def load_midas_model():
    global _midas_model, _midas_transform
    if _midas_model is None or _midas_transform is None:
        _midas_model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small") # Dùng DPT_Large sẽ chậm hơn nhưng kết quả tốt hơn
        _midas_model.eval() # đưa MiDaS model về chế độ suy luận (inference mode) để kết quả ổn định và nhất quán khi tính ảnh depth
        transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        _midas_transform = transforms.small_transform # dpt_transform dùng cho DPT_Large
    return _midas_model, _midas_transform

def generate_depth(rgb_path, depth_path, model=None, transform=None, device=None):
    if os.path.exists(depth_path):
        print(f"Đã có depth: {depth_path}, bỏ qua.")
        return

    if model is None or transform is None:
        model, transform = load_midas_model()

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    torch.backends.cudnn.benchmark = True

    img_pil = Image.open(rgb_path).convert("RGB")
    depth_pil = generate_depth_pil(img_pil, model, transform, device)
    depth_pil.save(depth_path)

def generate_depth_pil(img_pil, model=None, transform=None, device=None):
    if model is None or transform is None:
        model, transform = load_midas_model()

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()

    orig_h, orig_w = img_pil.height, img_pil.width
    img_np = np.array(img_pil)

    input_tensor = transform(img_np)
    if input_tensor.ndim == 3:
        input_tensor = input_tensor.unsqueeze(0) # [C,H,W] -> [1,C,H,W] 
    input_tensor = input_tensor.to(device)

    with torch.inference_mode():
        use_cuda = (device == "cuda")
        with torch.autocast(device_type="cuda", enabled=use_cuda):
            pred = model(input_tensor)
            if pred.ndim == 3:
                pred = pred.unsqueeze(1) # [C,H,W] -> [1,C,H,W]

        pred_up = F.interpolate(pred, size=(orig_h, orig_w), mode="bicubic", align_corners=False)
        depth = pred_up.squeeze().detach().cpu().float().numpy()

    # Làm sạch và chuẩn hóa để hiển thị
    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
    depth_img = Image.fromarray(depth_norm.astype("uint8"))
    return depth_img
    
# Tự động match với dữ liệu LFW hoặc CelebA
def auto_generate_depth(rgb_dir, depth_dir):
    import os 
    from data.depth_generator import generate_depth, load_midas_model
    from tqdm import tqdm
    
    os.makedirs(depth_dir, exist_ok=True)
    model, transform = load_midas_model()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Kiểm tra xem có thư mục con không (LFW) hay toàn ảnh (CelebA)
    is_lfw = any(os.path.isdir(os.path.join(rgb_dir, d)) for d in os.listdir(rgb_dir))
    
    print(f"Đã phát hiện cấu trúc: {'LFW' if is_lfw else 'CelebA'}")
    
    if is_lfw:
        # Duyệt theo từng người
        for person in tqdm(os.listdir(rgb_dir), desc="Đang xử lí người"):
            person_path = os.path.join(rgb_dir, person)
            if not os.path.isdir(person_path):
                continue

            for fname in os.listdir(person_path):
                if fname.lower().endswith((".jpg", ".png")):
                    rgb_path = os.path.join(person_path, fname)
                    out_name = os.path.splitext(fname)[0] + ".png"
                    depth_person_dir = os.path.join(depth_dir, person)
                    os.makedirs(depth_person_dir, exist_ok=True)
                    depth_path = os.path.join(depth_person_dir, out_name)
                    generate_depth(rgb_path, depth_path, model, transform, device)
    else:
       # Duyệt toàn bộ ảnh phẳng
       for fname in tqdm(os.listdir(rgb_dir), desc="Đang xử lí ảnh"):
           if fname.lower().endswith((".jpg", ".png")):
            rgb_path = os.path.join(rgb_dir, fname)
            out_name = os.path.splitext(fname)[0] + ".png"
            depth_path = os.path.join(depth_dir, out_name)
            generate_depth(rgb_path, depth_path, model, transform, device)


# PIL Image → NumPy → transform (resize + normalize) → Tensor [1,C,H,W] → model.eval() + inference_mode (+ autocast CUDA) → pred → interpolate về size gốc → NumPy → normalize [0..255] → PIL (grayscale)