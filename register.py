"""
Minimal register script.
Edit CHECKPOINT and NAME at top, then run: python simple_register.py
Press SPACE to capture a sample, ESC to quit. After capturing N samples, a folder
datastore/<NAME>/embedding.npy will be created (mean embedding) and sample images saved.
"""

import os
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image

# Import các module model và detector
from models.hybrid_attention_model import HybridAttentionFaceRecognitionModel
from models.face_detection import FaceDetector
import torchvision.transforms as transforms

# --------- Cấu hình cần chỉnh ---------
CHECKPOINT = r"checkpoints/celeba_full_best.pt"  # Đường dẫn tới file trọng số (model checkpoint)
NAME = "Phat"                                    # Tên người đăng ký (thư mục lưu mẫu)
SAMPLES = 5                                      # Số lượng ảnh mẫu cần chụp
OUT = "datastore"                                # Thư mục gốc lưu dữ liệu khuôn mặt
# --------------------------------------

# Các giá trị trung bình và độ lệch chuẩn dùng để chuẩn hóa ảnh
MEAN = [0.5063, 0.4258, 0.3832]
STD = [0.3108, 0.2901, 0.2875]


def load_model(cp_path):
    """Tải model nhận diện khuôn mặt từ checkpoint."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = HybridAttentionFaceRecognitionModel(num_classes=1000)
    model.to(device)
    model.eval()

    # Kiểm tra checkpoint có tồn tại không
    if not Path(cp_path).exists():
        raise FileNotFoundError(cp_path)

    ck = torch.load(cp_path, map_location=device)
    state = ck.get('model_state_dict', ck)

    # Lọc các tham số có cùng shape để tránh lỗi mismatch
    model_state = model.state_dict()
    filtered = {}
    skipped = []
    for k, v in state.items():
        if k in model_state and model_state[k].shape == v.shape:
            filtered[k] = v
        else:
            skipped.append(k)

    # Nạp các tham số hợp lệ
    model.load_state_dict(filtered, strict=False)
    if skipped:
        print(f"Skipped {len(skipped)} keys from checkpoint due to shape mismatch.")
        for s in skipped[:10]:
            print('  -', s)
    return model, device


def preprocess_pil(rgb_pil, depth_pil):
    """Tiền xử lý ảnh RGB và ảnh độ sâu (depth) trước khi đưa vào model."""
    t_rgb = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])
    t_depth = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    r = t_rgb(rgb_pil).unsqueeze(0)
    d = t_depth(depth_pil).unsqueeze(0)
    return r, d


def detect_and_crop(frame, detector):
    """
    Phát hiện khuôn mặt trong khung hình và cắt vùng chứa khuôn mặt.
    Trả về ảnh RGB, ảnh độ sâu, và toạ độ khung bao (bbox).
    """
    faces = detector.detect_faces(frame)
    if not faces:
        return None, None, None

    # Chọn khuôn mặt lớn nhất
    x, y, w, h = max(faces, key=lambda b: b[2]*b[3])

    # Thêm phần padding quanh mặt (đặc biệt trên đầu để lấy phần tóc)
    pad_side = int(0.15 * max(w, h))
    pad_top = int(0.6 * h)
    pad_bottom = int(0.15 * h)
    
    x1 = max(0, x - pad_side)
    y1 = max(0, y - pad_top)
    x2 = min(frame.shape[1], x + w + pad_side)
    y2 = min(frame.shape[0], y + h + pad_bottom)

    # Cắt vùng ảnh khuôn mặt
    roi = frame[y1:y2, x1:x2]
    rgb_pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    depth_pil = Image.fromarray(255 - gray)  # Tạo ảnh độ sâu giả lập
    return rgb_pil, depth_pil, (x1, y1, x2-x1, y2-y1)


def main():
    """Hàm chính để chụp mẫu khuôn mặt và lưu embedding."""
    model, device = load_model(CHECKPOINT)
    detector = FaceDetector()
    out_dir = Path(OUT)
    person_dir = out_dir / NAME
    person_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Cannot open webcam')
        return

    embeddings = []  # Danh sách vector đặc trưng
    captured = 0
    print(f'Press SPACE to capture ({SAMPLES} samples). ESC to quit.')

    try:
        while captured < SAMPLES:
            ret, frame = cap.read()
            if not ret:
                continue

            rgb_pil, depth_pil, bbox = detect_and_crop(frame, detector)
            disp = frame.copy()

            # Vẽ khung và hiển thị tiến độ
            if rgb_pil is not None:
                x, y, w, h = bbox
                cv2.rectangle(disp, (x,y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(disp, f'{captured}/{SAMPLES}', (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
            cv2.imshow('Register - SPACE capture', disp)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC -> thoát
                break
            if key == 32 and rgb_pil is not None:  # SPACE -> chụp mẫu
                r, d = preprocess_pil(rgb_pil, depth_pil)
                with torch.no_grad():
                    feat = model.extract_features(r.to(device), d.to(device))
                    feat = torch.nn.functional.normalize(feat, dim=1).cpu().numpy()[0]
                embeddings.append(feat)

                # Lưu ảnh mẫu
                img_path = person_dir / f'sample_{captured}.jpg'
                rgb_pil.save(img_path)
                captured += 1

        # Tính embedding trung bình và lưu lại
        if embeddings:
            mean_emb = np.mean(np.stack(embeddings), axis=0)
            np.save(person_dir / 'embedding.npy', mean_emb)
            print(f'Saved {len(embeddings)} samples to {person_dir}')
        else:
            print('No samples captured')

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
