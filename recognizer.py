"""
Minimal recognize script.
Edit CHECKPOINT and THRESHOLD and run: python simple_recognize.py
Displays 'Name score' over detected face. ESC to quit.
"""

import os
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image

from models.hybrid_attention_model import HybridAttentionFaceRecognitionModel
from models.face_detection import FaceDetector
import torchvision.transforms as transforms

# --------- Cấu hình ---------
CHECKPOINT = r"checkpoints/celeba_full_best.pt"  # File trọng số của model
DATASTORE = 'datastore'                          # Thư mục chứa dữ liệu khuôn mặt (embedding.npy)
THRESHOLD = 0.65                                 # Ngưỡng xác nhận khuôn mặt
# ----------------------------------

MEAN = [0.5063, 0.4258, 0.3832]
STD = [0.3108, 0.2901, 0.2875]
    

def load_model(cp_path):
    """Tải model nhận diện khuôn mặt."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = HybridAttentionFaceRecognitionModel(num_classes=1000)
    model.to(device)
    model.eval()

    if not Path(cp_path).exists():
        raise FileNotFoundError(cp_path)

    ck = torch.load(cp_path, map_location=device)
    state = ck.get('model_state_dict', ck)

    # Lọc các key có kích thước hợp lệ
    model_state = model.state_dict()
    filtered, skipped = {}, []
    for k, v in state.items():
        if k in model_state and model_state[k].shape == v.shape:
            filtered[k] = v
        else:
            skipped.append(k)

    model.load_state_dict(filtered, strict=False)
    if skipped:
        print(f"Skipped {len(skipped)} keys due to mismatch.")
    return model, device


def preprocess_pil(rgb_pil, depth_pil):
    """Tiền xử lý ảnh trước khi đưa vào model."""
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
    """Phát hiện và cắt vùng chứa khuôn mặt."""
    faces = detector.detect_faces(frame)
    if not faces:
        return None, None, None
    x, y, w, h = max(faces, key=lambda b: b[2]*b[3])

    pad_side = int(0.15 * max(w, h))
    pad_top = int(0.6 * h)
    pad_bottom = int(0.15 * h)
    
    x1 = max(0, x - pad_side)
    y1 = max(0, y - pad_top)
    x2 = min(frame.shape[1], x + w + pad_side)
    y2 = min(frame.shape[0], y + h + pad_bottom)

    roi = frame[y1:y2, x1:x2]
    rgb_pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    depth_pil = Image.fromarray(255 - gray)
    return rgb_pil, depth_pil, (x1, y1, x2-x1, y2-y1)


def load_datastore(ds_dir):
    """Tải dữ liệu embedding của từng người trong thư mục datastore."""
    ds = Path(ds_dir)
    entries = {}
    if not ds.exists():
        return entries
    for p in ds.iterdir():
        if p.is_dir():
            emb = p / 'embedding.npy'
            if emb.exists():
                try:
                    entries[p.name] = np.load(emb)
                except Exception:
                    pass
    return entries


def cosine(a, b):
    """Tính độ tương đồng cosine giữa hai vector."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def main():
    """Hàm chính - thực hiện nhận diện khuôn mặt qua webcam."""
    model, device = load_model(CHECKPOINT)
    entries = load_datastore(DATASTORE)
    if not entries:
        print('No entries in datastore. Register first.')
        return
    print(f'Loaded {len(entries)} entries')

    detector = FaceDetector()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Cannot open webcam')
        return

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            rgb_pil, depth_pil, bbox = detect_and_crop(frame, detector)
            disp = frame.copy()

            if rgb_pil is not None:
                # Trích xuất đặc trưng khuôn mặt
                r, d = preprocess_pil(rgb_pil, depth_pil)
                with torch.no_grad():
                    feat = model.extract_features(r.to(device), d.to(device))
                    feat = torch.nn.functional.normalize(feat, dim=1).cpu().numpy()[0]

                # So sánh với từng người trong datastore
                best = None
                best_s = -1.0
                for n, e in entries.items():
                    s = cosine(feat, e)
                    if s > best_s:
                        best_s, best = s, n

                # Nếu điểm tương đồng thấp hơn ngưỡng -> Unknown
                label = 'Unknown' if best_s < THRESHOLD else best

                # Hiển thị khung và tên người nhận dạng
                x, y, w, h = bbox
                cv2.rectangle(disp, (x,y), (x+w, y+h), (0,255,0), 2)
                cv2.putText(disp, f'{label} {best_s:.2f}', (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

            cv2.imshow('Recognize', disp)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
