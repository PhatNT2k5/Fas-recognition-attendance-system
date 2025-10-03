"""Calculate mean and std from CelebA dataset using multiprocessing"""
import os
from pathlib import Path
import torch
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import random
import multiprocessing as mp
from functools import partial
import numpy as np

# Đường dẫn tới folder chứa ảnh CelebA
CELEBA_PATH = "Celeb-reg/img_align_celeba"
# Số lượng ảnh sử dụng để tính
NUM_SAMPLES = 50000
# Số processes để chạy song song
NUM_PROCESSES = mp.cpu_count()

def process_image(img_path, transform):
    """Process single image and return its tensor"""
    try:
        img = Image.open(img_path).convert('RGB')
        img_tensor = transform(img)
        return img_tensor.numpy()
    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return None

def calculate_mean_std(image_folder):
    """Calculate mean and std from image folder using multiprocessing"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    
    # Collect and sample image files
    image_files = [f for f in os.listdir(image_folder) if f.endswith(('.jpg', '.png', '.jpeg'))]
    if len(image_files) > NUM_SAMPLES:
        image_files = random.sample(image_files, NUM_SAMPLES)
    print(f"Calculating mean and std from {len(image_files)} images...")
    
    # Prepare image paths
    image_paths = [os.path.join(image_folder, f) for f in image_files]
    
    # Create process pool and process images in parallel
    with mp.Pool(NUM_PROCESSES) as pool:
        process_func = partial(process_image, transform=transform)
        tensors = list(tqdm(pool.imap(process_func, image_paths), total=len(image_paths)))
    
    # Filter out None values and convert to numpy array
    tensors = [t for t in tensors if t is not None]
    if not tensors:
        raise ValueError("No images were successfully processed")
        
    tensors = np.stack(tensors)
    
    # Calculate mean and std
    mean = np.mean(tensors, axis=(0, 2, 3))
    std = np.std(tensors, axis=(0, 2, 3))
    
    return mean.tolist(), std.tolist()

if __name__ == '__main__':
    mean, std = calculate_mean_std(CELEBA_PATH)
    print("\nFinal Results:")
    print("Mean:", [round(x, 3) for x in mean])
    print("Std:", [round(x, 3) for x in std])