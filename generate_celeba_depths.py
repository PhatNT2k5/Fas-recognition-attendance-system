"""
Generate Depth Images cho toàn bộ CelebA dataset (202K images)
Sử dụng MiDaS model cho high-quality depth estimation
"""
import torch
import cv2
import numpy as np
from PIL import Image
import os
from pathlib import Path
from tqdm import tqdm
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import time

class CelebADepthGenerator:
    def __init__(self, batch_size=16, num_workers=4):
        self.batch_size = batch_size
        self.num_workers = num_workers
        
        # Paths
        self.rgb_path = Path("Celeb-reg/img_align_celeba")
        self.depth_path = Path("Celeb-reg/depth_celeba")
        
        # Ensure depth directory exists
        self.depth_path.mkdir(parents=True, exist_ok=True)
        
        # Load MiDaS model
        print(" Loading MiDaS model for depth estimation...")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        try:
            # Load MiDaS
            self.midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
            self.midas.to(self.device)
            self.midas.eval()
            
            # Load transforms
            midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
            self.transform = midas_transforms.small_transform
            
            print(f" MiDaS model loaded on {self.device}")
            
        except Exception as e:
            print(f" Error loading MiDaS: {e}")
            print(" Falling back to simple depth generation...")
            self.midas = None
            self.transform = None
    
    def generate_simple_depth(self, rgb_image_path, depth_image_path):
        """Generate simple depth map từ RGB image (fallback method)"""
        try:
            # Load RGB image
            rgb_img = Image.open(rgb_image_path).convert('RGB')
            rgb_array = np.array(rgb_img)
            
            # Convert to grayscale
            gray = 0.299 * rgb_array[:,:,0] + 0.587 * rgb_array[:,:,1] + 0.114 * rgb_array[:,:,2]
            
            # Simple depth simulation
            # Apply slight blur để smooth depth
            from scipy import ndimage
            gray_blurred = ndimage.gaussian_filter(gray, sigma=1.0)
            
            # Invert for depth effect (darker = closer)
            depth_array = 255 - gray_blurred.astype(np.uint8)
            
            # Apply edge enhancement
            edges = cv2.Canny(depth_array, 50, 150)
            depth_array = np.maximum(depth_array, edges)
            
            # Save depth image
            depth_img = Image.fromarray(depth_array, mode='L')
            depth_img.save(depth_image_path)
            
            return True
            
        except Exception as e:
            print(f" Error generating simple depth for {rgb_image_path}: {e}")
            return False
    
    def generate_midas_depth(self, rgb_image_path, depth_image_path):
        """Generate depth using MiDaS model"""
        try:
            # Load and preprocess image
            rgb_img = cv2.imread(str(rgb_image_path))
            if rgb_img is None:
                return False
                
            rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
            
            # Transform for MiDaS
            input_batch = self.transform(rgb_img).to(self.device)
            
            # Generate depth
            with torch.no_grad():
                prediction = self.midas(input_batch)
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=rgb_img.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
            
            # Convert to numpy
            depth_map = prediction.cpu().numpy()
            
            # Normalize to 0-255
            depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())
            depth_map = (depth_map * 255).astype(np.uint8)
            
            # Save depth image
            depth_img = Image.fromarray(depth_map, mode='L')
            depth_img.save(depth_image_path)
            
            return True
            
        except Exception as e:
            print(f" Error generating MiDaS depth for {rgb_image_path}: {e}")
            return False
    
    def process_single_image(self, rgb_image_path):
        """Process một RGB image thành depth image"""
        rgb_path = Path(rgb_image_path)
        depth_path = self.depth_path / rgb_path.name
        
        # Skip if depth already exists
        if depth_path.exists():
            return True
        
        # Generate depth
        if self.midas is not None:
            success = self.generate_midas_depth(rgb_path, depth_path)
        else:
            success = self.generate_simple_depth(rgb_path, depth_path)
        
        return success
    
    def process_batch_simple(self, rgb_paths):
        """Process batch of images using simple method (multiprocessing safe)"""
        results = []
        for rgb_path in rgb_paths:
            rgb_path_obj = Path(rgb_path)
            depth_path = self.depth_path / rgb_path_obj.name
            
            # Skip if exists
            if depth_path.exists():
                results.append(True)
                continue
            
            # Generate simple depth
            try:
                # Load RGB
                rgb_img = Image.open(rgb_path).convert('RGB')
                rgb_array = np.array(rgb_img)
                
                # To grayscale
                gray = 0.299 * rgb_array[:,:,0] + 0.587 * rgb_array[:,:,1] + 0.114 * rgb_array[:,:,2]
                
                # Simple depth
                depth_array = 255 - gray.astype(np.uint8)
                
                # Save
                depth_img = Image.fromarray(depth_array, mode='L')
                depth_img.save(depth_path)
                results.append(True)
                
            except Exception:
                results.append(False)
        
        return results
    
    def generate_all_depths(self, use_multiprocessing=True):
        """Generate depth images cho toàn bộ CelebA dataset"""
        print(" CELEBA DEPTH GENERATION")
        print("="*50)
        
        # Get all RGB images
        rgb_images = list(self.rgb_path.glob("*.jpg"))
        existing_depths = list(self.depth_path.glob("*.jpg"))
        
        print(f" Total RGB images: {len(rgb_images):,}")
        print(f" Existing depth images: {len(existing_depths):,}")
        
        # Filter out existing depths
        existing_names = {p.name for p in existing_depths}
        rgb_to_process = [p for p in rgb_images if p.name not in existing_names]
        
        print(f" Images to process: {len(rgb_to_process):,}")
        
        if len(rgb_to_process) == 0:
            print(" All depth images already exist!")
            return
        
        # Start generation
        start_time = time.time()
        
        if use_multiprocessing and self.midas is None:
            # Use multiprocessing for simple method
            print(f" Using multiprocessing with {self.num_workers} workers")
            
            # Split into batches
            batch_size = max(1, len(rgb_to_process) // (self.num_workers * 4))
            batches = [rgb_to_process[i:i + batch_size] 
                      for i in range(0, len(rgb_to_process), batch_size)]
            
            with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
                # Convert paths to strings for pickling
                batches_str = [[str(p) for p in batch] for batch in batches]
                
                results = list(tqdm(
                    executor.map(self.process_batch_simple, batches_str),
                    total=len(batches),
                    desc="Processing batches"
                ))
            
            total_success = sum(sum(batch_results) for batch_results in results)
            
        else:
            # Sequential processing for MiDaS or fallback
            print(f" Using sequential processing...")
            success_count = 0
            
            for rgb_path in tqdm(rgb_to_process, desc="Generating depths"):
                if self.process_single_image(rgb_path):
                    success_count += 1
            
            total_success = success_count
        
        elapsed_time = time.time() - start_time
        
        print(f"\n DEPTH GENERATION COMPLETE!")
        print(f"    Successfully processed: {total_success:,} / {len(rgb_to_process):,}")
        print(f"   ⏱ Time taken: {elapsed_time/60:.1f} minutes")
        print(f"    Speed: {len(rgb_to_process)/elapsed_time:.1f} images/second")
        
        # Verify final count
        final_depths = list(self.depth_path.glob("*.jpg"))
        print(f"    Total depth images: {len(final_depths):,}")
        
        if len(final_depths) >= len(rgb_images):
            print("    All RGB images now have corresponding depth images!")
        else:
            print(f"    Still missing {len(rgb_images) - len(final_depths)} depth images")


def main():
    print(" CELEBA DEPTH IMAGES GENERATION")
    print("="*60)
    
    # Configuration
    config = {
        'batch_size': 32,
        'num_workers': min(8, mp.cpu_count()),  # Use available cores
        'use_multiprocessing': True
    }
    
    print(f" Configuration:")
    for key, value in config.items():
        print(f"   {key}: {value}")
    
    # Initialize generator
    generator = CelebADepthGenerator(
        batch_size=config['batch_size'],
        num_workers=config['num_workers']
    )
    
    # Generate all depths
    generator.generate_all_depths(use_multiprocessing=config['use_multiprocessing'])
    
    print(f"\n Next step: Resume hybrid attention training!")


if __name__ == "__main__":
    main()