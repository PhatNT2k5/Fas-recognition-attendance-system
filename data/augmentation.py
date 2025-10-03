import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as F
import numpy as np
import cv2
from PIL import Image, ImageEnhance, ImageFilter
import random

class AdvancedFaceAugmentation:
    """
    Advanced data augmentation specifically designed for face recognition
    to improve robustness against lighting, skin tone, and age variations
    """
    
    def __init__(self, image_size=(224, 224)):
        self.image_size = image_size
        
    def __call__(self, image):
        # Apply random augmentation
        if random.random() < 0.5:
            image = self.lighting_variation(image)
        
        if random.random() < 0.3:
            image = self.skin_tone_variation(image)
            
        if random.random() < 0.4:
            image = self.age_simulation(image)
            
        if random.random() < 0.6:
            image = self.geometric_augmentation(image)
            
        if random.random() < 0.3:
            image = self.noise_augmentation(image)
            
        return image
    
    def lighting_variation(self, image):
        """Simulate different lighting conditions"""
        # Random brightness adjustment
        brightness_factor = random.uniform(0.7, 1.3)
        enhancer = ImageEnhance.Brightness(image)
        image = enhancer.enhance(brightness_factor)
        
        # Random contrast adjustment
        contrast_factor = random.uniform(0.8, 1.2)
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(contrast_factor)
        
        # Random gamma correction
        gamma = random.uniform(0.8, 1.2)
        image = F.adjust_gamma(image, gamma)
        
        return image
    
    def skin_tone_variation(self, image):
        """Simulate different skin tones"""
        # Bảo đảm đầu vào là RGB (PIL)
        if not hasattr(image, "mode") or image.mode != "RGB":
            image = image.convert("RGB")

        # PIL RGB -> np.uint8 RGB -> BGR -> HSV (int16 để thao tác an toàn)
        rgb = np.array(image, dtype=np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.int16)  # H:[0,179], S/V:[0,255]

        # Tham số jitter (nhẹ để không phá vỡ màu sắc tổng thể)
        hue_shift = int(np.random.randint(-10, 11))              # [-10, 10]
        sat_scale = float(1.0 + np.random.uniform(-0.10, 0.10))  # ~±10%
        val_scale = float(1.0 + np.random.uniform(-0.10, 0.10))  # ~±10%

        # Tính toán an toàn
        h = (hsv[:, :, 0] + hue_shift) % 180
        s = np.clip(hsv[:, :, 1] * sat_scale, 0, 255)
        v = np.clip(hsv[:, :, 2] * val_scale, 0, 255)

        hsv_safe = np.stack([h, s, v], axis=2).astype(np.uint8)

        # Quay về RGB (PIL)
        bgr_out = cv2.cvtColor(hsv_safe, cv2.COLOR_HSV2BGR)
        rgb_out = cv2.cvtColor(bgr_out, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb_out)
    
    def age_simulation(self, image):
        """Simulate age-related changes"""
        # Add slight blur to simulate aging
        if random.random() < 0.5:
            blur_radius = random.uniform(0.5, 1.5)
            image = image.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        
        # Adjust sharpness
        sharpness_factor = random.uniform(0.8, 1.2)
        enhancer = ImageEnhance.Sharpness(image)
        image = enhancer.enhance(sharpness_factor)
        
        return image
    
    def geometric_augmentation(self, image):
        """Apply geometric transformations"""
        # Random rotation
        if random.random() < 0.5:
            angle = random.uniform(-15, 15)
            image = F.rotate(image, angle, fill=0)
        
        # Random horizontal flip
        if random.random() < 0.5:
            image = F.hflip(image)
        
        # Random perspective transformation
        if random.random() < 0.3:
            image = self.perspective_transform(image)
        
        return image
    
    def perspective_transform(self, image):
        """Apply random perspective transformation"""
        width, height = image.size
        
        # Define source points (corners of the image)
        src_points = np.float32([
            [0, 0],
            [width, 0],
            [width, height],
            [0, height]
        ])
        
        # Define destination points with slight perspective change
        max_offset = min(width, height) * 0.1
        dst_points = src_points + np.random.uniform(-max_offset, max_offset, src_points.shape)
        # Ensure correct dtype for OpenCV (float32)
        src_points = src_points.astype(np.float32)
        dst_points = dst_points.astype(np.float32)
        
        # Calculate perspective transformation matrix
        matrix = cv2.getPerspectiveTransform(src_points, dst_points)
        
        # Apply transformation
        image_np = np.array(image)
        transformed = cv2.warpPerspective(image_np, matrix, (width, height))
        
        return Image.fromarray(transformed)
    
    def noise_augmentation(self, image):
        """Add various types of noise"""
        image_np = np.array(image)
        
        # Gaussian noise
        if random.random() < 0.5:
            noise = np.random.normal(0, 10, image_np.shape)
            image_np = np.clip(image_np + noise, 0, 255).astype(np.uint8)
        
        # Salt and pepper noise
        if random.random() < 0.3:
            image_np = self.add_salt_pepper_noise(image_np)
        
        return Image.fromarray(image_np)
    
    def add_salt_pepper_noise(self, image, salt_prob=0.01, pepper_prob=0.01):
        """Add salt and pepper noise"""
        noisy = image.copy()
        
        # Salt noise
        salt_mask = np.random.random(image.shape[:2]) < salt_prob
        noisy[salt_mask] = 255
        
        # Pepper noise
        pepper_mask = np.random.random(image.shape[:2]) < pepper_prob
        noisy[pepper_mask] = 0
        
        return noisy

class RobustTransforms:
    """
    Comprehensive transform pipeline for robust face recognition
    """
    
    def __init__(self, image_size=(224, 224), is_training=True):
        self.image_size = image_size
        self.is_training = is_training
        self.augmentation = AdvancedFaceAugmentation(image_size)
        
    def get_transforms(self):
        """Get training or validation transforms"""
        if self.is_training:
            return transforms.Compose([
                transforms.Resize((self.image_size[0] + 32, self.image_size[1] + 32)),
                transforms.RandomCrop(self.image_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.1,
                    hue=0.05
                ),
                transforms.Lambda(self.augmentation),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                transforms.RandomErasing(p=0.1, scale=(0.02, 0.1), ratio=(0.3, 3.3))
            ])
        else:
            return transforms.Compose([
                transforms.Resize(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

class DepthAugmentation:
    """
    Augmentation specifically for depth images
    """
    
    def __init__(self):
        pass
    
    def __call__(self, depth_image):
        # Convert to numpy for processing
        if isinstance(depth_image, torch.Tensor):
            depth_np = depth_image.numpy()
        else:
            depth_np = np.array(depth_image)
        
        # Random depth scaling
        if random.random() < 0.5:
            scale_factor = random.uniform(0.8, 1.2)
            depth_np = depth_np * scale_factor
        
        # Random depth noise
        if random.random() < 0.3:
            noise = np.random.normal(0, 5, depth_np.shape)
            depth_np = np.clip(depth_np + noise, 0, 255)
        
        # Random depth blur
        if random.random() < 0.2:
            depth_np = cv2.GaussianBlur(depth_np, (3, 3), 0)
        
        return torch.tensor(depth_np) if isinstance(depth_image, torch.Tensor) else Image.fromarray(depth_np.astype(np.uint8))

class DualModalAugmentation:
    """
    Augmentation for both RGB and depth images with consistency
    """
    
    def __init__(self, image_size=(224, 224), is_training=True):
        self.rgb_transforms = RobustTransforms(image_size, is_training)
        self.depth_augmentation = DepthAugmentation()
        
    def __call__(self, rgb_image, depth_image):
        # Apply consistent geometric transforms to both
        if self.rgb_transforms.is_training:
            # Random rotation
            angle = random.uniform(-10, 10)
            rgb_image = F.rotate(rgb_image, angle, fill=0)
            depth_image = F.rotate(depth_image, angle, fill=0)
            
            # Random horizontal flip
            if random.random() < 0.5:
                rgb_image = F.hflip(rgb_image)
                depth_image = F.hflip(depth_image)
        
        # Apply RGB-specific augmentation
        rgb_tensor = self.rgb_transforms.get_transforms()(rgb_image)
        
        # Apply depth-specific augmentation
        depth_tensor = self.depth_augmentation(depth_image)
        
        return rgb_tensor, depth_tensor
