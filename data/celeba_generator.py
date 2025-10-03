"""
CelebA Dataset Generator with Depth Processing
Xử lý 202,599 images từ CelebA dataset
"""
import os
import pandas as pd
from pathlib import Path
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm
import numpy as np
from typing import List, Tuple, Dict

class CelebADatasetGenerator:
    def __init__(self, base_path: str = "Celeb-reg"):
        # Convert relative path to absolute
        current_dir = Path.cwd()
        self.base_path = current_dir / base_path
        self.img_path = self.base_path / "img_align_celeba"
        self.depth_path = self.base_path / "depth_celeba"
        
        print(f"Base path: {self.base_path}")
        
        # Load CSV files
        self.partition_df = pd.read_csv(self.base_path / "list_eval_partition.csv")
        
        print(f" CelebA Dataset Loaded:")
        print(f"    Total Images: {len(self.partition_df):,}")
        print(f"    Image Path: {self.img_path}")
        print(f"    Depth Path: {self.depth_path}")
        
        # Check if depth directory exists
        if not self.depth_path.exists():
            print(f"    Depth directory not found. Sẽ tạo: {self.depth_path}")
            self.depth_path.mkdir(parents=True, exist_ok=True)
    
    def get_partition_split(self) -> Dict[str, List[str]]:
        """
        Chia dataset theo partition official của CelebA:
        - 0: Train (162,770 images)
        - 1: Validation (19,867 images) 
        - 2: Test (19,962 images)
        """
        splits = {
            'train': [],
            'val': [],
            'test': []
        }
        
        for _, row in self.partition_df.iterrows():
            image_id = row['image_id']
            partition = row['partition']
            
            if partition == 0:
                splits['train'].append(image_id)
            elif partition == 1:
                splits['val'].append(image_id)
            elif partition == 2:
                splits['test'].append(image_id)
        
        print(f" Dataset Split:")
        print(f"    Train: {len(splits['train']):,} images")
        print(f"    Validation: {len(splits['val']):,} images")
        print(f"    Test: {len(splits['test']):,} images")
        
        return splits
    
    def generate_identity_labels(self, splits: Dict[str, List[str]]) -> Dict[str, int]:
        """
        Generate synthetic identity labels cho face recognition
        Vì CelebA không có identity labels, ta sẽ tạo unique ID cho mỗi image
        Hoặc dùng attributes để group similar faces
        """
        print(" Generating Identity Labels...")
        
        image_to_label = {}
        current_label = 0
        
        # Strategy 1: Mỗi image là một identity (202K classes)
        # Không practical cho face recognition
        
        # Strategy 2: Group theo attributes similarity
        # Load attributes
        try:
            attr_df = pd.read_csv(self.base_path / "list_attr_celeba.csv")
            print(f"    Attributes loaded: {attr_df.shape}")
            
            # Sử dụng một subset của attributes để tạo groups
            # Key attributes for grouping similar faces
            key_attrs = [
                'Male', 'Young', 'Smiling', 'Eyeglasses', 
                'Bald', 'Mustache', 'Goatee', 'Black_Hair', 
                'Blond_Hair', 'Brown_Hair', 'Gray_Hair'
            ]
            
            # Create signature for each image based on key attributes
            signatures = {}
            label_count = 0
            
            for _, row in tqdm(attr_df.iterrows(), total=len(attr_df), desc="Creating identity groups"):
                image_id = row['image_id']
                
                # Create binary signature from key attributes
                signature = tuple([
                    1 if row.get(attr, -1) == 1 else 0 
                    for attr in key_attrs
                ])
                
                # Map signature to label
                if signature not in signatures:
                    signatures[signature] = label_count
                    label_count += 1
                
                image_to_label[image_id] = signatures[signature]
            
            print(f"    Created {label_count} identity groups from attributes")
            
        except Exception as e:
            print(f"    Error loading attributes: {e}")
            print("    Falling back to simple numbering...")
            
            # Fallback: Sequential numbering (not ideal but workable)
            for split_name, image_list in splits.items():
                for image_id in image_list:
                    image_to_label[image_id] = current_label
                    current_label += 1
        
        return image_to_label
    
    def save_splits_and_labels(self, splits: Dict[str, List[str]], 
                               image_to_label: Dict[str, int]):
        """Save splits và labels to CSV files"""
        save_dir = self.base_path / "processed"
        save_dir.mkdir(exist_ok=True)
        
        # Save each split with labels
        for split_name, image_list in splits.items():
            split_data = []
            for image_id in image_list:
                split_data.append({
                    'image_id': image_id,
                    'label': image_to_label[image_id],
                    'rgb_path': str(self.img_path.absolute() / image_id),
                    'depth_path': str(self.depth_path.absolute() / image_id)
                })
            
            split_df = pd.DataFrame(split_data)
            save_path = save_dir / f"{split_name}.csv"
            split_df.to_csv(save_path, index=False)
            print(f" Saved {split_name}: {len(split_df):,} samples to {save_path}")
        
        # Save label mapping
        label_df = pd.DataFrame([
            {'image_id': img_id, 'label': label} 
            for img_id, label in image_to_label.items()
        ])
        label_path = save_dir / "image_labels.csv"
        label_df.to_csv(label_path, index=False)
        print(f" Saved label mapping: {len(label_df):,} images to {label_path}")
        
        return save_dir


class CelebADataset(Dataset):
    def __init__(self, csv_path: str, transform=None, use_depth: bool = True):
        self.data_df = pd.read_csv(csv_path)
        self.transform = transform
        self.use_depth = use_depth

        # ✅ Tạo depth_transform 1 lần, dùng lại cho mọi sample
        self.depth_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ]) if use_depth else None

        print(f" CelebA Dataset initialized:")
        print(f"    CSV: {csv_path}")
        print(f"    Samples: {len(self.data_df):,}")
        print(f"    Classes: {self.data_df['label'].nunique():,}")
        print(f"    Use Depth: {use_depth}")

    def __getitem__(self, idx):
        row = self.data_df.iloc[idx]
        rgb_image = Image.open(row['rgb_path']).convert('RGB')

        # Depth
        if self.use_depth:
            if os.path.exists(row['depth_path']):
                depth_image = Image.open(row['depth_path']).convert('L')
            else:
                depth_image = self._generate_depth(rgb_image)

        # ✅ Áp dụng transform (dùng sẵn depth_transform)
        if self.transform:
            rgb_image = self.transform(rgb_image)
        if self.use_depth:
            depth_image = self.depth_transform(depth_image)

        label = row['label']
        return (rgb_image, depth_image, label) if self.use_depth else (rgb_image, label)
    
    def __len__(self):
        return len(self.data_df)


def create_celeba_dataloaders(batch_size: int = 32, num_workers: int = 4,
                              pin_memory: bool = True,
                              persistent_workers: bool = True,
                              prefetch_factor: int = 4) -> tuple:
    """Create train and validation dataloaders for CelebA"""
    
    # Standard transforms for face recognition
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Dataset paths
    current_dir = Path.cwd()
    base_path = current_dir / "Celeb-reg" / "processed"
    train_csv = base_path / "train.csv"
    val_csv = base_path / "val.csv"
    
    print(f"Loading data from: {base_path}")
    
    # Create datasets
    train_dataset = CelebADataset(train_csv, transform=train_transform, use_depth=True)
    val_dataset = CelebADataset(val_csv, transform=val_transform, use_depth=True)
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
    pin_memory=pin_memory,
    persistent_workers=persistent_workers if num_workers > 0 else False,
    prefetch_factor=prefetch_factor if num_workers > 0 else None,
    )

    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=4 if num_workers > 0 else None,
    )
    
    # Calculate num_classes từ cả train và val để tránh CUDA assertion
    train_max_label = train_dataset.data_df['label'].max()
    val_max_label = val_dataset.data_df['label'].max()
    num_classes = max(train_max_label, val_max_label) + 1  # +1 vì labels start từ 0
    
    print(f" DataLoaders Created:")
    print(f"    Train: {len(train_loader):,} batches ({len(train_dataset):,} samples)")
    print(f"    Val: {len(val_loader):,} batches ({len(val_dataset):,} samples)")
    print(f"    Classes: {num_classes:,} (max_label: {max(train_max_label, val_max_label)})")
    
    return train_loader, val_loader, num_classes


if __name__ == "__main__":
    print(" SETTING UP CELEBA DATASET")
    print("="*50)
    
    # Initialize generator
    generator = CelebADatasetGenerator()
    
    # Get partition splits
    splits = generator.get_partition_split()
    
    # Generate identity labels
    image_to_label = generator.generate_identity_labels(splits)
    
    # Save processed data
    save_dir = generator.save_splits_and_labels(splits, image_to_label)
    
    print(f"\n CELEBA SETUP COMPLETE!")
    print(f" Processed data saved to: {save_dir}")
    print(f" Ready to train Hybrid Attention Model!")