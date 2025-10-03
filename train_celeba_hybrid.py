import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from pathlib import Path
import time
import matplotlib.pyplot as plt


# Import our models and data
from data.celeba_generator import create_celeba_dataloaders
from models.hybrid_attention_model import HybridAttentionFaceRecognitionModel


class CelebAHybridTrainer:
    def __init__(self, batch_size=32, learning_rate=0.001, device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        
        print(f" CelebA Hybrid Attention Trainer")
        print(f"    Batch Size: {batch_size}")
        print(f"    Learning Rate: {learning_rate}")
        print(f"    Device: {self.device}")
        
        # Create dataloaders
        self.train_loader, self.val_loader, self.num_classes = create_celeba_dataloaders(
            batch_size=batch_size, num_workers=4
        )
        
        # Initialize Full Hybrid Attention Model
        self.model = HybridAttentionFaceRecognitionModel(num_classes=self.num_classes)
        print(f"    Using Full Hybrid Attention Model")
        
        self.model.to(self.device)
        
        # Loss and optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=1e-4
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=50, eta_min=1e-6
        )
        
        # Setup logging
        self.log_dir = f"logs/celeba_full_{int(time.time())}"
        self.writer = SummaryWriter(self.log_dir)
        
        # Create checkpoint directory
        self.checkpoint_dir = Path("checkpoints")
        self.checkpoint_dir.mkdir(exist_ok=True)
        
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        self.best_val_acc = 0.0
        
        print(f"    Dataset: {len(self.train_loader):,} train | {len(self.val_loader):,} val batches")
        print(f"    Classes: {self.num_classes}")
    
    def load_checkpoint(self, checkpoint_path=None):
        """Load checkpoint to resume training"""
        if checkpoint_path is None:
            checkpoint_path = self.checkpoint_dir / f"celeba_full_latest.pt"
        
        if not checkpoint_path.exists():
            print(f" No checkpoint found at {checkpoint_path}")
            return 0, 0.0
        
        print(f" Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load model and optimizer states
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Load training history
        start_epoch = checkpoint['epoch']
        self.best_val_acc = checkpoint['best_val_acc']
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.val_accuracies = checkpoint.get('val_accuracies', [])
        
        print(f" Loaded checkpoint - Epoch: {start_epoch}, Best Val Acc: {self.best_val_acc:.2f}%")
        return start_epoch, self.best_val_acc
    
    def save_checkpoint(self, epoch, val_acc, is_best=False):
        """Save training checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_acc': self.best_val_acc,
            'val_acc': val_acc,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies,
        }
        
        # Save latest checkpoint
        latest_path = self.checkpoint_dir / f"celeba_full_latest.pt"
        torch.save(checkpoint, latest_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / f"celeba_full_best.pt"
            torch.save(checkpoint, best_path)
            print(f" Saved best checkpoint: {val_acc:.2f}% accuracy")
    
    def train_epoch(self, epoch):
        """Train one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        
        for batch_idx, (rgb_batch, depth_batch, labels) in enumerate(pbar):
            rgb_batch = rgb_batch.to(self.device)
            depth_batch = depth_batch.to(self.device) 
            labels = labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(rgb_batch, depth_batch)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            acc = 100. * correct / total
            pbar.set_postfix({
                'Loss': f'{running_loss/(batch_idx+1):.3f}',
                'Acc': f'{acc:.2f}%'
            })
            
            # Log to tensorboard every 100 batches
            if batch_idx % 100 == 0:
                global_step = epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar('train/loss', loss.item(), global_step)
                self.writer.add_scalar('train/accuracy', acc, global_step)
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        self.train_losses.append(epoch_loss)
        return epoch_loss, epoch_acc
    
    def validate(self, epoch):
        """Validate model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for rgb_batch, depth_batch, labels in tqdm(self.val_loader, desc='Validation'):
                rgb_batch = rgb_batch.to(self.device)
                depth_batch = depth_batch.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(rgb_batch, depth_batch)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        val_loss = running_loss / len(self.val_loader)
        val_acc = 100. * correct / total
        
        self.val_losses.append(val_loss)
        self.val_accuracies.append(val_acc)
        
        # Log to tensorboard
        self.writer.add_scalar('val/loss', val_loss, epoch)
        self.writer.add_scalar('val/accuracy', val_acc, epoch)
        
        return val_loss, val_acc
    
    def train(self, num_epochs=25, resume=True):
        """Main training loop with resume capability"""
        print(f"\n Starting CelebA Full Hybrid Training")
        print(f"    Epochs: {num_epochs}")
        print(f"    Resume: {resume}")
        print("-" * 50)
        
        start_epoch = 0
        if resume:
            start_epoch, _ = self.load_checkpoint()
        
        for epoch in range(start_epoch, num_epochs):
            print(f'\n Epoch {epoch+1}/{num_epochs}')
            
            # Train
            train_loss, train_acc = self.train_epoch(epoch + 1)
            
            # Validate
            val_loss, val_acc = self.validate(epoch + 1)
            
            # Update scheduler
            self.scheduler.step()
            
            # Check if best model
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
            
            # Save checkpoint
            self.save_checkpoint(epoch + 1, val_acc, is_best)
            
            # Print epoch results
            print(f' Results:')
            print(f'   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%')
            print(f'   Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%')
            print(f'   Best Val Acc: {self.best_val_acc:.2f}%')
            print(f'   LR: {self.optimizer.param_groups[0]["lr"]:.2e}')
        
        print(f"\n Training Complete!")
        print(f"    Best Validation Accuracy: {self.best_val_acc:.2f}%")
        
        # Save training curves
        self.plot_training_curves()
        
        return self.best_val_acc
    
    def plot_training_curves(self):
        """Plot and save training curves"""
        plt.figure(figsize=(15, 5))
        
        # Loss curves
        plt.subplot(1, 3, 1)
        plt.plot(self.train_losses, label='Train Loss', color='blue')
        plt.plot(self.val_losses, label='Val Loss', color='red')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        # Accuracy curve
        plt.subplot(1, 3, 2)
        plt.plot(self.val_accuracies, label='Val Accuracy', color='green')
        plt.title('Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True)
        
        # Learning rate curve
        plt.subplot(1, 3, 3)
        epochs = range(1, len(self.train_losses) + 1)
        lrs = [self.scheduler.get_last_lr()[0] for _ in epochs]  # Approximate
        plt.plot(epochs, lrs, label='Learning Rate', color='orange')
        plt.title('Learning Rate Schedule')
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.legend()
        plt.grid(True)
        plt.yscale('log')
        
        plt.tight_layout()
        plt.savefig(self.checkpoint_dir / 'celeba_full_training_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f" Training curves saved to {self.checkpoint_dir / 'celeba_full_training_curves.png'}")


def main():
    print(" CELEBA HYBRID ATTENTION TRAINING")
    print("="*50)
    
    # Configuration - Optimized for Full Hybrid Model  
    config = {
        'batch_size': 30,      # User's suggestion - good balance!
        'learning_rate': 0.0005,  # Slightly lower LR cho stability
        'num_epochs': 25       # Reduced epochs với better batch size
    }
    
    print(" Configuration:")
    for key, value in config.items():
        print(f"   {key}: {value}")
    
    # Create trainer
    trainer = CelebAHybridTrainer(
        batch_size=config['batch_size'],
        learning_rate=config['learning_rate']
    )
    
    # Start training
    best_accuracy = trainer.train(num_epochs=config['num_epochs'])
    
    print(f"\n FINAL RESULTS:")
    print(f"    Best Validation Accuracy: {best_accuracy:.2f}%")
    print(f"    CelebA Hybrid Attention Training Complete!")


if __name__ == "__main__":
    main()