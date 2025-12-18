"""PyTorch model training with comprehensive monitoring."""
import logging
import time
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import numpy as np

from training_monitor import TrainingMonitor, TrainingMetrics

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for model training."""
    model_name: str
    input_size: int = 2
    hidden_sizes: List[int] = None
    output_size: int = 1
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 100
    validation_split: float = 0.2
    early_stopping_patience: int = 10
    checkpoint_dir: str = "checkpoints"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    def __post_init__(self):
        if self.hidden_sizes is None:
            self.hidden_sizes = [64, 32]


class CSVDataset(Dataset):
    """Custom Dataset for CSV data."""
    
    def __init__(self, csv_path: str, feature_cols: List[str], target_col: str):
        """
        Initialize dataset from CSV.
        
        Args:
            csv_path: Path to CSV file
            feature_cols: List of feature column names
            target_col: Target column name
        """
        logger.info(f"Loading dataset from {csv_path}")
        self.df = pd.read_csv(csv_path)
        
        # Strip whitespace from column names
        self.df.columns = self.df.columns.str.strip()
        
        # Extract features and targets
        self.features = self.df[feature_cols].values.astype(np.float32)
        self.targets = self.df[target_col].values.astype(np.float32).reshape(-1, 1)
        
        logger.info(f"Loaded {len(self.df)} samples with {len(feature_cols)} features")
    
    def __len__(self) -> int:
        return len(self.features)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.features[idx]),
            torch.from_numpy(self.targets[idx])
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """Get dataset statistics."""
        return {
            'num_samples': len(self.df),
            'num_features': self.features.shape[1],
            'feature_means': self.features.mean(axis=0).tolist(),
            'feature_stds': self.features.std(axis=0).tolist(),
            'target_mean': float(self.targets.mean()),
            'target_std': float(self.targets.std())
        }


class MLPNetwork(nn.Module):
    """Multi-layer perceptron network."""
    
    def __init__(self, input_size: int, hidden_sizes: List[int], output_size: int):
        """
        Initialize MLP network.
        
        Args:
            input_size: Number of input features
            hidden_sizes: List of hidden layer sizes
            output_size: Number of output units
        """
        super().__init__()
        
        layers = []
        prev_size = input_size
        
        # Hidden layers
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, output_size))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize network weights."""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class ModelTrainer:
    """Handles model training with monitoring."""
    
    def __init__(
        self,
        config: TrainingConfig,
        train_loader: DataLoader,
        val_loader: DataLoader,
        monitor: TrainingMonitor
    ):
        """
        Initialize trainer.
        
        Args:
            config: Training configuration
            train_loader: Training data loader
            val_loader: Validation data loader
            monitor: Training monitor instance
        """
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.monitor = monitor
        
        # Initialize model
        self.model = MLPNetwork(
            config.input_size,
            config.hidden_sizes,
            config.output_size
        ).to(config.device)
        
        # Loss and optimizer
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=config.learning_rate)
        
        # Training state
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.training_start_time = None
        
        # Create checkpoint directory
        self.checkpoint_dir = Path(config.checkpoint_dir) / config.model_name
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized trainer for {config.model_name} on {config.device}")
        logger.info(f"Model architecture: {config.input_size} -> {config.hidden_sizes} -> {config.output_size}")
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (features, targets) in enumerate(self.train_loader):
            features = features.to(self.config.device)
            targets = targets.to(self.config.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(features)
            loss = self.criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        return {'train_loss': avg_loss}
    
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for features, targets in self.val_loader:
                features = features.to(self.config.device)
                targets = targets.to(self.config.device)
                
                outputs = self.model(features)
                loss = self.criterion(outputs, targets)
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        return {'val_loss': avg_loss}
    
    def save_checkpoint(self, epoch: int, metrics: Dict[str, float]):
        """Save model checkpoint."""
        checkpoint_path = self.checkpoint_dir / f"epoch_{epoch}.pt"
        
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'config': asdict(self.config)
        }, checkpoint_path)
        
        logger.info(f"Saved checkpoint: {checkpoint_path}")
    
    def save_best_model(self):
        """Save the best model."""
        best_model_path = self.checkpoint_dir / "best_model.pt"
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': asdict(self.config)
        }, best_model_path)
        
        logger.info(f"Saved best model: {best_model_path}")
    
    def should_stop_early(self, val_loss: float) -> bool:
        """Check if training should stop early."""
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.patience_counter = 0
            self.save_best_model()
            return False
        else:
            self.patience_counter += 1
            if self.patience_counter >= self.config.early_stopping_patience:
                logger.info(f"Early stopping triggered after {self.patience_counter} epochs without improvement")
                return True
            return False
    
    def train(self) -> Dict[str, Any]:
        """
        Main training loop.
        
        Returns:
            Training summary dictionary
        """
        logger.info(f"Starting training for {self.config.model_name}")
        self.training_start_time = time.time()
        
        # Start monitoring
        self.monitor.start_training(
            self.config.model_name,
            asdict(self.config)
        )
        
        try:
            for epoch in range(1, self.config.epochs + 1):
                epoch_start = time.time()
                
                # Train and validate
                train_metrics = self.train_epoch(epoch)
                val_metrics = self.validate()
                
                # Combine metrics
                metrics = {
                    **train_metrics,
                    **val_metrics,
                    'epoch_time': time.time() - epoch_start,
                    'learning_rate': self.config.learning_rate
                }
                
                # Update monitor
                self.monitor.log_epoch(
                    self.config.model_name,
                    epoch,
                    metrics
                )
                
                # Log progress
                logger.info(
                    f"[{self.config.model_name}] Epoch {epoch}/{self.config.epochs} - "
                    f"Train Loss: {train_metrics['train_loss']:.6f}, "
                    f"Val Loss: {val_metrics['val_loss']:.6f}"
                )
                
                # Save periodic checkpoint
                if epoch % 10 == 0:
                    self.save_checkpoint(epoch, metrics)
                
                # Early stopping check
                if self.should_stop_early(val_metrics['val_loss']):
                    break
            
            # Training completed
            total_time = time.time() - self.training_start_time
            final_metrics = {
                'best_val_loss': self.best_val_loss,
                'total_epochs': epoch,
                'total_time': total_time,
                'avg_epoch_time': total_time / epoch
            }
            
            self.monitor.complete_training(
                self.config.model_name,
                final_metrics
            )
            
            logger.info(
                f"Training completed for {self.config.model_name} - "
                f"Best Val Loss: {self.best_val_loss:.6f}, "
                f"Total Time: {total_time:.2f}s"
            )
            
            return final_metrics
            
        except Exception as e:
            logger.error(f"Training failed for {self.config.model_name}: {e}", exc_info=True)
            self.monitor.fail_training(self.config.model_name, str(e))
            raise


def train_single_model(
    model_name: str,
    csv_path: str,
    feature_cols: List[str],
    target_col: str,
    monitor: TrainingMonitor,
    config: Optional[TrainingConfig] = None
) -> Dict[str, Any]:
    """
    Train a single model.
    
    Args:
        model_name: Name for this model
        csv_path: Path to training data CSV
        feature_cols: List of feature column names
        target_col: Target column name
        monitor: Training monitor instance
        config: Optional training configuration
        
    Returns:
        Training summary
    """
    # Default config
    if config is None:
        config = TrainingConfig(model_name=model_name)
    else:
        config.model_name = model_name
    
    # Load dataset
    dataset = CSVDataset(csv_path, feature_cols, target_col)
    
    # Log dataset stats
    monitor.log_dataset_stats(model_name, dataset.get_stats())
    
    # Split into train/val
    val_size = int(len(dataset) * config.validation_split)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=2
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=2
    )
    
    # Train model
    trainer = ModelTrainer(config, train_loader, val_loader, monitor)
    summary = trainer.train()
    
    return summary


def main():
    """Example usage."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Initialize monitor
    monitor = TrainingMonitor(
        db_path="training_runs.db",
        enable_tensorboard=True,
        tensorboard_dir="runs"
    )
    
    # Example: Train a single model
    summary = train_single_model(
        model_name="mlp_model_v1",
        csv_path="data/training_data.csv",
        feature_cols=["feature1", "feature2"],
        target_col="target",
        monitor=monitor
    )
    
    print(f"Training completed: {summary}")
    
    # Get model status
    status = monitor.get_model_status("mlp_model_v1")
    print(f"Model status: {status}")


if __name__ == "__main__":
    main()