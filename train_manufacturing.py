"""Train models for manufacturing process prediction."""
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import torch

from train import TrainingConfig, MLPNetwork, ModelTrainer
from training_monitor import TrainingMonitor
from torch.utils.data import Dataset, DataLoader, random_split

logger = logging.getLogger(__name__)


class ManufacturingDataProcessor:
    """Process manufacturing data with domain knowledge."""
    
    # Column ranges based on your description
    COL_RANGES = {
        'timestamp': (0, 1),
        'ambient': (1, 3),
        'machine1_raw': (3, 7),
        'machine1_process': (7, 15),
        'machine2_raw': (15, 19),
        'machine2_process': (19, 27),
        'machine3_raw': (27, 31),
        'machine3_process': (31, 39),
        'combiner': (39, 42),
        'primary_output': (42, 72),  # 15 measurements + 15 setpoints
        'machine4_process': (72, 79),
        'machine5_process': (79, 86),
        'secondary_output': (86, 116)  # 15 measurements + 15 setpoints
    }
    
    def __init__(self, csv_path: str):
        """
        Initialize processor with manufacturing data.
        
        Args:
            csv_path: Path to manufacturing data CSV
        """
        logger.info(f"Loading manufacturing data from {csv_path}")
        self.df = pd.read_csv(csv_path)
        
        # Clean column names
        self.df.columns = self.df.columns.str.strip()
        
        logger.info(f"Loaded {len(self.df)} samples with {len(self.df.columns)} columns")
        
        # Identify measurement and setpoint columns
        self._identify_columns()
    
    def _identify_columns(self):
        """Identify measurement and setpoint columns."""
        all_cols = self.df.columns.tolist()
        
        # Find primary output columns
        primary_start, primary_end = self.COL_RANGES['primary_output']
        self.primary_cols = all_cols[primary_start:primary_end]
        
        # Separate into setpoints and actuals
        self.primary_setpoints = [c for c in self.primary_cols if 'setpoint' in c.lower()]
        self.primary_actuals = [c for c in self.primary_cols if 'actual' in c.lower() and '.c.' in c.lower()]
        
        # Find secondary output columns
        secondary_start, secondary_end = self.COL_RANGES['secondary_output']
        self.secondary_cols = all_cols[secondary_start:secondary_end]
        
        self.secondary_setpoints = [c for c in self.secondary_cols if 'setpoint' in c.lower()]
        self.secondary_actuals = [c for c in self.secondary_cols if 'actual' in c.lower() and '.c.' in c.lower()]
        
        logger.info(f"Found {len(self.primary_actuals)} primary controlled measurements")
        logger.info(f"Found {len(self.secondary_actuals)} secondary controlled measurements")
        
        # Get feature columns (everything before primary output)
        _, feature_end = self.COL_RANGES['combiner']
        self.feature_cols = all_cols[1:feature_end]  # Skip timestamp
        
        logger.info(f"Using {len(self.feature_cols)} input features")
    
    def get_recommended_target(self) -> str:
        """Get recommended target column (first primary controlled measurement)."""
        if self.primary_actuals:
            recommended = self.primary_actuals[0]
            logger.info(f"Recommended target: {recommended}")
            return recommended
        else:
            raise ValueError("No primary controlled measurements found!")
    
    def get_all_primary_targets(self) -> List[str]:
        """Get all primary measurement targets."""
        return self.primary_actuals
    
    def get_all_secondary_targets(self) -> List[str]:
        """Get all secondary measurement targets."""
        return self.secondary_actuals
    
    def prepare_data_for_target(
        self, 
        target_col: str,
        include_setpoint: bool = True
    ) -> Tuple[List[str], str]:
        """
        Prepare feature and target columns for training.
        
        Args:
            target_col: Target column to predict
            include_setpoint: Whether to include setpoint as a feature
            
        Returns:
            Tuple of (feature_columns, target_column)
        """
        features = self.feature_cols.copy()
        
        # Add corresponding setpoint as feature if available
        if include_setpoint:
            # Find setpoint for this actual measurement
            setpoint_name = target_col.replace('.Actual', '.Setpoint')
            if setpoint_name in self.df.columns:
                features.append(setpoint_name)
                logger.info(f"Added setpoint as feature: {setpoint_name}")
        
        return features, target_col
    
    def get_data_summary(self) -> Dict[str, Any]:
        """Get summary of the dataset."""
        return {
            'total_samples': len(self.df),
            'total_features': len(self.feature_cols),
            'primary_targets': len(self.primary_actuals),
            'secondary_targets': len(self.secondary_actuals),
            'recommended_target': self.get_recommended_target(),
            'primary_target_columns': self.primary_actuals,
            'secondary_target_columns': self.secondary_actuals
        }


class ManufacturingDataset(Dataset):
    """PyTorch Dataset for manufacturing data."""
    
    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str,
        normalize: bool = True
    ):
        """
        Initialize dataset.
        
        Args:
            df: DataFrame with data
            feature_cols: List of feature column names
            target_col: Target column name
            normalize: Whether to normalize features
        """
        self.feature_cols = feature_cols
        self.target_col = target_col
        
        # Extract data
        self.features = df[feature_cols].values.astype(np.float32)
        self.targets = df[target_col].values.astype(np.float32).reshape(-1, 1)
        
        # Handle missing values
        self.features = np.nan_to_num(self.features, nan=0.0)
        self.targets = np.nan_to_num(self.targets, nan=0.0)
        
        # Normalize features
        if normalize:
            self.feature_mean = np.nanmean(self.features, axis=0)
            self.feature_std = np.nanstd(self.features, axis=0) + 1e-8
            self.features = (self.features - self.feature_mean) / self.feature_std
            
            self.target_mean = np.nanmean(self.targets)
            self.target_std = np.nanstd(self.targets) + 1e-8
            self.targets = (self.targets - self.target_mean) / self.target_std
        
        logger.info(f"Dataset initialized: {len(self.features)} samples")
        logger.info(f"Features shape: {self.features.shape}")
        logger.info(f"Target range: [{self.targets.min():.3f}, {self.targets.max():.3f}]")
    
    def __len__(self) -> int:
        return len(self.features)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.features[idx]),
            torch.from_numpy(self.targets[idx])
        )


def train_manufacturing_model(
    csv_path: str,
    target_col: Optional[str] = None,
    model_name: Optional[str] = None,
    config: Optional[TrainingConfig] = None,
    monitor: Optional[TrainingMonitor] = None
) -> Dict[str, Any]:
    """
    Train a model for manufacturing process prediction.
    
    Args:
        csv_path: Path to manufacturing data CSV
        target_col: Target column to predict (if None, uses recommended)
        model_name: Name for this model
        config: Training configuration
        monitor: Training monitor instance
        
    Returns:
        Training summary
    """
    # Process data
    processor = ManufacturingDataProcessor(csv_path)
    
    # Get data summary
    summary = processor.get_data_summary()
    logger.info("Data Summary:")
    for key, value in summary.items():
        logger.info(f"  {key}: {value}")
    
    # Use recommended target if not specified
    if target_col is None:
        target_col = processor.get_recommended_target()
        logger.info(f"Using recommended target: {target_col}")
    
    # Prepare features and target
    feature_cols, target_col = processor.prepare_data_for_target(
        target_col, 
        include_setpoint=True
    )
    
    # Create model name if not provided
    if model_name is None:
        # Clean target name for model name
        clean_name = target_col.replace('.', '_').replace(' ', '_')
        model_name = f"mfg_model_{clean_name}"
    
    # Create default config if not provided
    if config is None:
        config = TrainingConfig(
            model_name=model_name,
            input_size=len(feature_cols),
            hidden_sizes=[128, 64, 32],
            output_size=1,
            learning_rate=0.001,
            batch_size=64,
            epochs=100,
            early_stopping_patience=15
        )
    else:
        config.model_name = model_name
        config.input_size = len(feature_cols)
        config.output_size = 1
    
    # Create monitor if not provided
    if monitor is None:
        monitor = TrainingMonitor(
            db_path="manufacturing_training.db",
            enable_tensorboard=True,
            tensorboard_dir="runs_manufacturing"
        )
    
    # Create dataset
    dataset = ManufacturingDataset(
        processor.df,
        feature_cols,
        target_col,
        normalize=True
    )
    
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
    
    # Log dataset stats
    dataset_stats = {
        'num_samples': len(dataset),
        'num_features': len(feature_cols),
        'target_column': target_col,
        'train_samples': train_size,
        'val_samples': val_size
    }
    monitor.log_dataset_stats(model_name, dataset_stats)
    
    # Train model
    trainer = ModelTrainer(config, train_loader, val_loader, monitor)
    training_summary = trainer.train()
    
    return training_summary


def train_all_primary_targets(
    csv_path: str,
    max_parallel: int = 4,
    base_config: Optional[TrainingConfig] = None
):
    """
    Train models for all primary targets in parallel.
    
    Args:
        csv_path: Path to manufacturing data CSV
        max_parallel: Maximum parallel training jobs
        base_config: Base configuration to use for all models
    """
    from train_parallel import ParallelTrainer
    
    # Process data to get all targets
    processor = ManufacturingDataProcessor(csv_path)
    targets = processor.get_all_primary_targets()
    
    logger.info(f"Training models for {len(targets)} primary targets")
    
    # Initialize monitor
    monitor = TrainingMonitor(
        db_path="manufacturing_training.db",
        enable_tensorboard=True,
        tensorboard_dir="runs_manufacturing"
    )
    
    # Create configurations for each target
    model_configs = []
    for i, target in enumerate(targets):
        clean_name = target.replace('.', '_').replace(' ', '_')
        model_name = f"primary_target_{i:02d}_{clean_name}"
        
        # Get feature columns for this target
        feature_cols, _ = processor.prepare_data_for_target(target)
        
        config_dict = {
            'model_name': model_name,
            'input_size': len(feature_cols),
            'hidden_sizes': [128, 64, 32],
            'output_size': 1,
            'learning_rate': 0.001,
            'batch_size': 64,
            'epochs': 100
        }
        
        if base_config:
            config_dict.update(vars(base_config))
            config_dict['model_name'] = model_name
        
        model_configs.append(config_dict)
    
    # This would need modification to ParallelTrainer to support
    # different targets per model - for now, train sequentially
    logger.info("Training models sequentially...")
    
    results = []
    for target in targets:
        try:
            result = train_manufacturing_model(
                csv_path=csv_path,
                target_col=target,
                monitor=monitor
            )
            results.append(result)
        except Exception as e:
            logger.error(f"Failed to train model for {target}: {e}")
    
    # Print summary
    monitor.print_summary()
    
    return results


def main():
    """Example usage."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Path to your manufacturing data
    csv_path = "data/manufacturing_data.csv"
    
    # Option 1: Train on recommended target (first primary controlled measurement)
    logger.info("="*80)
    logger.info("Training on recommended target...")
    logger.info("="*80)
    
    result = train_manufacturing_model(
        csv_path=csv_path,
        target_col=None,  # Will use recommended
        model_name="manufacturing_primary_first"
    )
    
    logger.info(f"Training completed: {result}")
    
    # Option 2: Train on specific target
    # result = train_manufacturing_model(
    #     csv_path=csv_path,
    #     target_col="Stage1.Output.Zone1.C.Actual",  # Your actual column name
    #     model_name="manufacturing_zone1"
    # )
    
    # Option 3: Train on all primary targets
    # train_all_primary_targets(csv_path=csv_path)


if __name__ == "__main__":
    main()