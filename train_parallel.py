"""Train multiple models in parallel with comprehensive monitoring."""
import logging
import threading
import queue
import time
from typing import List, Dict, Any, Optional
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import itertools

from train import train_single_model, TrainingConfig
from training_monitor import TrainingMonitor

logger = logging.getLogger(__name__)


class ParallelTrainer:
    """Manages parallel training of multiple models."""
    
    def __init__(
        self,
        monitor: TrainingMonitor,
        max_workers: int = 4,
        gpu_count: int = 1
    ):
        """
        Initialize parallel trainer.
        
        Args:
            monitor: Training monitor instance
            max_workers: Maximum number of concurrent training jobs
            gpu_count: Number of available GPUs
        """
        self.monitor = monitor
        self.max_workers = max_workers
        self.gpu_count = gpu_count
        
        # GPU assignment queue
        self.gpu_queue = queue.Queue()
        for i in range(gpu_count):
            self.gpu_queue.put(i)
        
        # Track running jobs
        self.active_jobs = {}
        self.completed_jobs = []
        self.failed_jobs = []
        
        logger.info(f"ParallelTrainer initialized: {max_workers} workers, {gpu_count} GPUs")
    
    def _get_gpu_id(self) -> int:
        """Get available GPU ID."""
        return self.gpu_queue.get()
    
    def _release_gpu_id(self, gpu_id: int):
        """Release GPU back to pool."""
        self.gpu_queue.put(gpu_id)
    
    def train_model_with_gpu(
        self,
        model_name: str,
        csv_path: str,
        feature_cols: List[str],
        target_col: str,
        config: TrainingConfig
    ) -> Dict[str, Any]:
        """
        Train a model with automatic GPU assignment.
        
        Args:
            model_name: Name for the model
            csv_path: Path to training data
            feature_cols: Feature column names
            target_col: Target column name
            config: Training configuration
            
        Returns:
            Training summary
        """
        gpu_id = self._get_gpu_id()
        
        try:
            # Assign GPU
            if self.gpu_count > 0:
                config.device = f"cuda:{gpu_id}"
            
            logger.info(f"Training {model_name} on {config.device}")
            
            # Train the model
            summary = train_single_model(
                model_name=model_name,
                csv_path=csv_path,
                feature_cols=feature_cols,
                target_col=target_col,
                monitor=self.monitor,
                config=config
            )
            
            summary['model_name'] = model_name
            summary['device'] = config.device
            return summary
            
        except Exception as e:
            logger.error(f"Training failed for {model_name}: {e}", exc_info=True)
            return {
                'model_name': model_name,
                'status': 'failed',
                'error': str(e)
            }
        finally:
            self._release_gpu_id(gpu_id)
    
    def train_multiple_models(
        self,
        model_configs: List[Dict[str, Any]],
        csv_path: str,
        feature_cols: List[str],
        target_col: str
    ) -> List[Dict[str, Any]]:
        """
        Train multiple models in parallel.
        
        Args:
            model_configs: List of model configuration dictionaries
            csv_path: Path to training data
            feature_cols: Feature column names
            target_col: Target column name
            
        Returns:
            List of training summaries
        """
        logger.info(f"Starting parallel training of {len(model_configs)} models")
        start_time = time.time()
        
        results = []
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all jobs
            future_to_model = {}
            
            for model_config in model_configs:
                model_name = model_config['model_name']
                config = TrainingConfig(**{k: v for k, v in model_config.items() 
                                          if k != 'model_name'})
                
                future = executor.submit(
                    self.train_model_with_gpu,
                    model_name,
                    csv_path,
                    feature_cols,
                    target_col,
                    config
                )
                future_to_model[future] = model_name
            
            # Collect results as they complete
            for future in as_completed(future_to_model):
                model_name = future_to_model[future]
                try:
                    result = future.result()
                    results.append(result)
                    
                    if result.get('status') == 'failed':
                        self.failed_jobs.append(model_name)
                        logger.error(f"Model {model_name} failed: {result.get('error')}")
                    else:
                        self.completed_jobs.append(model_name)
                        logger.info(
                            f"Model {model_name} completed: "
                            f"Val Loss = {result.get('best_val_loss', 'N/A')}"
                        )
                    
                except Exception as e:
                    logger.error(f"Error collecting result for {model_name}: {e}")
                    self.failed_jobs.append(model_name)
                    results.append({
                        'model_name': model_name,
                        'status': 'failed',
                        'error': str(e)
                    })
        
        total_time = time.time() - start_time
        
        logger.info(
            f"Parallel training completed in {total_time:.2f}s - "
            f"Success: {len(self.completed_jobs)}, Failed: {len(self.failed_jobs)}"
        )
        
        return results


class HyperparameterSearch:
    """Performs hyperparameter search across multiple models."""
    
    def __init__(self, base_config: TrainingConfig):
        """
        Initialize hyperparameter search.
        
        Args:
            base_config: Base configuration to modify
        """
        self.base_config = base_config
    
    def grid_search(
        self,
        param_grid: Dict[str, List[Any]]
    ) -> List[Dict[str, Any]]:
        """
        Generate configurations for grid search.
        
        Args:
            param_grid: Dictionary of parameter names to lists of values
            
        Returns:
            List of configuration dictionaries
        """
        # Get all parameter combinations
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        
        configs = []
        for i, combination in enumerate(itertools.product(*param_values)):
            # Create config dict
            config_dict = {
                'model_name': f"grid_search_{i:03d}",
                **vars(self.base_config)
            }
            
            # Update with current combination
            for param_name, value in zip(param_names, combination):
                config_dict[param_name] = value
            
            configs.append(config_dict)
        
        logger.info(f"Generated {len(configs)} configurations for grid search")
        return configs
    
    def random_search(
        self,
        param_distributions: Dict[str, List[Any]],
        n_iterations: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Generate configurations for random search.
        
        Args:
            param_distributions: Dictionary of parameter names to value lists
            n_iterations: Number of random configurations to generate
            
        Returns:
            List of configuration dictionaries
        """
        import random
        
        configs = []
        for i in range(n_iterations):
            config_dict = {
                'model_name': f"random_search_{i:03d}",
                **vars(self.base_config)
            }
            
            # Randomly sample each parameter
            for param_name, values in param_distributions.items():
                config_dict[param_name] = random.choice(values)
            
            configs.append(config_dict)
        
        logger.info(f"Generated {n_iterations} configurations for random search")
        return configs


def train_100_models_example():
    """Example: Train 100 models with different hyperparameters."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('parallel_training.log'),
            logging.StreamHandler()
        ]
    )
    
    # Initialize monitor
    monitor = TrainingMonitor(
        db_path="training_runs.db",
        enable_tensorboard=True,
        tensorboard_dir="runs"
    )
    
    # Base configuration
    base_config = TrainingConfig(
        model_name="base",
        input_size=2,
        output_size=1,
        epochs=50,
        batch_size=32
    )
    
    # Define hyperparameter search space
    param_grid = {
        'learning_rate': [0.001, 0.0001, 0.00001],
        'hidden_sizes': [
            [32],
            [64],
            [32, 16],
            [64, 32],
            [128, 64],
            [64, 32, 16]
        ],
        'batch_size': [16, 32, 64]
    }
    
    # Generate configurations
    search = HyperparameterSearch(base_config)
    configs = search.grid_search(param_grid)
    
    logger.info(f"Generated {len(configs)} model configurations")
    
    # Initialize parallel trainer (adjust workers based on your system)
    trainer = ParallelTrainer(
        monitor=monitor,
        max_workers=4,  # Train 4 models concurrently
        gpu_count=1     # Adjust based on available GPUs
    )
    
    # Train all models
    results = trainer.train_multiple_models(
        model_configs=configs,
        csv_path="data/training_data.csv",
        feature_cols=["feature1", "feature2"],
        target_col="target"
    )
    
    # Print summary
    monitor.print_summary()
    
    # Get best models
    best_models = monitor.get_best_models(top_k=10)
    
    print("\n" + "="*80)
    print("TOP 10 MODELS")
    print("="*80)
    for i, model in enumerate(best_models, 1):
        config = model.get('config')
        if config:
            import json
            config = json.loads(config)
            print(f"\n{i}. {model['model_name']}")
            print(f"   Val Loss: {model['best_val_loss']:.6f}")
            print(f"   Learning Rate: {config.get('learning_rate')}")
            print(f"   Hidden Sizes: {config.get('hidden_sizes')}")
            print(f"   Batch Size: {config.get('batch_size')}")
    
    print("\n" + "="*80)
    
    # View in TensorBoard
    print("\nTo view training progress in TensorBoard:")
    print("  tensorboard --logdir=runs")
    print("\nTo query the database:")
    print("  sqlite3 training_runs.db")
    
    monitor.close()


if __name__ == "__main__":
    train_100_models_example()