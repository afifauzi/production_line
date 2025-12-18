"""Complete example showing training and deployment workflow."""
import logging
import pandas as pd
import numpy as np
from pathlib import Path

# Training imports
from train import train_single_model, TrainingConfig
from train_parallel import ParallelTrainer, HyperparameterSearch
from training_monitor import TrainingMonitor

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def generate_sample_data(filename="data/training_data.csv", n_samples=1000):
    """Generate sample training data."""
    logger.info(f"Generating {n_samples} samples of training data...")
    
    # Create data directory
    Path("data").mkdir(exist_ok=True)
    
    # Generate synthetic data
    np.random.seed(42)
    feature1 = np.random.randn(n_samples)
    feature2 = np.random.randn(n_samples)
    
    # Target with some non-linear relationship
    target = (0.75 * feature1) + (1.2 * feature2) + 0.3 * feature1 * feature2 + np.random.randn(n_samples) * 0.1
    
    # Create DataFrame
    df = pd.DataFrame({
        'feature1': feature1,
        'feature2': feature2,
        'target': target
    })
    
    df.to_csv(filename, index=False)
    logger.info(f"Training data saved to {filename}")
    
    return filename


def example_single_model_training():
    """Example: Train a single model."""
    logger.info("="*80)
    logger.info("EXAMPLE 1: Training a Single Model")
    logger.info("="*80)
    
    # Generate data
    csv_path = generate_sample_data()
    
    # Initialize monitor
    monitor = TrainingMonitor(
        db_path="training_runs.db",
        enable_tensorboard=True,
        tensorboard_dir="runs"
    )
    
    # Train single model
    summary = train_single_model(
        model_name="example_model_v1",
        csv_path=csv_path,
        feature_cols=["feature1", "feature2"],
        target_col="target",
        monitor=monitor,
        config=TrainingConfig(
            model_name="example_model_v1",
            hidden_sizes=[64, 32],
            learning_rate=0.001,
            epochs=50,
            batch_size=32
        )
    )
    
    logger.info(f"Training completed: {summary}")
    
    # Check model status
    status = monitor.get_model_status("example_model_v1")
    logger.info(f"Final status: {status['status']}")
    logger.info(f"Best validation loss: {status['best_val_loss']}")
    
    monitor.close()


def example_parallel_training():
    """Example: Train multiple models in parallel."""
    logger.info("="*80)
    logger.info("EXAMPLE 2: Training 20 Models in Parallel")
    logger.info("="*80)
    
    # Generate data
    csv_path = generate_sample_data()
    
    # Initialize monitor
    monitor = TrainingMonitor(
        db_path="training_runs.db",
        enable_tensorboard=True,
        tensorboard_dir="runs"
    )
    
    # Define hyperparameter search space
    base_config = TrainingConfig(
        model_name="parallel_base",
        input_size=2,
        output_size=1,
        epochs=30,
        batch_size=32
    )
    
    # Create hyperparameter search
    search = HyperparameterSearch(base_config)
    
    # Generate configurations (smaller grid for example)
    param_grid = {
        'learning_rate': [0.001, 0.0001],
        'hidden_sizes': [
            [32],
            [64, 32],
            [128, 64, 32]
        ],
        'batch_size': [16, 32]
    }
    
    configs = search.grid_search(param_grid)
    logger.info(f"Generated {len(configs)} model configurations")
    
    # Initialize parallel trainer
    trainer = ParallelTrainer(
        monitor=monitor,
        max_workers=4,  # Train 4 models at once
        gpu_count=1     # Adjust based on your system
    )
    
    # Train all models
    results = trainer.train_multiple_models(
        model_configs=configs,
        csv_path=csv_path,
        feature_cols=["feature1", "feature2"],
        target_col="target"
    )
    
    # Print results
    logger.info(f"\nCompleted: {len(trainer.completed_jobs)} models")
    logger.info(f"Failed: {len(trainer.failed_jobs)} models")
    
    # Show best models
    logger.info("\n" + "="*80)
    logger.info("TOP 5 MODELS")
    logger.info("="*80)
    
    best_models = monitor.get_best_models(5)
    for i, model in enumerate(best_models, 1):
        logger.info(
            f"{i}. {model['model_name']}: "
            f"Val Loss = {model['best_val_loss']:.6f}, "
            f"Epochs = {model['total_epochs']}"
        )
    
    monitor.close()


def example_hyperparameter_search():
    """Example: Random hyperparameter search."""
    logger.info("="*80)
    logger.info("EXAMPLE 3: Random Hyperparameter Search")
    logger.info("="*80)
    
    # Generate data
    csv_path = generate_sample_data()
    
    # Initialize monitor
    monitor = TrainingMonitor(
        db_path="training_runs.db",
        enable_tensorboard=True,
        tensorboard_dir="runs"
    )
    
    # Base configuration
    base_config = TrainingConfig(
        model_name="random_search_base",
        epochs=20
    )
    
    # Random search
    search = HyperparameterSearch(base_config)
    
    param_distributions = {
        'learning_rate': [0.01, 0.001, 0.0001, 0.00001],
        'hidden_sizes': [
            [16], [32], [64], [128],
            [32, 16], [64, 32], [128, 64],
            [64, 32, 16], [128, 64, 32]
        ],
        'batch_size': [8, 16, 32, 64, 128]
    }
    
    configs = search.random_search(param_distributions, n_iterations=50)
    logger.info(f"Generated {len(configs)} random configurations")
    
    # Train in parallel
    trainer = ParallelTrainer(
        monitor=monitor,
        max_workers=4,
        gpu_count=1
    )
    
    results = trainer.train_multiple_models(
        model_configs=configs,
        csv_path=csv_path,
        feature_cols=["feature1", "feature2"],
        target_col="target"
    )
    
    # Analyze results
    monitor.print_summary()
    
    # Get best configuration
    best_model = monitor.get_best_models(1)[0]
    logger.info("\nBest Configuration Found:")
    logger.info(f"Model: {best_model['model_name']}")
    logger.info(f"Val Loss: {best_model['best_val_loss']:.6f}")
    
    import json
    config = json.loads(best_model['config'])
    logger.info(f"Learning Rate: {config['learning_rate']}")
    logger.info(f"Hidden Sizes: {config['hidden_sizes']}")
    logger.info(f"Batch Size: {config['batch_size']}")
    
    monitor.close()


def example_monitoring():
    """Example: Query and monitor training runs."""
    logger.info("="*80)
    logger.info("EXAMPLE 4: Monitoring Training Runs")
    logger.info("="*80)
    
    # Initialize monitor (read-only)
    monitor = TrainingMonitor(
        db_path="training_runs.db",
        enable_tensorboard=False
    )
    
    # Get all models
    all_models = monitor.get_all_models()
    logger.info(f"Total models in database: {len(all_models)}")
    
    # Get running models
    running = monitor.get_all_models(status='running')
    logger.info(f"Currently running: {len(running)}")
    
    # Get completed models
    completed = monitor.get_all_models(status='completed')
    logger.info(f"Completed: {len(completed)}")
    
    # Get failed models
    failed = monitor.get_all_models(status='failed')
    logger.info(f"Failed: {len(failed)}")
    
    # Compare specific models
    if len(completed) >= 3:
        model_names = [m['model_name'] for m in completed[:3]]
        comparison = monitor.compare_models(model_names)
        
        logger.info("\nComparing top 3 models:")
        for name, data in comparison.items():
            logger.info(f"\n{name}:")
            logger.info(f"  Val Loss: {data['best_val_loss']}")
            logger.info(f"  Epochs: {data['total_epochs']}")
    
    # Get epoch history for best model
    if completed:
        best_model = completed[0]
        history = monitor.get_epoch_history(best_model['model_name'])
        
        logger.info(f"\nEpoch history for {best_model['model_name']} (last 5):")
        for h in history[-5:]:
            logger.info(
                f"Epoch {h['epoch']}: "
                f"Train={h['train_loss']:.6f}, "
                f"Val={h['val_loss']:.6f}"
            )
    
    monitor.close()


def main():
    """Run all examples."""
    print("\n" + "="*80)
    print("ML STREAMING PIPELINE - COMPLETE EXAMPLES")
    print("="*80 + "\n")
    
    # Run examples
    try:
        # Example 1: Single model
        example_single_model_training()
        
        # Example 2: Parallel training
        example_parallel_training()
        
        # Example 3: Hyperparameter search
        example_hyperparameter_search()
        
        # Example 4: Monitoring
        example_monitoring()
        
        print("\n" + "="*80)
        print("ALL EXAMPLES COMPLETED SUCCESSFULLY!")
        print("="*80)
        print("\nNext steps:")
        print("1. View results in TensorBoard: tensorboard --logdir=runs")
        print("2. Open web dashboard: python training_dashboard.py")
        print("3. Use CLI: python monitor_cli.py list")
        print("4. Query database: sqlite3 training_runs.db")
        
    except Exception as e:
        logger.error(f"Example failed: {e}", exc_info=True)


if __name__ == "__main__":
    main()