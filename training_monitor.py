"""Comprehensive training monitoring system for tracking multiple models."""
import logging
import sqlite3
import json
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
from contextlib import contextmanager

logger = logging.getLogger(__name__)


@dataclass
class TrainingMetrics:
    """Container for training metrics."""
    model_name: str
    epoch: int
    train_loss: float
    val_loss: float
    epoch_time: float
    learning_rate: float
    timestamp: str


class TrainingDatabase:
    """SQLite database for tracking training runs."""
    
    def __init__(self, db_path: str = "training_runs.db"):
        """
        Initialize training database.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self._lock = threading.Lock()
        self._initialize_db()
        logger.info(f"Training database initialized: {db_path}")
    
    def _initialize_db(self):
        """Create database tables if they don't exist."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Training runs table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS training_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    config JSON,
                    start_time TIMESTAMP,
                    end_time TIMESTAMP,
                    best_val_loss REAL,
                    total_epochs INTEGER,
                    error_message TEXT,
                    dataset_stats JSON,
                    UNIQUE(model_name)
                )
            """)
            
            # Epoch metrics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS epoch_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    epoch INTEGER NOT NULL,
                    train_loss REAL,
                    val_loss REAL,
                    epoch_time REAL,
                    learning_rate REAL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    additional_metrics JSON,
                    FOREIGN KEY (model_name) REFERENCES training_runs(model_name)
                )
            """)
            
            # Model comparisons table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS model_comparisons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    comparison_name TEXT,
                    model_names JSON,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Create indexes
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_model_name 
                ON epoch_metrics(model_name)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_epoch 
                ON epoch_metrics(model_name, epoch)
            """)
            
            conn.commit()
    
    @contextmanager
    def _get_connection(self):
        """Get thread-safe database connection."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
            finally:
                conn.close()
    
    def start_training(self, model_name: str, config: Dict[str, Any]):
        """Record training start."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO training_runs 
                (model_name, status, config, start_time)
                VALUES (?, ?, ?, ?)
            """, (model_name, 'running', json.dumps(config), datetime.now()))
            conn.commit()
    
    def log_epoch(self, model_name: str, epoch: int, metrics: Dict[str, float]):
        """Log metrics for an epoch."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Extract core metrics
            train_loss = metrics.get('train_loss')
            val_loss = metrics.get('val_loss')
            epoch_time = metrics.get('epoch_time')
            learning_rate = metrics.get('learning_rate')
            
            # Store additional metrics as JSON
            additional = {k: v for k, v in metrics.items() 
                         if k not in ['train_loss', 'val_loss', 'epoch_time', 'learning_rate']}
            
            cursor.execute("""
                INSERT INTO epoch_metrics 
                (model_name, epoch, train_loss, val_loss, epoch_time, learning_rate, additional_metrics)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (model_name, epoch, train_loss, val_loss, epoch_time, 
                  learning_rate, json.dumps(additional)))
            conn.commit()
    
    def complete_training(self, model_name: str, final_metrics: Dict[str, Any]):
        """Mark training as completed."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE training_runs 
                SET status = ?, end_time = ?, best_val_loss = ?, total_epochs = ?
                WHERE model_name = ?
            """, ('completed', datetime.now(), 
                  final_metrics.get('best_val_loss'),
                  final_metrics.get('total_epochs'),
                  model_name))
            conn.commit()
    
    def fail_training(self, model_name: str, error_message: str):
        """Mark training as failed."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE training_runs 
                SET status = ?, end_time = ?, error_message = ?
                WHERE model_name = ?
            """, ('failed', datetime.now(), error_message, model_name))
            conn.commit()
    
    def log_dataset_stats(self, model_name: str, stats: Dict[str, Any]):
        """Log dataset statistics."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE training_runs 
                SET dataset_stats = ?
                WHERE model_name = ?
            """, (json.dumps(stats), model_name))
            conn.commit()
    
    def get_model_status(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Get current status of a model."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM training_runs WHERE model_name = ?
            """, (model_name,))
            row = cursor.fetchone()
            
            if row:
                return dict(row)
            return None
    
    def get_all_models(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get all training runs, optionally filtered by status."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            if status:
                cursor.execute("""
                    SELECT * FROM training_runs WHERE status = ?
                    ORDER BY start_time DESC
                """, (status,))
            else:
                cursor.execute("""
                    SELECT * FROM training_runs ORDER BY start_time DESC
                """)
            
            return [dict(row) for row in cursor.fetchall()]
    
    def get_epoch_history(self, model_name: str) -> List[Dict[str, Any]]:
        """Get complete epoch history for a model."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM epoch_metrics 
                WHERE model_name = ? 
                ORDER BY epoch
            """, (model_name,))
            
            return [dict(row) for row in cursor.fetchall()]
    
    def get_best_models(self, top_k: int = 10) -> List[Dict[str, Any]]:
        """Get top K models by validation loss."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM training_runs 
                WHERE status = 'completed' AND best_val_loss IS NOT NULL
                ORDER BY best_val_loss ASC
                LIMIT ?
            """, (top_k,))
            
            return [dict(row) for row in cursor.fetchall()]
    
    def compare_models(self, model_names: List[str]) -> Dict[str, Any]:
        """Compare multiple models."""
        results = {}
        
        for model_name in model_names:
            status = self.get_model_status(model_name)
            if status:
                results[model_name] = {
                    'status': status['status'],
                    'best_val_loss': status['best_val_loss'],
                    'total_epochs': status['total_epochs'],
                    'config': json.loads(status['config']) if status['config'] else None
                }
        
        return results


class TensorBoardLogger:
    """Optional TensorBoard integration."""
    
    def __init__(self, log_dir: str = "runs"):
        """
        Initialize TensorBoard logger.
        
        Args:
            log_dir: Directory for TensorBoard logs
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writers = {}
        
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.SummaryWriter = SummaryWriter
            self.enabled = True
            logger.info(f"TensorBoard logging enabled: {log_dir}")
        except ImportError:
            self.enabled = False
            logger.warning("TensorBoard not available. Install with: pip install tensorboard")
    
    def get_writer(self, model_name: str):
        """Get or create writer for a model."""
        if not self.enabled:
            return None
        
        if model_name not in self.writers:
            self.writers[model_name] = self.SummaryWriter(
                log_dir=str(self.log_dir / model_name)
            )
        return self.writers[model_name]
    
    def log_metrics(self, model_name: str, metrics: Dict[str, float], step: int):
        """Log metrics to TensorBoard."""
        if not self.enabled:
            return
        
        writer = self.get_writer(model_name)
        if writer:
            for metric_name, value in metrics.items():
                writer.add_scalar(metric_name, value, step)
    
    def log_hyperparameters(self, model_name: str, config: Dict[str, Any], metrics: Dict[str, float]):
        """Log hyperparameters and final metrics."""
        if not self.enabled:
            return
        
        writer = self.get_writer(model_name)
        if writer:
            writer.add_hparams(config, metrics)
    
    def close_all(self):
        """Close all writers."""
        for writer in self.writers.values():
            writer.close()
        self.writers.clear()


class TrainingMonitor:
    """Main monitoring interface combining database and TensorBoard."""
    
    def __init__(
        self,
        db_path: str = "training_runs.db",
        enable_tensorboard: bool = True,
        tensorboard_dir: str = "runs"
    ):
        """
        Initialize training monitor.
        
        Args:
            db_path: Path to SQLite database
            enable_tensorboard: Whether to enable TensorBoard logging
            tensorboard_dir: Directory for TensorBoard logs
        """
        self.db = TrainingDatabase(db_path)
        self.tensorboard = TensorBoardLogger(tensorboard_dir) if enable_tensorboard else None
        logger.info("Training monitor initialized")
    
    def start_training(self, model_name: str, config: Dict[str, Any]):
        """Start tracking a new training run."""
        self.db.start_training(model_name, config)
        logger.info(f"Started tracking: {model_name}")
    
    def log_epoch(self, model_name: str, epoch: int, metrics: Dict[str, float]):
        """Log metrics for an epoch."""
        self.db.log_epoch(model_name, epoch, metrics)
        
        if self.tensorboard:
            self.tensorboard.log_metrics(model_name, metrics, epoch)
    
    def complete_training(self, model_name: str, final_metrics: Dict[str, Any]):
        """Mark training as completed."""
        self.db.complete_training(model_name, final_metrics)
        
        if self.tensorboard:
            # Get config from database
            status = self.db.get_model_status(model_name)
            if status and status['config']:
                config = json.loads(status['config'])
                self.tensorboard.log_hyperparameters(model_name, config, final_metrics)
        
        logger.info(f"Completed tracking: {model_name}")
    
    def fail_training(self, model_name: str, error_message: str):
        """Mark training as failed."""
        self.db.fail_training(model_name, error_message)
        logger.warning(f"Training failed: {model_name} - {error_message}")
    
    def log_dataset_stats(self, model_name: str, stats: Dict[str, Any]):
        """Log dataset statistics."""
        self.db.log_dataset_stats(model_name, stats)
    
    def get_model_status(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Get current status of a model."""
        return self.db.get_model_status(model_name)
    
    def get_all_models(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get all training runs."""
        return self.db.get_all_models(status)
    
    def get_epoch_history(self, model_name: str) -> List[Dict[str, Any]]:
        """Get epoch history for a model."""
        return self.db.get_epoch_history(model_name)
    
    def get_best_models(self, top_k: int = 10) -> List[Dict[str, Any]]:
        """Get best performing models."""
        return self.db.get_best_models(top_k)
    
    def compare_models(self, model_names: List[str]) -> Dict[str, Any]:
        """Compare multiple models."""
        return self.db.compare_models(model_names)
    
    def print_summary(self):
        """Print summary of all training runs."""
        models = self.get_all_models()
        
        print("\n" + "="*80)
        print("TRAINING RUNS SUMMARY")
        print("="*80)
        
        status_counts = {}
        for model in models:
            status = model['status']
            status_counts[status] = status_counts.get(status, 0) + 1
        
        print(f"Total models: {len(models)}")
        for status, count in status_counts.items():
            print(f"  {status}: {count}")
        
        print("\nBest Models:")
        print("-"*80)
        best = self.get_best_models(5)
        for i, model in enumerate(best, 1):
            print(f"{i}. {model['model_name']}: Val Loss = {model['best_val_loss']:.6f}")
        
        print("="*80 + "\n")
    
    def close(self):
        """Cleanup resources."""
        if self.tensorboard:
            self.tensorboard.close_all()
        logger.info("Training monitor closed")