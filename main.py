"""Main application entry point for ML streaming pipeline."""
import logging
import queue
import signal
import sys
import time
from typing import Optional

from config import Config
from database import DatabaseManager
from model import MLPModel
from workers import WorkerPool
from redis_bridge import RedisStreamBridge

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('ml_pipeline.log')
    ]
)
logger = logging.getLogger(__name__)


class MLStreamPipeline:
    """Main pipeline orchestrator."""
    
    def __init__(self, config: Optional[Config] = None):
        """
        Initialize the ML streaming pipeline.
        
        Args:
            config: Configuration object (uses defaults if None)
        """
        self.config = config or Config()
        self.job_queue = queue.Queue(maxsize=self.config.pipeline.queue_maxsize)
        
        # Initialize components
        self.db_manager = DatabaseManager(self.config.database)
        self.model = MLPModel()
        self.worker_pool: Optional[WorkerPool] = None
        self.redis_bridge: Optional[RedisStreamBridge] = None
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        self._shutdown_requested = False
        
        logger.info("MLStreamPipeline initialized")
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully."""
        logger.info(f"Received signal {signum}, initiating graceful shutdown...")
        self._shutdown_requested = True
    
    def _check_gil_status(self):
        """Check and log Python GIL (free-threading) status."""
        try:
            gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
            status = "DISABLED (Free-threading active)" if not gil_enabled else "ENABLED"
            logger.info(f"=== GIL STATUS: {status} ===")
            
            if gil_enabled:
                logger.warning(
                    "Free-threading is NOT active. For true parallelism, "
                    "use Python 3.13t build with PYTHON_GIL=0"
                )
        except Exception as e:
            logger.warning(f"Could not determine GIL status: {e}")
    
    def _initialize_database(self):
        """Initialize database schema and check health."""
        logger.info("Initializing database...")
        
        try:
            self.db_manager.initialize_schema()
            
            if not self.db_manager.health_check():
                raise RuntimeError("Database health check failed")
            
            logger.info("Database initialized and healthy")
        except Exception as e:
            logger.error(f"Database initialization failed: {e}")
            raise
    
    def _start_components(self):
        """Start all pipeline components."""
        logger.info("Starting pipeline components...")
        
        # Start worker pool
        self.worker_pool = WorkerPool(
            num_workers=self.config.pipeline.num_workers,
            job_queue=self.job_queue,
            model=self.model,
            db_manager=self.db_manager,
            timeout=self.config.pipeline.worker_timeout
        )
        self.worker_pool.start_all()
        
        # Start Redis bridge
        self.redis_bridge = RedisStreamBridge(
            config=self.config.redis,
            job_queue=self.job_queue,
            poll_interval=self.config.pipeline.redis_poll_interval
        )
        self.redis_bridge.start()
        
        logger.info("All components started successfully")
    
    def _monitor_pipeline(self):
        """Monitor pipeline health and statistics."""
        logger.info("Pipeline is live and processing...")
        logger.info(
            f"Test with: redis-cli LPUSH {self.config.redis.stream_key} '5.2,10.5'"
        )
        
        last_stats_time = time.time()
        stats_interval = 30  # Print stats every 30 seconds
        
        while not self._shutdown_requested:
            try:
                # Sleep in small increments to allow quick shutdown
                time.sleep(1)
                
                # Periodically print statistics
                current_time = time.time()
                if current_time - last_stats_time >= stats_interval:
                    self._print_stats()
                    last_stats_time = current_time
                    
            except KeyboardInterrupt:
                logger.info("Keyboard interrupt received")
                self._shutdown_requested = True
                break
    
    def _print_stats(self):
        """Print pipeline statistics."""
        logger.info("=== Pipeline Statistics ===")
        
        # Worker stats
        if self.worker_pool:
            worker_stats = self.worker_pool.get_aggregate_stats()
            logger.info(
                f"Workers: Processed={worker_stats['total_processed']}, "
                f"Errors={worker_stats['total_errors']}, "
                f"Avg Time={worker_stats['avg_time_ms']:.2f}ms"
            )
        
        # Bridge stats
        if self.redis_bridge:
            bridge_stats = self.redis_bridge.get_stats()
            logger.info(
                f"Bridge: Received={bridge_stats['messages_received']}, "
                f"Parse Errors={bridge_stats['parse_errors']}, "
                f"Dropped={bridge_stats['queue_full_errors']}"
            )
        
        # Queue stats
        logger.info(f"Queue: Size={self.job_queue.qsize()}/{self.config.pipeline.queue_maxsize}")
        logger.info("=" * 30)
    
    def _shutdown(self):
        """Shutdown all components gracefully."""
        logger.info("Shutting down pipeline...")
        
        # Stop accepting new messages
        if self.redis_bridge:
            self.redis_bridge.stop()
            self.redis_bridge.join(timeout=5)
        
        # Process remaining jobs
        logger.info("Waiting for job queue to drain...")
        self.job_queue.join()
        
        # Stop workers
        if self.worker_pool:
            self.worker_pool.stop_all()
            self.worker_pool.join_all(timeout=10)
        
        # Print final statistics
        self._print_stats()
        
        logger.info("Pipeline shutdown complete")
    
    def run(self):
        """Main entry point to run the pipeline."""
        try:
            # Pre-flight checks
            self._check_gil_status()
            self._initialize_database()
            
            # Start pipeline
            self._start_components()
            
            # Monitor until shutdown
            self._monitor_pipeline()
            
        except Exception as e:
            logger.error(f"Pipeline error: {e}", exc_info=True)
            raise
        finally:
            self._shutdown()


def main():
    """Application entry point."""
    logger.info("=== ML Streaming Pipeline Starting ===")
    
    try:
        # Load configuration
        config = Config()
        
        # Create and run pipeline
        pipeline = MLStreamPipeline(config)
        pipeline.run()
        
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.critical(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)
    
    logger.info("=== ML Streaming Pipeline Stopped ===")


if __name__ == "__main__":
    main()