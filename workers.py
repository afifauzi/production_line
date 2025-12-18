"""Worker threads for processing ML predictions."""
import logging
import queue
import threading
import time
from typing import Dict, Any
from model import BaseModel
from database import DatabaseManager

logger = logging.getLogger(__name__)


class WorkerStats:
    """Thread-safe statistics tracker for workers."""
    
    def __init__(self):
        self._lock = threading.Lock()
        self._processed = 0
        self._errors = 0
        self._total_time = 0.0
    
    def record_success(self, duration: float):
        """Record successful processing."""
        with self._lock:
            self._processed += 1
            self._total_time += duration
    
    def record_error(self):
        """Record processing error."""
        with self._lock:
            self._errors += 1
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics."""
        with self._lock:
            avg_time = self._total_time / self._processed if self._processed > 0 else 0
            return {
                'processed': self._processed,
                'errors': self._errors,
                'avg_time_ms': avg_time * 1000,
                'success_rate': self._processed / (self._processed + self._errors) 
                               if (self._processed + self._errors) > 0 else 0
            }


class MLWorker:
    """Worker thread for ML inference and database writes."""
    
    def __init__(
        self,
        worker_id: int,
        job_queue: queue.Queue,
        model: BaseModel,
        db_manager: DatabaseManager,
        timeout: float = 5.0
    ):
        """
        Initialize ML worker.
        
        Args:
            worker_id: Unique identifier for this worker
            job_queue: Queue to pull jobs from
            model: ML model for predictions
            db_manager: Database manager instance
            timeout: Queue get timeout in seconds
        """
        self.worker_id = worker_id
        self.job_queue = job_queue
        self.model = model
        self.db_manager = db_manager
        self.timeout = timeout
        self.stats = WorkerStats()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        
        logger.info(f"Worker-{worker_id} initialized")
    
    def start(self):
        """Start the worker thread."""
        self._thread = threading.Thread(
            target=self._run,
            name=f"ML-Worker-{self.worker_id}",
            daemon=True
        )
        self._thread.start()
        logger.info(f"Worker-{self.worker_id} started")
    
    def stop(self):
        """Signal worker to stop gracefully."""
        self._stop_event.set()
        logger.info(f"Worker-{self.worker_id} stopping...")
    
    def join(self, timeout: float = None):
        """Wait for worker thread to finish."""
        if self._thread:
            self._thread.join(timeout)
    
    def _run(self):
        """Main worker loop."""
        logger.info(f"Worker-{self.worker_id} entering main loop")
        
        while not self._stop_event.is_set():
            try:
                # Get data from queue with timeout
                data = self.job_queue.get(timeout=self.timeout)
                self._process_job(data)
                self.job_queue.task_done()
                
            except queue.Empty:
                # No jobs available, continue waiting
                continue
            except Exception as e:
                logger.error(f"Worker-{self.worker_id} unexpected error: {e}", 
                           exc_info=True)
                self.stats.record_error()
        
        logger.info(f"Worker-{self.worker_id} stopped. Stats: {self.stats.get_stats()}")
    
    def _process_job(self, data: Dict[str, Any]):
        """
        Process a single job.
        
        Args:
            data: Job data containing 'f1' and 'f2' features
        """
        start_time = time.time()
        
        try:
            # Extract features
            f1 = data.get('f1')
            f2 = data.get('f2')
            
            if f1 is None or f2 is None:
                logger.warning(f"Worker-{self.worker_id} received incomplete data: {data}")
                self.stats.record_error()
                return
            
            # Run ML inference (True parallel in Python 3.13t)
            prediction = self.model.predict(f1, f2)
            
            # Save to database
            success = self.db_manager.save_prediction(
                float(f1), float(f2), prediction
            )
            
            if success:
                duration = time.time() - start_time
                self.stats.record_success(duration)
                logger.debug(
                    f"Worker-{self.worker_id} processed: "
                    f"({f1}, {f2}) -> {prediction:.4f} in {duration*1000:.2f}ms"
                )
            else:
                self.stats.record_error()
                
        except ValueError as e:
            logger.warning(f"Worker-{self.worker_id} invalid input: {e}")
            self.stats.record_error()
        except Exception as e:
            logger.error(f"Worker-{self.worker_id} processing error: {e}", 
                        exc_info=True)
            self.stats.record_error()


class WorkerPool:
    """Manages a pool of ML worker threads."""
    
    def __init__(
        self,
        num_workers: int,
        job_queue: queue.Queue,
        model: BaseModel,
        db_manager: DatabaseManager,
        timeout: float = 5.0
    ):
        """
        Initialize worker pool.
        
        Args:
            num_workers: Number of worker threads to create
            job_queue: Shared job queue
            model: ML model instance (shared across workers)
            db_manager: Database manager instance
            timeout: Worker timeout for queue operations
        """
        self.workers = [
            MLWorker(i, job_queue, model, db_manager, timeout)
            for i in range(num_workers)
        ]
        logger.info(f"WorkerPool created with {num_workers} workers")
    
    def start_all(self):
        """Start all workers."""
        for worker in self.workers:
            worker.start()
        logger.info(f"All {len(self.workers)} workers started")
    
    def stop_all(self):
        """Stop all workers gracefully."""
        for worker in self.workers:
            worker.stop()
        logger.info("All workers signaled to stop")
    
    def join_all(self, timeout: float = None):
        """Wait for all workers to finish."""
        for worker in self.workers:
            worker.join(timeout)
        logger.info("All workers joined")
    
    def get_aggregate_stats(self) -> Dict[str, Any]:
        """Get combined statistics from all workers."""
        total_processed = sum(w.stats.get_stats()['processed'] for w in self.workers)
        total_errors = sum(w.stats.get_stats()['errors'] for w in self.workers)
        avg_times = [w.stats.get_stats()['avg_time_ms'] for w in self.workers 
                    if w.stats.get_stats()['processed'] > 0]
        
        return {
            'total_processed': total_processed,
            'total_errors': total_errors,
            'avg_time_ms': sum(avg_times) / len(avg_times) if avg_times else 0,
            'workers': len(self.workers),
            'per_worker_stats': [w.stats.get_stats() for w in self.workers]
        }