"""Redis to Python queue bridge."""
import logging
import queue
import threading
import time
import redis
from typing import Optional
from config import RedisConfig

logger = logging.getLogger(__name__)


class RedisStreamBridge:
    """Bridges Redis stream to internal Python queue."""
    
    def __init__(
        self,
        config: RedisConfig,
        job_queue: queue.Queue,
        poll_interval: float = 0.01
    ):
        """
        Initialize Redis bridge.
        
        Args:
            config: Redis configuration
            job_queue: Python queue to push jobs to
            poll_interval: Time to wait between polls when queue is empty
        """
        self.config = config
        self.job_queue = job_queue
        self.poll_interval = poll_interval
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._redis_client: Optional[redis.Redis] = None
        
        # Statistics
        self._messages_received = 0
        self._parse_errors = 0
        self._queue_full_errors = 0
        
        self._connect_redis()
    
    def _connect_redis(self):
        """Establish Redis connection."""
        try:
            self._redis_client = redis.Redis(
                host=self.config.host,
                port=self.config.port,
                decode_responses=self.config.decode_responses,
                socket_connect_timeout=5,
                socket_keepalive=True,
                health_check_interval=30
            )
            # Test connection
            self._redis_client.ping()
            logger.info(f"Connected to Redis at {self.config.host}:{self.config.port}")
        except redis.ConnectionError as e:
            logger.error(f"Failed to connect to Redis: {e}")
            raise
    
    def start(self):
        """Start the bridge thread."""
        self._thread = threading.Thread(
            target=self._run,
            name="Redis-Bridge",
            daemon=True
        )
        self._thread.start()
        logger.info("Redis bridge started")
    
    def stop(self):
        """Signal bridge to stop gracefully."""
        self._stop_event.set()
        logger.info("Redis bridge stopping...")
    
    def join(self, timeout: float = None):
        """Wait for bridge thread to finish."""
        if self._thread:
            self._thread.join(timeout)
    
    def _run(self):
        """Main bridge loop - monitors Redis and pushes to queue."""
        logger.info(f"Bridge listening to Redis stream: '{self.config.stream_key}'")
        
        consecutive_errors = 0
        max_consecutive_errors = 5
        
        while not self._stop_event.is_set():
            try:
                # Try to get data from Redis (atomic operation)
                raw_data = self._redis_client.lpop(self.config.stream_key)
                
                if raw_data:
                    consecutive_errors = 0  # Reset error counter on success
                    self._process_message(raw_data)
                else:
                    # No data available, sleep briefly to avoid CPU spinning
                    time.sleep(self.poll_interval)
                    
            except redis.ConnectionError as e:
                consecutive_errors += 1
                logger.error(
                    f"Redis connection error ({consecutive_errors}/{max_consecutive_errors}): {e}"
                )
                
                if consecutive_errors >= max_consecutive_errors:
                    logger.critical("Max consecutive Redis errors reached. Stopping bridge.")
                    break
                
                # Try to reconnect
                time.sleep(1)
                try:
                    self._connect_redis()
                    consecutive_errors = 0
                except Exception:
                    pass
                    
            except Exception as e:
                logger.error(f"Bridge unexpected error: {e}", exc_info=True)
                time.sleep(0.1)
        
        logger.info(f"Bridge stopped. Stats: {self.get_stats()}")
    
    def _process_message(self, raw_data: str):
        """
        Parse and queue a message from Redis.
        
        Args:
            raw_data: Raw string data from Redis
        """
        try:
            # Expected format: "val1,val2"
            parts = raw_data.split(",")
            
            if len(parts) != 2:
                logger.warning(f"Invalid message format (expected 2 values): {raw_data}")
                self._parse_errors += 1
                return
            
            # Create job dictionary
            job = {
                'f1': parts[0].strip(),
                'f2': parts[1].strip()
            }
            
            # Try to add to queue (non-blocking)
            try:
                self.job_queue.put(job, block=False)
                self._messages_received += 1
                logger.debug(f"Queued job: {job}")
            except queue.Full:
                self._queue_full_errors += 1
                logger.warning(
                    f"Job queue full, dropping message: {raw_data}. "
                    f"Total dropped: {self._queue_full_errors}"
                )
                
        except Exception as e:
            logger.error(f"Error processing message '{raw_data}': {e}")
            self._parse_errors += 1
    
    def get_stats(self) -> dict:
        """Get bridge statistics."""
        return {
            'messages_received': self._messages_received,
            'parse_errors': self._parse_errors,
            'queue_full_errors': self._queue_full_errors,
            'queue_size': self.job_queue.qsize()
        }
    
    def health_check(self) -> bool:
        """
        Check if Redis connection is healthy.
        
        Returns:
            True if connection is working, False otherwise
        """
        try:
            self._redis_client.ping()
            return True
        except Exception as e:
            logger.error(f"Redis health check failed: {e}")
            return False