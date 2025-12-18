"""Configuration settings for ML streaming pipeline."""
import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class DatabaseConfig:
    """MySQL database configuration."""
    host: str = "localhost"
    user: str = "root"
    password: str = "password"
    database: str = "ml_stream"
    pool_size: int = 10
    pool_name: str = "ml_pool"
    
    @classmethod
    def from_env(cls) -> 'DatabaseConfig':
        """Load configuration from environment variables."""
        return cls(
            host=os.getenv("DB_HOST", "localhost"),
            user=os.getenv("DB_USER", "root"),
            password=os.getenv("DB_PASSWORD", "password"),
            database=os.getenv("DB_NAME", "ml_stream"),
            pool_size=int(os.getenv("DB_POOL_SIZE", "10"))
        )


@dataclass
class RedisConfig:
    """Redis configuration."""
    host: str = "localhost"
    port: int = 6379
    stream_key: str = "sensor_stream"
    decode_responses: bool = True
    
    @classmethod
    def from_env(cls) -> 'RedisConfig':
        """Load configuration from environment variables."""
        return cls(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", "6379")),
            stream_key=os.getenv("REDIS_STREAM_KEY", "sensor_stream")
        )


@dataclass
class PipelineConfig:
    """Pipeline processing configuration."""
    num_workers: int = 4
    queue_maxsize: int = 100
    redis_poll_interval: float = 0.01  # seconds
    worker_timeout: float = 5.0  # seconds
    
    @classmethod
    def from_env(cls) -> 'PipelineConfig':
        """Load configuration from environment variables."""
        return cls(
            num_workers=int(os.getenv("NUM_WORKERS", "4")),
            queue_maxsize=int(os.getenv("QUEUE_MAXSIZE", "100")),
            redis_poll_interval=float(os.getenv("REDIS_POLL_INTERVAL", "0.01")),
            worker_timeout=float(os.getenv("WORKER_TIMEOUT", "5.0"))
        )


class Config:
    """Main configuration container."""
    def __init__(self):
        self.database = DatabaseConfig.from_env()
        self.redis = RedisConfig.from_env()
        self.pipeline = PipelineConfig.from_env()
    
    @property
    def db_config_dict(self) -> dict:
        """Return database config as dictionary for mysql.connector."""
        return {
            "host": self.database.host,
            "user": self.database.user,
            "password": self.database.password,
            "database": self.database.database
        }