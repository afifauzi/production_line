"""Database connection and operations module."""
import logging
import mysql.connector.pooling
from typing import Optional, Tuple
from contextlib import contextmanager
from config import DatabaseConfig

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages MySQL connection pool and operations."""
    
    def __init__(self, config: DatabaseConfig):
        """
        Initialize database manager with connection pool.
        
        Args:
            config: Database configuration
        """
        self.config = config
        self._pool: Optional[mysql.connector.pooling.MySQLConnectionPool] = None
        self._initialize_pool()
    
    def _initialize_pool(self):
        """Initialize MySQL connection pool."""
        try:
            self._pool = mysql.connector.pooling.MySQLConnectionPool(
                pool_name=self.config.pool_name,
                pool_size=self.config.pool_size,
                host=self.config.host,
                user=self.config.user,
                password=self.config.password,
                database=self.config.database,
                autocommit=False
            )
            logger.info(f"Database pool initialized: {self.config.pool_name} "
                       f"with {self.config.pool_size} connections")
        except mysql.connector.Error as e:
            logger.error(f"Failed to initialize database pool: {e}")
            raise
    
    @contextmanager
    def get_connection(self):
        """
        Context manager for database connections.
        
        Yields:
            Database connection from pool
            
        Example:
            with db_manager.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT 1")
        """
        conn = None
        try:
            conn = self._pool.get_connection()
            yield conn
            conn.commit()
        except mysql.connector.Error as e:
            if conn:
                conn.rollback()
            logger.error(f"Database operation failed: {e}")
            raise
        finally:
            if conn:
                conn.close()
    
    def save_prediction(self, val1: float, val2: float, result: float) -> bool:
        """
        Save prediction to database.
        
        Args:
            val1: First input value
            val2: Second input value
            result: Prediction result
            
        Returns:
            True if successful, False otherwise
        """
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                query = """
                    INSERT INTO predictions (val1, val2, result, created_at) 
                    VALUES (%s, %s, %s, NOW())
                """
                cursor.execute(query, (val1, val2, result))
                cursor.close()
                logger.debug(f"Saved prediction: {val1}, {val2} -> {result}")
                return True
        except Exception as e:
            logger.error(f"Failed to save prediction: {e}")
            return False
    
    def get_recent_predictions(self, limit: int = 10) -> list[Tuple]:
        """
        Retrieve recent predictions from database.
        
        Args:
            limit: Maximum number of records to retrieve
            
        Returns:
            List of prediction tuples
        """
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                query = """
                    SELECT val1, val2, result, created_at 
                    FROM predictions 
                    ORDER BY created_at DESC 
                    LIMIT %s
                """
                cursor.execute(query, (limit,))
                results = cursor.fetchall()
                cursor.close()
                return results
        except Exception as e:
            logger.error(f"Failed to retrieve predictions: {e}")
            return []
    
    def health_check(self) -> bool:
        """
        Check if database connection is healthy.
        
        Returns:
            True if connection is working, False otherwise
        """
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT 1")
                cursor.fetchone()
                cursor.close()
                return True
        except Exception as e:
            logger.error(f"Database health check failed: {e}")
            return False
    
    def initialize_schema(self):
        """Create predictions table if it doesn't exist."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS predictions (
                        id BIGINT AUTO_INCREMENT PRIMARY KEY,
                        val1 DOUBLE NOT NULL,
                        val2 DOUBLE NOT NULL,
                        result DOUBLE NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        INDEX idx_created_at (created_at)
                    )
                """)
                cursor.close()
                logger.info("Database schema initialized")
        except Exception as e:
            logger.error(f"Failed to initialize schema: {e}")
            raise