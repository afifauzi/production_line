# Database Configuration
DB_HOST=localhost
DB_USER=root
DB_PASSWORD=password
DB_NAME=ml_stream
DB_POOL_SIZE=10

# Redis Configuration
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_STREAM_KEY=sensor_stream

# Pipeline Configuration
NUM_WORKERS=4
QUEUE_MAXSIZE=100
REDIS_POLL_INTERVAL=0.01
WORKER_TIMEOUT=5.0