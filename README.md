# ML Streaming Pipeline

A high-performance ML inference pipeline using Python 3.13 free-threading, Redis streams, and MySQL.

## Features

- ✅ **True Parallelism**: Leverages Python 3.13's free-threading (no-GIL) for parallel ML inference
- ✅ **Real-time Processing**: Redis-based message streaming
- ✅ **Scalable Workers**: Configurable worker pool for concurrent processing
- ✅ **Database Persistence**: MySQL with connection pooling
- ✅ **Graceful Shutdown**: Proper signal handling and resource cleanup
- ✅ **Comprehensive Monitoring**: Built-in statistics and health checks
- ✅ **Production Ready**: Logging, error handling, and configuration management

## Architecture

```
Redis Stream → Bridge Thread → Job Queue → Worker Pool (4 threads) → MySQL
                                              ↓
                                          ML Model
```

## Project Structure

```
.
├── config.py                 # Configuration management
├── database.py               # Database operations and pooling
├── model.py                  # ML model implementations
├── workers.py                # Worker thread pool
├── redis_bridge.py           # Redis to queue bridge
├── main.py                   # Application entry point (inference pipeline)
├── train.py                  # PyTorch training module
├── training_monitor.py       # Training monitoring system
├── train_parallel.py         # Train 100+ models in parallel
├── training_dashboard.py     # Web-based monitoring dashboard
├── monitor_cli.py            # Command-line monitoring tool
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variable template
└── README.md                 # This file
```

## Prerequisites

- Python 3.13t (free-threading build) - **Required for true parallelism**
- Redis server
- MySQL server

### Installing Python 3.13t

```bash
# Build Python 3.13 with free-threading enabled
git clone https://github.com/python/cpython.git
cd cpython
git checkout 3.13
./configure --disable-gil --enable-optimizations
make -j$(nproc)
sudo make install
```

## Installation

1. **Clone and setup**:
```bash
git clone <repo-url>
cd ml-streaming-pipeline
```

2. **Create virtual environment**:
```bash
python3.13t -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Configure environment**:
```bash
cp .env.example .env
# Edit .env with your credentials
```

5. **Setup MySQL database**:
```sql
CREATE DATABASE ml_stream;
```

6. **Start Redis**:
```bash
redis-server
```

## Usage

### 1. Real-time Inference Pipeline

Run the inference pipeline for real-time predictions:

```bash
python main.py
```

Send test data:
```bash
# Method 1: Redis CLI
redis-cli LPUSH sensor_stream "5.2,10.5"

# Method 2: Python
import redis
r = redis.Redis(host='localhost', port=6379)
r.lpush('sensor_stream', '5.2,10.5')
```

### 2. Train Models from CSV

**Train a single model:**
```bash
python train.py
```

**Train 100 models in parallel with hyperparameter search:**
```bash
python train_parallel.py
```

This will:
- Generate 100+ model configurations with different hyperparameters
- Train them in parallel (4 concurrent by default)
- Track all metrics in SQLite database
- Log to TensorBoard for visualization

### 3. Monitor Training Progress

**Web Dashboard (Recommended):**
```bash
python training_dashboard.py
# Open browser: http://localhost:5000
```

**TensorBoard:**
```bash
tensorboard --logdir=runs
# Open browser: http://localhost:6006
```

**Command Line Interface:**
```bash
# List all models
python monitor_cli.py list

# Show model details
python monitor_cli.py show model_name

# Show top 10 models
python monitor_cli.py best --top 10

# Compare models
python monitor_cli.py compare model1 model2 model3

# Watch training in real-time
python monitor_cli.py watch model_name

# Show summary
python monitor_cli.py summary
```

### 4. Query Training Database

```bash
sqlite3 training_runs.db

# Example queries:
SELECT model_name, best_val_loss FROM training_runs 
WHERE status = 'completed' 
ORDER BY best_val_loss ASC LIMIT 10;

SELECT * FROM epoch_metrics WHERE model_name = 'your_model';
```

## Configuration

All settings can be configured via environment variables (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `NUM_WORKERS` | 4 | Number of parallel worker threads |
| `QUEUE_MAXSIZE` | 100 | Maximum job queue size |
| `DB_POOL_SIZE` | 10 | MySQL connection pool size |
| `REDIS_POLL_INTERVAL` | 0.01 | Bridge polling interval (seconds) |

## Key Improvements Over Original Code

### 1. **Modular Architecture**
- Separated concerns into logical modules
- Easy to test and maintain individual components
- Clear separation between data flow, processing, and persistence

### 2. **Enhanced Error Handling**
- Comprehensive try-catch blocks
- Graceful degradation on errors
- Detailed error logging with context

### 3. **Production Features**
- Configuration via environment variables
- Database schema auto-initialization
- Connection health checks
- Graceful shutdown on SIGINT/SIGTERM

### 4. **Monitoring & Observability**
- Per-worker statistics
- Aggregate pipeline metrics
- Queue size monitoring
- Processing time tracking

### 5. **Thread Safety**
- Lock-protected statistics
- Context managers for database connections
- Proper thread lifecycle management

### 6. **Code Quality**
- Type hints throughout
- Comprehensive docstrings
- Logging at appropriate levels
- PEP 8 compliant

### 7. **Training System** (NEW)
- **PyTorch Integration**: Full training pipeline with PyTorch
- **CSV Data Loading**: Automatic data loading and preprocessing
- **Parallel Training**: Train 100+ models simultaneously
- **Hyperparameter Search**: Grid search and random search
- **Comprehensive Monitoring**:
  - SQLite database for all training runs
  - TensorBoard integration
  - Web-based dashboard
  - CLI monitoring tool
  - Real-time progress tracking
- **Automatic Checkpointing**: Save best models and periodic checkpoints
- **Early Stopping**: Prevent overfitting automatically
- **GPU Management**: Automatic GPU assignment for parallel training

## Performance Tips

1. **Tune Worker Count**: Match to CPU cores for optimal throughput
2. **Adjust Queue Size**: Larger queues handle bursts better but use more memory
3. **Connection Pooling**: Increase pool size for high-throughput scenarios
4. **Redis Persistence**: Disable if you don't need durability (faster writes)

## Troubleshooting

### GIL Still Enabled Warning
Ensure you're using Python 3.13t build:
```bash
python -c "import sys; print('GIL:', getattr(sys, '_is_gil_enabled', lambda: True)())"
```

### Database Connection Errors
- Verify MySQL is running
- Check credentials in `.env`
- Ensure database exists

### Redis Connection Errors
- Verify Redis is running: `redis-cli ping`
- Check host/port configuration

### Training Issues

**CUDA Out of Memory:**
- Reduce batch size in TrainingConfig
- Reduce number of concurrent workers
- Use CPU training: set `device='cpu'`

**Models Not Training:**
- Check CSV file format (column names must match)
- Verify data has no missing values
- Check logs: `tail -f parallel_training.log`

**Dashboard Not Showing Data:**
- Ensure database exists: `ls training_runs.db`
- Check Flask is running: `curl http://localhost:5000/api/dashboard-data`
- Refresh browser or restart dashboard

## Monitoring 100+ Models

The system is designed to easily monitor large-scale training:

### 1. SQLite Database
- Stores all training runs permanently
- Queryable with SQL
- Automatically tracks: status, metrics, configs, timestamps
- Thread-safe for concurrent writes

### 2. TensorBoard
- Real-time visualization of training curves
- Compare multiple models simultaneously
- Hyperparameter tracking
- Scalable to thousands of runs

### 3. Web Dashboard
- Live overview of all models
- Status tracking (running/completed/failed)
- Best model rankings
- Interactive charts
- Auto-refresh every 30 seconds

### 4. CLI Tool
- Quick status checks
- Compare specific models
- Watch training progress
- Export results

### Example: Training 100 Models
```python
# This will train 100 models with different hyperparameters
python train_parallel.py

# Monitor progress:
# Terminal 1: Web dashboard
python training_dashboard.py

# Terminal 2: TensorBoard
tensorboard --logdir=runs

# Terminal 3: CLI monitoring
python monitor_cli.py watch grid_search_042
```

### Best Practices for 100+ Models:
1. **Use parallel training** (`max_workers=4` trains 4 models at once)
2. **Monitor disk space** (checkpoints can be large)
3. **Use early stopping** to save time on poor models
4. **Set lower epochs initially** for hyperparameter search
5. **Use the database** to query best models programmatically

## License

MIT License

## Contributing

Pull requests welcome! Please ensure:
- Code passes linting
- Tests are included
- Documentation is updated