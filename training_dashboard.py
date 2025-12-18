"""Web-based dashboard for monitoring training runs."""
import json
from flask import Flask, render_template_string, jsonify
from training_monitor import TrainingMonitor
import logging

logger = logging.getLogger(__name__)

app = Flask(__name__)
monitor = TrainingMonitor(db_path="training_runs.db", enable_tensorboard=False)


# HTML Template
DASHBOARD_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>ML Training Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
        }
        h1 {
            color: #333;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 10px;
        }
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }
        .stat-card {
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        .stat-value {
            font-size: 2em;
            font-weight: bold;
            color: #4CAF50;
        }
        .stat-label {
            color: #666;
            margin-top: 5px;
        }
        .chart-container {
            background: white;
            padding: 20px;
            margin: 20px 0;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        table {
            width: 100%;
            background: white;
            border-collapse: collapse;
            margin: 20px 0;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        th, td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }
        th {
            background-color: #4CAF50;
            color: white;
        }
        tr:hover {
            background-color: #f5f5f5;
        }
        .status-badge {
            padding: 5px 10px;
            border-radius: 4px;
            font-size: 0.9em;
        }
        .status-running {
            background-color: #2196F3;
            color: white;
        }
        .status-completed {
            background-color: #4CAF50;
            color: white;
        }
        .status-failed {
            background-color: #f44336;
            color: white;
        }
        .refresh-btn {
            background-color: #4CAF50;
            color: white;
            padding: 10px 20px;
            border: none;
            border-radius: 4px;
            cursor: pointer;
            font-size: 1em;
        }
        .refresh-btn:hover {
            background-color: #45a049;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🚀 ML Training Dashboard</h1>
        
        <button class="refresh-btn" onclick="location.reload()">🔄 Refresh</button>
        
        <div class="stats-grid" id="stats-grid">
            <!-- Stats will be inserted here -->
        </div>
        
        <div class="chart-container">
            <h2>Training Progress (Best Models)</h2>
            <div id="training-chart"></div>
        </div>
        
        <div class="chart-container">
            <h2>Model Comparison</h2>
            <div id="comparison-chart"></div>
        </div>
        
        <h2>All Training Runs</h2>
        <table id="models-table">
            <thead>
                <tr>
                    <th>Model Name</th>
                    <th>Status</th>
                    <th>Best Val Loss</th>
                    <th>Epochs</th>
                    <th>Start Time</th>
                    <th>Duration</th>
                </tr>
            </thead>
            <tbody id="models-tbody">
                <!-- Rows will be inserted here -->
            </tbody>
        </table>
    </div>
    
    <script>
        // Fetch and display data
        async function loadDashboard() {
            try {
                const response = await fetch('/api/dashboard-data');
                const data = await response.json();
                
                // Update statistics
                updateStats(data.stats);
                
                // Update training chart
                updateTrainingChart(data.epoch_histories);
                
                // Update comparison chart
                updateComparisonChart(data.models);
                
                // Update table
                updateTable(data.models);
                
            } catch (error) {
                console.error('Error loading dashboard:', error);
            }
        }
        
        function updateStats(stats) {
            const statsGrid = document.getElementById('stats-grid');
            statsGrid.innerHTML = `
                <div class="stat-card">
                    <div class="stat-value">${stats.total_models}</div>
                    <div class="stat-label">Total Models</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">${stats.running}</div>
                    <div class="stat-label">Running</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">${stats.completed}</div>
                    <div class="stat-label">Completed</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">${stats.failed}</div>
                    <div class="stat-label">Failed</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">${stats.best_val_loss}</div>
                    <div class="stat-label">Best Val Loss</div>
                </div>
            `;
        }
        
        function updateTrainingChart(histories) {
            const traces = [];
            
            for (const [modelName, history] of Object.entries(histories)) {
                traces.push({
                    x: history.epochs,
                    y: history.val_losses,
                    mode: 'lines',
                    name: modelName,
                    line: {width: 2}
                });
            }
            
            const layout = {
                title: 'Validation Loss Over Epochs',
                xaxis: {title: 'Epoch'},
                yaxis: {title: 'Validation Loss'},
                hovermode: 'closest'
            };
            
            Plotly.newPlot('training-chart', traces, layout);
        }
        
        function updateComparisonChart(models) {
            const completed = models.filter(m => m.status === 'completed' && m.best_val_loss);
            completed.sort((a, b) => a.best_val_loss - b.best_val_loss);
            const top10 = completed.slice(0, 10);
            
            const trace = {
                x: top10.map(m => m.model_name),
                y: top10.map(m => m.best_val_loss),
                type: 'bar',
                marker: {
                    color: top10.map((m, i) => 
                        `rgba(76, 175, 80, ${1 - i * 0.08})`
                    )
                }
            };
            
            const layout = {
                title: 'Top 10 Models by Validation Loss',
                xaxis: {title: 'Model', tickangle: -45},
                yaxis: {title: 'Best Validation Loss'}
            };
            
            Plotly.newPlot('comparison-chart', [trace], layout);
        }
        
        function updateTable(models) {
            const tbody = document.getElementById('models-tbody');
            tbody.innerHTML = '';
            
            models.forEach(model => {
                const row = tbody.insertRow();
                
                const startTime = new Date(model.start_time);
                const endTime = model.end_time ? new Date(model.end_time) : null;
                const duration = endTime ? 
                    ((endTime - startTime) / 1000).toFixed(0) + 's' : 
                    'In Progress';
                
                row.innerHTML = `
                    <td>${model.model_name}</td>
                    <td><span class="status-badge status-${model.status}">${model.status}</span></td>
                    <td>${model.best_val_loss ? model.best_val_loss.toFixed(6) : 'N/A'}</td>
                    <td>${model.total_epochs || 'N/A'}</td>
                    <td>${startTime.toLocaleString()}</td>
                    <td>${duration}</td>
                `;
            });
        }
        
        // Auto-refresh every 30 seconds
        setInterval(loadDashboard, 30000);
        
        // Initial load
        loadDashboard();
    </script>
</body>
</html>
"""


@app.route('/')
def dashboard():
    """Render the dashboard."""
    return render_template_string(DASHBOARD_TEMPLATE)


@app.route('/api/dashboard-data')
def dashboard_data():
    """API endpoint for dashboard data."""
    try:
        # Get all models
        models = monitor.get_all_models()
        
        # Calculate statistics
        stats = {
            'total_models': len(models),
            'running': len([m for m in models if m['status'] == 'running']),
            'completed': len([m for m in models if m['status'] == 'completed']),
            'failed': len([m for m in models if m['status'] == 'failed']),
            'best_val_loss': 'N/A'
        }
        
        # Get best validation loss
        best_models = monitor.get_best_models(1)
        if best_models and best_models[0]['best_val_loss']:
            stats['best_val_loss'] = f"{best_models[0]['best_val_loss']:.6f}"
        
        # Get epoch histories for top 5 models
        top_models = monitor.get_best_models(5)
        epoch_histories = {}
        
        for model in top_models:
            history = monitor.get_epoch_history(model['model_name'])
            if history:
                epoch_histories[model['model_name']] = {
                    'epochs': [h['epoch'] for h in history],
                    'val_losses': [h['val_loss'] for h in history],
                    'train_losses': [h['train_loss'] for h in history]
                }
        
        return jsonify({
            'stats': stats,
            'models': models,
            'epoch_histories': epoch_histories
        })
        
    except Exception as e:
        logger.error(f"Error generating dashboard data: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/model/<model_name>')
def model_details(model_name):
    """API endpoint for individual model details."""
    try:
        status = monitor.get_model_status(model_name)
        history = monitor.get_epoch_history(model_name)
        
        return jsonify({
            'status': status,
            'history': history
        })
    except Exception as e:
        logger.error(f"Error fetching model details: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


def run_dashboard(host='0.0.0.0', port=5000, debug=False):
    """
    Run the dashboard server.
    
    Args:
        host: Host address
        port: Port number
        debug: Enable debug mode
    """
    logger.info(f"Starting training dashboard on http://{host}:{port}")
    app.run(host=host, port=port, debug=debug)


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    run_dashboard(debug=True)