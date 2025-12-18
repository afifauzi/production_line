"""Command-line interface for monitoring training runs."""
import argparse
import json
from tabulate import tabulate
from training_monitor import TrainingMonitor
import sys


class TrainingCLI:
    """CLI tool for training monitoring."""
    
    def __init__(self, db_path: str = "training_runs.db"):
        self.monitor = TrainingMonitor(db_path, enable_tensorboard=False)
    
    def list_models(self, status=None, limit=None):
        """List all models."""
        models = self.monitor.get_all_models(status)
        
        if limit:
            models = models[:limit]
        
        if not models:
            print("No models found.")
            return
        
        # Prepare table data
        headers = ["Model Name", "Status", "Best Val Loss", "Epochs", "Start Time"]
        rows = []
        
        for model in models:
            rows.append([
                model['model_name'],
                model['status'],
                f"{model['best_val_loss']:.6f}" if model['best_val_loss'] else "N/A",
                model['total_epochs'] or "N/A",
                model['start_time']
            ])
        
        print(tabulate(rows, headers=headers, tablefmt="grid"))
    
    def show_model(self, model_name):
        """Show detailed information for a model."""
        status = self.monitor.get_model_status(model_name)
        
        if not status:
            print(f"Model '{model_name}' not found.")
            return
        
        print(f"\n{'='*80}")
        print(f"MODEL: {model_name}")
        print(f"{'='*80}")
        print(f"Status: {status['status']}")
        print(f"Start Time: {status['start_time']}")
        print(f"End Time: {status['end_time'] or 'In Progress'}")
        print(f"Best Val Loss: {status['best_val_loss'] or 'N/A'}")
        print(f"Total Epochs: {status['total_epochs'] or 'N/A'}")
        
        if status['error_message']:
            print(f"Error: {status['error_message']}")
        
        if status['config']:
            print("\nConfiguration:")
            config = json.loads(status['config'])
            for key, value in config.items():
                print(f"  {key}: {value}")
        
        if status['dataset_stats']:
            print("\nDataset Statistics:")
            stats = json.loads(status['dataset_stats'])
            for key, value in stats.items():
                print(f"  {key}: {value}")
        
        # Show epoch history
        history = self.monitor.get_epoch_history(model_name)
        if history:
            print(f"\nEpoch History (last 10):")
            headers = ["Epoch", "Train Loss", "Val Loss", "Time (s)"]
            rows = []
            for h in history[-10:]:
                rows.append([
                    h['epoch'],
                    f"{h['train_loss']:.6f}",
                    f"{h['val_loss']:.6f}",
                    f"{h['epoch_time']:.2f}"
                ])
            print(tabulate(rows, headers=headers, tablefmt="grid"))
    
    def show_best(self, top_k=10):
        """Show best performing models."""
        models = self.monitor.get_best_models(top_k)
        
        if not models:
            print("No completed models found.")
            return
        
        print(f"\nTop {top_k} Models by Validation Loss:")
        print("="*80)
        
        headers = ["Rank", "Model Name", "Val Loss", "Epochs", "Time"]
        rows = []
        
        for i, model in enumerate(models, 1):
            rows.append([
                i,
                model['model_name'],
                f"{model['best_val_loss']:.6f}",
                model['total_epochs'],
                model['end_time']
            ])
        
        print(tabulate(rows, headers=headers, tablefmt="grid"))
    
    def compare_models(self, model_names):
        """Compare multiple models."""
        comparison = self.monitor.compare_models(model_names)
        
        if not comparison:
            print("No models found for comparison.")
            return
        
        print("\nModel Comparison:")
        print("="*80)
        
        for model_name, data in comparison.items():
            print(f"\n{model_name}:")
            print(f"  Status: {data['status']}")
            print(f"  Best Val Loss: {data['best_val_loss']}")
            print(f"  Total Epochs: {data['total_epochs']}")
            
            if data['config']:
                print(f"  Learning Rate: {data['config'].get('learning_rate')}")
                print(f"  Hidden Sizes: {data['config'].get('hidden_sizes')}")
                print(f"  Batch Size: {data['config'].get('batch_size')}")
    
    def show_summary(self):
        """Show summary statistics."""
        self.monitor.print_summary()
    
    def watch_model(self, model_name, interval=5):
        """Watch a model's training progress in real-time."""
        import time
        import os
        
        print(f"Watching {model_name} (refresh every {interval}s, Ctrl+C to exit)...")
        
        try:
            while True:
                os.system('clear' if os.name == 'posix' else 'cls')
                self.show_model(model_name)
                
                status = self.monitor.get_model_status(model_name)
                if status and status['status'] in ['completed', 'failed']:
                    print("\nTraining finished.")
                    break
                
                time.sleep(interval)
        except KeyboardInterrupt:
            print("\n\nStopped watching.")


def main():
    parser = argparse.ArgumentParser(
        description="CLI tool for monitoring ML training runs"
    )
    parser.add_argument(
        '--db',
        default='training_runs.db',
        help='Path to training database'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # List command
    list_parser = subparsers.add_parser('list', help='List all models')
    list_parser.add_argument('--status', choices=['running', 'completed', 'failed'])
    list_parser.add_argument('--limit', type=int, help='Limit number of results')
    
    # Show command
    show_parser = subparsers.add_parser('show', help='Show model details')
    show_parser.add_argument('model_name', help='Name of the model')
    
    # Best command
    best_parser = subparsers.add_parser('best', help='Show best models')
    best_parser.add_argument('--top', type=int, default=10, help='Number of top models')
    
    # Compare command
    compare_parser = subparsers.add_parser('compare', help='Compare models')
    compare_parser.add_argument('models', nargs='+', help='Model names to compare')
    
    # Summary command
    subparsers.add_parser('summary', help='Show summary statistics')
    
    # Watch command
    watch_parser = subparsers.add_parser('watch', help='Watch model training')
    watch_parser.add_argument('model_name', help='Name of the model')
    watch_parser.add_argument('--interval', type=int, default=5, help='Refresh interval')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # Initialize CLI
    cli = TrainingCLI(args.db)
    
    # Execute command
    if args.command == 'list':
        cli.list_models(args.status, args.limit)
    elif args.command == 'show':
        cli.show_model(args.model_name)
    elif args.command == 'best':
        cli.show_best(args.top)
    elif args.command == 'compare':
        cli.compare_models(args.models)
    elif args.command == 'summary':
        cli.show_summary()
    elif args.command == 'watch':
        cli.watch_model(args.model_name, args.interval)


if __name__ == '__main__':
    main()