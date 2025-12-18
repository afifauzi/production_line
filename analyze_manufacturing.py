"""Analyze manufacturing data and recommend best target column."""
import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Tuple
import sys

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ManufacturingDataAnalyzer:
    """Analyze manufacturing process data."""
    
    def __init__(self, csv_path: str):
        """Load and analyze manufacturing data."""
        logger.info(f"Loading data from {csv_path}")
        self.df = pd.read_csv(csv_path)
        self.df.columns = self.df.columns.str.strip()
        logger.info(f"Loaded {len(self.df)} rows, {len(self.df.columns)} columns")
        
        # Column ranges
        self.COL_RANGES = {
            'timestamp': (0, 1),
            'ambient': (1, 3),
            'machine1_raw': (3, 7),
            'machine1_process': (7, 15),
            'machine2_raw': (15, 19),
            'machine2_process': (19, 27),
            'machine3_raw': (27, 31),
            'machine3_process': (31, 39),
            'combiner': (39, 42),
            'primary_output': (42, 72),
            'machine4_process': (72, 79),
            'machine5_process': (79, 86),
            'secondary_output': (86, 116)
        }
    
    def identify_measurement_columns(self) -> Dict[str, List[str]]:
        """Identify primary and secondary measurement columns."""
        all_cols = self.df.columns.tolist()
        
        # Primary outputs
        p_start, p_end = self.COL_RANGES['primary_output']
        primary_cols = all_cols[p_start:p_end]
        
        # Secondary outputs
        s_start, s_end = self.COL_RANGES['secondary_output']
        secondary_cols = all_cols[s_start:s_end]
        
        # Separate controlled vs uncontrolled
        primary_controlled = [c for c in primary_cols if '.C.Actual' in c]
        primary_uncontrolled = [c for c in primary_cols if '.U.Actual' in c]
        primary_setpoints = [c for c in primary_cols if 'Setpoint' in c]
        
        secondary_controlled = [c for c in secondary_cols if '.C.Actual' in c]
        secondary_uncontrolled = [c for c in secondary_cols if '.U.Actual' in c]
        secondary_setpoints = [c for c in secondary_cols if 'Setpoint' in c]
        
        return {
            'primary_controlled': primary_controlled,
            'primary_uncontrolled': primary_uncontrolled,
            'primary_setpoints': primary_setpoints,
            'secondary_controlled': secondary_controlled,
            'secondary_uncontrolled': secondary_uncontrolled,
            'secondary_setpoints': secondary_setpoints
        }
    
    def analyze_column_quality(self, col: str) -> Dict[str, float]:
        """Analyze quality metrics for a column."""
        data = self.df[col]
        
        return {
            'missing_pct': data.isna().sum() / len(data) * 100,
            'mean': data.mean(),
            'std': data.std(),
            'cv': data.std() / abs(data.mean()) if data.mean() != 0 else np.inf,  # Coefficient of variation
            'range': data.max() - data.min(),
            'zeros_pct': (data == 0).sum() / len(data) * 100
        }
    
    def calculate_predictability_score(self, col: str) -> float:
        """
        Calculate predictability score (0-100, higher is better).
        
        Considers:
        - Low missing values (good)
        - Low coefficient of variation (more stable = easier to predict)
        - Low zero percentage (actual signal)
        - Sufficient variation (not constant)
        """
        metrics = self.analyze_column_quality(col)
        
        # Scoring components
        missing_score = max(0, 100 - metrics['missing_pct'])  # 100 if no missing
        
        # CV score: prefer moderate variation (not too noisy, not flat)
        cv = metrics['cv']
        if cv < 0.1:  # Too stable/flat
            cv_score = 50
        elif cv < 0.5:  # Good variation
            cv_score = 100
        elif cv < 1.0:  # Moderate noise
            cv_score = 75
        else:  # High noise
            cv_score = max(0, 100 - (cv - 1.0) * 20)
        
        zeros_score = max(0, 100 - metrics['zeros_pct'])  # Penalize high zeros
        
        # Combine scores
        total_score = (
            missing_score * 0.4 +  # Missing data is critical
            cv_score * 0.4 +        # Variation quality is important
            zeros_score * 0.2       # Zero values matter less
        )
        
        return total_score
    
    def rank_targets(self, columns: List[str]) -> List[Tuple[str, float, Dict]]:
        """Rank target columns by predictability."""
        rankings = []
        
        for col in columns:
            try:
                score = self.calculate_predictability_score(col)
                metrics = self.analyze_column_quality(col)
                rankings.append((col, score, metrics))
            except Exception as e:
                logger.warning(f"Failed to analyze {col}: {e}")
        
        # Sort by score descending
        rankings.sort(key=lambda x: x[1], reverse=True)
        
        return rankings
    
    def recommend_target(self) -> str:
        """Recommend the best target column to start with."""
        measurements = self.identify_measurement_columns()
        
        logger.info("\n" + "="*80)
        logger.info("ANALYZING PRIMARY CONTROLLED MEASUREMENTS")
        logger.info("="*80)
        
        primary_rankings = self.rank_targets(measurements['primary_controlled'])
        
        if not primary_rankings:
            logger.error("No primary controlled measurements found!")
            return None
        
        # Display top 5
        print("\nTop 5 Primary Targets (Ranked by Predictability):")
        print("-"*80)
        print(f"{'Rank':<6} {'Column Name':<50} {'Score':<8} {'CV':<8} {'Missing %':<10}")
        print("-"*80)
        
        for i, (col, score, metrics) in enumerate(primary_rankings[:5], 1):
            print(f"{i:<6} {col:<50} {score:>6.1f}   {metrics['cv']:>6.3f}   {metrics['missing_pct']:>8.2f}%")
        
        best_col, best_score, best_metrics = primary_rankings[0]
        
        print("\n" + "="*80)
        print("RECOMMENDATION")
        print("="*80)
        print(f"Start with: {best_col}")
        print(f"Predictability Score: {best_score:.1f}/100")
        print(f"\nMetrics:")
        print(f"  Mean: {best_metrics['mean']:.4f}")
        print(f"  Std Dev: {best_metrics['std']:.4f}")
        print(f"  Coefficient of Variation: {best_metrics['cv']:.4f}")
        print(f"  Missing Values: {best_metrics['missing_pct']:.2f}%")
        print(f"  Range: {best_metrics['range']:.4f}")
        print("="*80 + "\n")
        
        return best_col
    
    def generate_training_plan(self):
        """Generate a complete training plan."""
        measurements = self.identify_measurement_columns()
        
        print("\n" + "="*80)
        print("COMPLETE TRAINING PLAN")
        print("="*80)
        
        # Phase 1: Primary controlled measurements
        print("\n📊 PHASE 1: Primary Controlled Measurements (PRIORITY)")
        print("-"*80)
        primary_rankings = self.rank_targets(measurements['primary_controlled'])
        
        print(f"Found {len(primary_rankings)} primary controlled measurements")
        print("\nTraining Order (by predictability):")
        
        for i, (col, score, metrics) in enumerate(primary_rankings, 1):
            status = "⭐ BEST" if i == 1 else "✓ Good" if score > 70 else "⚠ Noisy" if score > 50 else "❌ Difficult"
            print(f"  {i:2d}. {status:12} {col:<45} Score: {score:5.1f}")
        
        # Phase 2: Secondary controlled measurements
        print("\n\n📊 PHASE 2: Secondary Controlled Measurements (OPTIONAL)")
        print("-"*80)
        secondary_rankings = self.rank_targets(measurements['secondary_controlled'])
        
        if secondary_rankings:
            print(f"Found {len(secondary_rankings)} secondary controlled measurements")
            print("Note: These are noisier according to your description")
            print("\nTraining Order:")
            
            for i, (col, score, metrics) in enumerate(secondary_rankings[:5], 1):
                print(f"  {i:2d}. {col:<45} Score: {score:5.1f}")
        else:
            print("No secondary controlled measurements found")
        
        # Phase 3: Uncontrolled measurements
        print("\n\n📊 PHASE 3: Uncontrolled Measurements (EXPLORATORY)")
        print("-"*80)
        print("These don't have setpoints, so prediction may be less actionable")
        
        if measurements['primary_uncontrolled']:
            print(f"Primary uncontrolled: {len(measurements['primary_uncontrolled'])} measurements")
        if measurements['secondary_uncontrolled']:
            print(f"Secondary uncontrolled: {len(measurements['secondary_uncontrolled'])} measurements")
        
        print("\n" + "="*80)
        print("RECOMMENDATION:")
        print("="*80)
        print("1. Start with the TOP 1 primary controlled measurement")
        print("2. Once working, train models for TOP 5 primary measurements")
        print("3. Then expand to all primary measurements (15 total)")
        print("4. Finally, try secondary measurements if needed")
        print("="*80 + "\n")
    
    def export_recommended_config(self, output_file: str = "recommended_target.txt"):
        """Export recommended configuration."""
        best_target = self.recommend_target()
        measurements = self.identify_measurement_columns()
        
        # Get input features
        _, combiner_end = self.COL_RANGES['combiner']
        feature_cols = self.df.columns[1:combiner_end].tolist()
        
        # Find setpoint
        setpoint = best_target.replace('.Actual', '.Setpoint')
        if setpoint in self.df.columns:
            feature_cols.append(setpoint)
        
        with open(output_file, 'w') as f:
            f.write("RECOMMENDED TRAINING CONFIGURATION\n")
            f.write("="*80 + "\n\n")
            f.write(f"Target Column: {best_target}\n")
            f.write(f"Number of Features: {len(feature_cols)}\n")
            f.write(f"Training Samples: {len(self.df)}\n\n")
            f.write("Python Code:\n")
            f.write("-"*80 + "\n")
            f.write("from train_manufacturing import train_manufacturing_model\n\n")
            f.write("result = train_manufacturing_model(\n")
            f.write(f"    csv_path='data/manufacturing_data.csv',\n")
            f.write(f"    target_col='{best_target}',\n")
            f.write(f"    model_name='manufacturing_best_target'\n")
            f.write(")\n")
        
        logger.info(f"Exported configuration to {output_file}")


def main():
    """Main function."""
    if len(sys.argv) < 2:
        print("Usage: python analyze_manufacturing_data.py <csv_file>")
        print("\nExample: python analyze_manufacturing_data.py data/manufacturing_data.csv")
        sys.exit(1)
    
    csv_path = sys.argv[1]
    
    try:
        analyzer = ManufacturingDataAnalyzer(csv_path)
        
        # Full analysis
        analyzer.generate_training_plan()
        
        # Export recommended config
        analyzer.export_recommended_config()
        
        print("\n✅ Analysis complete!")
        print("   See recommended_target.txt for training code")
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()