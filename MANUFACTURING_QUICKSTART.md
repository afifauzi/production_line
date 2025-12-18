# Manufacturing Process ML - Quick Start Guide

## 🎯 Your Data Structure

Your multi-stage manufacturing process has:
- **3 parallel machines** (Stage 1) → Combiner
- **15 PRIMARY measurements** after combiner (Main goal)
- **2 serial machines** (Stage 2)  
- **15 SECONDARY measurements** after Stage 2 (Nice-to-have, noisy)

**Total columns:** ~116 columns with these ranges:
- Columns 0-41: Input features (ambient, machines, combiner)
- Columns 42-71: **PRIMARY outputs to predict** ⭐
- Columns 72-85: Stage 2 processing
- Columns 86-115: SECONDARY outputs (noisier)

## 📋 Step-by-Step: Start Training

### Step 1: Analyze Your Data First

This script will automatically recommend the BEST column to predict:

```bash
python analyze_manufacturing_data.py data/your_manufacturing_data.csv
```

**What it does:**
- ✅ Identifies all measurement columns automatically
- ✅ Ranks them by predictability (missing data, noise, variation)
- ✅ Recommends the best starting target
- ✅ Creates a training plan for all 15 measurements
- ✅ Exports ready-to-use training code

**Output example:**
```
Top 5 Primary Targets (Ranked by Predictability):
Rank   Column Name                          Score    CV       Missing %
1      Stage1.Output.Zone1.C.Actual         92.3     0.145    0.00%    ⭐ START HERE
2      Stage1.Output.Zone3.C.Actual         87.1     0.234    0.12%
3      Stage1.Output.Zone5.C.Actual         85.6     0.267    0.00%
4      Stage1.Output.Zone2.C.Actual         82.4     0.312    0.50%
5      Stage1.Output.Zone8.C.Actual         79.8     0.389    0.00%
```

### Step 2: Train Your First Model

Use the recommended target from Step 1:

```bash
python train_manufacturing.py
```

Or specify a target manually:

```python
from train_manufacturing import train_manufacturing_model

result = train_manufacturing_model(
    csv_path="data/manufacturing_data.csv",
    target_col=None,  # Use recommended, or specify like "Stage1.Output.Zone1.C.Actual"
    model_name="my_first_model"
)
```

**What happens:**
- ✅ Automatically extracts 41 input features
- ✅ Adds corresponding setpoint as a feature
- ✅ Normalizes all data
- ✅ Handles missing values
- ✅ Trains PyTorch model with early stopping
- ✅ Saves checkpoints
- ✅ Logs to database and TensorBoard

### Step 3: Monitor Training

**Option A: Web Dashboard (Best)**
```bash
python training_dashboard.py
# Open: http://localhost:5000
```

**Option B: TensorBoard**
```bash
tensorboard --logdir=runs_manufacturing
# Open: http://localhost:6006
```

**Option C: Command Line**
```bash
python monitor_cli.py list
python monitor_cli.py show my_first_model
python monitor_cli.py watch my_first_model  # Real-time updates
```

### Step 4: Train All 15 Primary Measurements

Once your first model works, train all primary targets:

```python
from train_manufacturing import train_all_primary_targets

results = train_all_primary_targets(
    csv_path="data/manufacturing_data.csv",
    max_parallel=4  # Train 4 at once
)
```

This will:
- Train 15 models (one per measurement)
- Each uses ~41 input features
- Automatic naming: `primary_target_00_Zone1`, `primary_target_01_Zone2`, etc.
- Track all in one database

## 🎓 Understanding Column Types

Your data has specific naming conventions:

| Pattern | Meaning | Example | Should Predict? |
|---------|---------|---------|-----------------|
| `*.C.Setpoint` | Target/Setpoint for controlled variable | `Zone1.C.Setpoint` | ❌ No (use as input) |
| `*.C.Actual` | Actual controlled measurement | `Zone1.C.Actual` | ✅ **YES - Primary goal!** |
| `*.U.Actual` | Uncontrolled variable | `Pressure.U.Actual` | ⚠️ Optional |

## 📊 What to Predict (Priority Order)

### Priority 1: Primary Controlled Measurements
**Columns 42-71, specifically `*.C.Actual` columns**

These are your main business goal:
- Less noisy
- Have setpoints (targets)
- Actionable predictions

**Start with:** The column ranked #1 by the analyzer (usually highest quality data)

### Priority 2: Other Primary Measurements
After first model works, expand to all 15 primary measurements

### Priority 3: Secondary Measurements (Optional)
**Columns 86-115**
- More noisy (per your description)
- Harder to predict
- Lower business priority

## 🔍 Column Selection Strategy

The analyzer ranks columns by:

1. **Missing Data** (0% is best)
2. **Coefficient of Variation** (0.1-0.5 is ideal)
   - Too low = flat/constant (nothing to learn)
   - Too high = very noisy (hard to predict)
3. **Zero Percentage** (low is better)

**Example Good Target:**
- Missing: 0%
- CV: 0.15 (moderate variation, not too noisy)
- Score: 90+

**Example Bad Target:**
- Missing: 5%
- CV: 2.5 (very noisy)
- Score: 40

## 🚀 Complete Workflow

```bash
# 1. Analyze data and get recommendation
python analyze_manufacturing_data.py data/manufacturing_data.csv

# 2. Train first model (recommended target)
python train_manufacturing.py

# 3. Start monitoring dashboard
python training_dashboard.py &

# 4. Start TensorBoard
tensorboard --logdir=runs_manufacturing &

# 5. Watch training progress
python monitor_cli.py watch manufacturing_primary_first

# 6. Once working, train all 15 primary targets
python -c "from train_manufacturing import train_all_primary_targets; train_all_primary_targets('data/manufacturing_data.csv')"

# 7. Check best models
python monitor_cli.py best --top 15
```

## 📈 Expected Results

**Good model performance:**
- Validation loss decreases smoothly
- No overfitting (train and val loss close)
- Early stopping after 10-20 epochs typically

**If model not learning:**
1. Check the predictability score (>70 is good)
2. Try different target (use analyzer's #2 or #3 recommendation)
3. Increase epochs or adjust learning rate
4. Check for data quality issues

## 💡 Tips

1. **Start simple**: Train ONE model on the best target first
2. **Use the analyzer**: It ranks targets by quality automatically
3. **Include setpoints**: The code automatically adds setpoints as features
4. **Monitor everything**: Use the dashboard to track all 15 models
5. **Compare models**: Use `monitor_cli.py compare` to find best architecture

## 🆘 Troubleshooting

**"No columns found"**
- Check CSV column names match the patterns (`.C.Actual`, `.Setpoint`)
- Ensure columns 42-71 contain primary measurements

**"Model not improving"**
- Target might be too noisy (check predictability score)
- Try a different target from the top 5 list
- Increase model capacity: `hidden_sizes=[256, 128, 64]`

**"Out of memory"**
- Reduce batch_size: `batch_size=32` or `batch_size=16`
- Reduce model size: `hidden_sizes=[64, 32]`

## 📞 Next Steps

After training completes:
1. Check database: `sqlite3 manufacturing_training.db`
2. Find best model: `SELECT * FROM training_runs ORDER BY best_val_loss LIMIT 1;`
3. Load checkpoint: `torch.load('checkpoints/model_name/best_model.pt')`
4. Deploy to production: Use `main.py` for real-time inference