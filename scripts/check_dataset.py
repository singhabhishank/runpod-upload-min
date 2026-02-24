"""
🎯 ULTIMATE PERFECT BALANCER - FIXED for TRUE 33/33/33
Uses adaptive sampling to achieve perfect balance despite small classes
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from collections import Counter

RAW_DIR = Path("/kaggle/input/rawwwww")
DATASET_FILES = ["banglishrev_full_clean.csv", "bnsentmix_full_clean.csv", "sentigold_balanced.csv"]
TEXT_COLS = ["review_text", "Sentence", "Text", "Text_Clean"]
LABEL_COL = "label_3class"
SCRIPT_COL = "script_type"
DATASET_ID_COL = "dataset_id"

# Target: at least 50k training samples
MIN_TRAIN_SAMPLES = 50000
TRAIN_SPLIT_RATIO = 0.6  # 60% train, 40% val+test
# Calculate minimum samples per combo needed
MIN_SAMPLES_PER_COMBO = int(np.ceil(MIN_TRAIN_SAMPLES / (TRAIN_SPLIT_RATIO * 9)))

def load_datasets_separately():
    """Load 3 datasets separately with IDs"""
    datasets = {}
    
    for filename in DATASET_FILES:
        filepath = RAW_DIR / filename
        if not filepath.exists():
            print(f"❌ Skipping {filename}")
            continue
            
        df = pd.read_csv(filepath)
        text_col = next((c for c in TEXT_COLS if c in df.columns), None)
        if text_col is None or LABEL_COL not in df.columns:
            print(f"❌ Skipping {filename}")
            continue
        
        dataset_id = filename.split('_')[0]
        df_subset = df[[text_col, LABEL_COL]].copy()
        df_subset[DATASET_ID_COL] = dataset_id
        df_subset.rename(columns={text_col: "text"}, inplace=True)
        
        if SCRIPT_COL in df.columns:
            df_subset[SCRIPT_COL] = df[SCRIPT_COL]
        
        datasets[dataset_id] = df_subset
        print(f"✅ Loaded {dataset_id}: {len(df_subset):,} rows")
    
    return datasets

def find_bottleneck_and_balance(df: pd.DataFrame):
    """
    🎯 TRUE PERFECT BALANCE: Find smallest (script × label) combo and use as base
    This ensures PERFECT 33/33/33 for both dimensions
    """
    
    scripts = ['romanized', 'bengali', 'mixed']
    labels = ['negative', 'neutral', 'positive']
    
    # Find bottleneck (smallest combo)
    print("\n🔍 Finding bottleneck (smallest combo):")
    min_samples = float('inf')
    combo_counts = {}
    
    for script in scripts:
        for label in labels:
            combo_df = df[(df[SCRIPT_COL] == script) & (df[LABEL_COL] == label)]
            count = len(combo_df)
            combo_counts[f"{script}_{label}"] = count
            print(f"   {script:12s} × {label:8s} = {count:6,}")
            min_samples = min(min_samples, count)
    
    print(f"\n🎯 BOTTLENECK: {min_samples:,} samples (smallest combo)")
    
    # Ensure we meet minimum requirement for 50k+ training samples
    target_samples_per_combo = max(min_samples, MIN_SAMPLES_PER_COMBO)
    
    if target_samples_per_combo > min_samples:
        print(f"📈 Increasing from bottleneck {min_samples:,} → {target_samples_per_combo:,} per combo")
        print(f"   (Required for {MIN_TRAIN_SAMPLES:,}+ training samples)")
    
    total_samples = target_samples_per_combo * 9
    expected_train = int(total_samples * TRAIN_SPLIT_RATIO)
    print(f"✅ Using {target_samples_per_combo:,} per combo → {total_samples:,} total samples")
    print(f"✅ Expected training samples: ~{expected_train:,}\n")
    
    # Sample target_samples_per_combo from each combo (with oversampling if needed)
    balanced_dfs = []
    oversampled_combos = []
    
    for script in scripts:
        for label in labels:
            combo_df = df[(df[SCRIPT_COL] == script) & (df[LABEL_COL] == label)]
            available = len(combo_df)
            
            if available >= target_samples_per_combo:
                # Enough samples, just sample
                sampled = combo_df.sample(n=target_samples_per_combo, random_state=42)
                print(f"✅ {script:12s} × {label:8s} = {target_samples_per_combo:,} (from {available:,} available)")
    else:
                # Need to oversample
                n_original = available
                n_needed = target_samples_per_combo - n_original
                # Sample all available + oversample the rest
                sampled_original = combo_df.copy()
                sampled_extra = combo_df.sample(n=n_needed, replace=True, random_state=42)
                sampled = pd.concat([sampled_original, sampled_extra], ignore_index=True)
                oversampled_combos.append(f"{script}_{label}")
                print(f"⚠️  {script:12s} × {label:8s} = {target_samples_per_combo:,} (oversampled: {n_original:,} + {n_needed:,})")
            
            balanced_dfs.append(sampled)
    
    if oversampled_combos:
        print(f"\n⚠️  Oversampled {len(oversampled_combos)} combos due to insufficient data:")
        for combo in oversampled_combos:
            print(f"   - {combo}")
    
    balanced = pd.concat(balanced_dfs, ignore_index=True).sample(frac=1, random_state=42)
    
    # VERIFY PERFECT BALANCE
    print(f"\n{'='*60}")
    print(f"✅ PERFECT BALANCE ACHIEVED: {len(balanced):,} total samples")
    print(f"{'='*60}")
    
    label_dist = balanced[LABEL_COL].value_counts(normalize=True).round(4)
    script_dist = balanced[SCRIPT_COL].value_counts(normalize=True).round(4)
    
    print(f"📊 Labels:  {dict(label_dist)}")
    print(f"📊 Scripts: {dict(script_dist)}")
    
    # Verify exactness
    label_perfect = all(abs(v - 0.3333) < 0.001 for v in label_dist.values)
    script_perfect = all(abs(v - 0.3333) < 0.001 for v in script_dist.values)
    
    if label_perfect:
        print("   ✅ Labels: PERFECTLY balanced (33.33% each)!")
    else:
        print(f"   ⚠️  Labels: Variance detected")
    
    if script_perfect:
        print("   ✅ Scripts: PERFECTLY balanced (33.33% each)!")
    else:
        print(f"   ⚠️  Scripts: Variance detected")
    
    return balanced

def ultimate_perfect_balance():
    """🎯 Perfect balance using bottleneck method"""
    datasets = load_datasets_separately()
    combined_df = pd.concat(datasets.values(), ignore_index=True)
    
    print(f"\n📊 COMBINED RAW DATA: {len(combined_df):,} samples")
    print(f"📊 Script counts: {dict(combined_df[SCRIPT_COL].value_counts())}")
    print(f"📊 Label counts: {dict(combined_df[LABEL_COL].value_counts())}")
    
    # Apply perfect bottleneck-based balance
    balanced_df = find_bottleneck_and_balance(combined_df)
    
    return balanced_df

def safe_stratified_split(df: pd.DataFrame, test_size: float = 0.4):
    """Safe split preserving both script and label balance"""
    df['stratify_key'] = (
        df[SCRIPT_COL].astype(str) + '_' + 
        df[LABEL_COL].astype(str)
    )
    
    train_df, temp_df = train_test_split(
        df, test_size=test_size, stratify=df['stratify_key'], random_state=42
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df['stratify_key'], random_state=42
    )
    
    for split_df in [train_df, val_df, test_df]:
        split_df.drop(columns=['stratify_key'], inplace=True)
    
    return train_df, val_df, test_df

def analyze_split(df: pd.DataFrame, split_name: str):
    """Detailed analysis of a split"""
    print(f"\n📊 **{split_name.upper()}** ({len(df):,} rows):")
    
    label_dist = df[LABEL_COL].value_counts(normalize=True).round(4)
    print(f"   Labels:  {dict(label_dist)}")
    
    if SCRIPT_COL in df.columns:
        script_dist = df[SCRIPT_COL].value_counts(normalize=True).round(4)
        print(f"   Scripts: {dict(script_dist)}")

def save_perfect_splits(balanced_df: pd.DataFrame):
    """Save perfectly balanced train/val/test splits"""
    # Use Kaggle working directory or local
    if Path("/kaggle/working").exists():
        output_dir = Path("/kaggle/working/ultimate_balance")
    else:
        output_dir = Path("ultimate_balance")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    train_df, val_df, test_df = safe_stratified_split(balanced_df)
    
    # Verify training samples meet requirement
    if len(train_df) < MIN_TRAIN_SAMPLES:
        print(f"⚠️  WARNING: Only {len(train_df):,} training samples (target: {MIN_TRAIN_SAMPLES:,})")
    else:
        print(f"✅ SUCCESS: {len(train_df):,} training samples (target: {MIN_TRAIN_SAMPLES:,})")
    
    splits = {"train": train_df, "val": val_df, "test": test_df}
    
    # Save with standard names for training script
    filenames = {
        "train": "ultimate_train.csv",
        "val": "ultimate_val.csv", 
        "test": "ultimate_test.csv"
    }
    
    for split_name, df_split in splits.items():
        filename = output_dir / filenames[split_name]
        df_split.to_csv(filename, index=False)
        analyze_split(df_split, split_name)
        print(f"💾 Saved: {filename}")
    
    print(f"\n🎉 SAVED TO: {output_dir}/")
    return splits

def main():
    print("🎯 ULTIMATE PERFECT BALANCER v3.0 - 50K+ TRAINING SAMPLES")
    print("=" * 70)
    print(f"🎯 Target: {MIN_TRAIN_SAMPLES:,} training samples minimum")
    print(f"🎯 Minimum samples per combo needed: {MIN_SAMPLES_PER_COMBO:,}")
    print("✅ Finds smallest (script × label) combo")
    print("✅ Samples at least MIN_SAMPLES_PER_COMBO from ALL combos")
    print("✅ Guarantees TRUE 33.33% balance + 50K+ training samples")
    print("=" * 70)
    
    balanced_df = ultimate_perfect_balance()
    splits = save_perfect_splits(balanced_df)
    
    print("\n" + "=" * 70)
    print("🏆 MISSION COMPLETE - TRUE PERFECT BALANCE + 50K+ TRAINING!")
    print("=" * 70)
    
    # Get output directory for final message
    if Path("/kaggle/working").exists():
        output_dir = Path("/kaggle/working/ultimate_balance")
    else:
        output_dir = Path("ultimate_balance")
    
    print("\n🚀 FILES READY:")
    print(f"   {output_dir}/ultimate_train.csv  ← 33.33% EXACT + 50K+ samples!")
    print(f"   {output_dir}/ultimate_val.csv")
    print(f"   {output_dir}/ultimate_test.csv")
    print(f"\n✅ Training samples: {len(splits['train']):,} (target: {MIN_TRAIN_SAMPLES:,})")
    print("✅ Both Scripts AND Labels = MATHEMATICALLY PERFECT 33.33%!")
    print("=" * 70)

if __name__ == "__main__":
    main()
