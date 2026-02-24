import os
import sys
from pathlib import Path
import warnings
import contextlib

# Critical environment setup (FIRST!)
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
warnings.filterwarnings('ignore')

@contextlib.contextmanager
def suppress_stderr():
    with open(os.devnull, 'w') as devnull:
        old_stderr = sys.stderr
        sys.stderr = devnull
        try:
            yield
        finally:
            sys.stderr = old_stderr

# Imports
import re
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

with suppress_stderr():
    from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
    from sklearn.metrics import classification_report, confusion_matrix, f1_score

# ==================== CONFIG ====================
if Path("/kaggle/input").exists():
    BALANCED_DIR = Path("/kaggle/input/ultimate-balance")
    OUTPUT_DIR = Path("/kaggle/working/outputs/sols_balanced_run")
else:
    _base_path = Path.cwd()
    BALANCED_DIR = _base_path / "outputs" / "balanced_data"
    OUTPUT_DIR = _base_path / "outputs" / "sols_balanced_run"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Model settings
BACKBONE_NAME = "hishab/titulm-llama-3.2-3b-v2.0"  # या 1b version
BATCH_SIZE = 4 if torch.cuda.is_available() else 2  # Reduced for memory
LR = 3e-4
EPOCHS = 5
MAX_LEN = 192
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}
IDX2LABEL = {v: k for k, v in LABEL_MAP.items()}

# ==================== SCRIPT DETECTOR ====================
class ScriptDetector:
    """Detect script type for each token"""
    
    @staticmethod
    def detect_script(text: str) -> str:
        """Returns: 'bengali', 'romanized', or 'mixed'"""
        bengali_chars = len(re.findall(r'[\u0980-\u09FF]', text))
        latin_chars = len(re.findall(r'[a-zA-Z]', text))
        total = bengali_chars + latin_chars
        
        if total == 0:
            return 'mixed'
        
        bengali_ratio = bengali_chars / total
        if bengali_ratio > 0.8:
            return 'bengali'
        elif bengali_ratio < 0.2:
            return 'romanized'
        else:
            return 'mixed'
    
    @staticmethod
    def get_script_ids(tokens, tokenizer):
        """Returns tensor of script IDs: 0=bengali, 1=romanized, 2=mixed"""
        script_map = {'bengali': 0, 'romanized': 1, 'mixed': 2}
        script_ids = []
        
        for token_id in tokens:
            token_text = tokenizer.decode([token_id], skip_special_tokens=False)
            script_type = ScriptDetector.detect_script(token_text)
            script_ids.append(script_map[script_type])
        
        return torch.tensor(script_ids)

# ==================== SOLS ADAPTER ====================
class SOLSAdapter(nn.Module):
    """Script-Orthography Latent Space Adapter"""
    
    def __init__(self, hidden_size=4096, num_scripts=3, adapter_size=512):  # Updated for Llama
        super().__init__()
        
        # Script embeddings
        self.script_embeddings = nn.Embedding(num_scripts, hidden_size)
        
        # Bottleneck adapter
        self.down_project = nn.Linear(hidden_size, adapter_size)
        self.activation = nn.GELU()
        self.up_project = nn.Linear(adapter_size, hidden_size)
        
        # Normalization
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, embeddings, script_ids):
        """Args:
        embeddings: [batch, seq_len, hidden_size]
        script_ids: [batch, seq_len]
        Returns: normalized_embeddings: [batch, seq_len, hidden_size]
        """
        # Add script information
        script_emb = self.script_embeddings(script_ids)
        combined = embeddings + script_emb
        
        # Adapter bottleneck
        down = self.down_project(combined)
        down = self.activation(down)
        down = self.dropout(down)
        up = self.up_project(down)
        
        # Residual + normalization
        output = self.layer_norm(embeddings + up)
        return output

# ==================== SOLS MODEL ====================
class SOLSModel(nn.Module):
    """SOLS + Frozen TituLLM + Sentiment Head"""
    
    def __init__(self, backbone_name, num_labels=3, freeze_backbone=True):
        super().__init__()
        
        print(f"Loading {backbone_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(backbone_name)
        
        # Add pad token if missing
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.backbone = AutoModel.from_pretrained(backbone_name)
        
        # Freeze backbone
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print(f"✓ Backbone frozen")
        
        # Get hidden size (Llama-3.2-3B = 4096)
        hidden_size = self.backbone.config.hidden_size
        
        # SOLS adapter (trainable)
        self.sols_adapter = SOLSAdapter(
            hidden_size=hidden_size,
            num_scripts=3,
            adapter_size=512
        )
        
        # Classification head (trainable)
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, num_labels)
        )
        
        self.script_detector = ScriptDetector()
    
    def forward(self, input_ids, attention_mask, labels=None):
        batch_size, seq_len = input_ids.shape
        
        # Get script IDs (batch processing)
        script_ids_list = []
        for i in range(batch_size):
            script_ids = self.script_detector.get_script_ids(
                input_ids[i].cpu().tolist(), 
                self.tokenizer
            )
            script_ids_list.append(script_ids)
        script_ids = torch.stack(script_ids_list).to(input_ids.device)
        
        # Get embeddings from frozen backbone
        with torch.no_grad():
            backbone_outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
        
        hidden_states = backbone_outputs.last_hidden_state
        
        # Pass through SOLS adapter
        normalized_hidden = self.sols_adapter(hidden_states, script_ids)
        
        # Mean pooling
        mask_expanded = attention_mask.unsqueeze(-1).expand(normalized_hidden.size()).float()
        sum_hidden = torch.sum(normalized_hidden * mask_expanded, 1)
        sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
        pooled_output = sum_hidden / sum_mask
        
        # Classification
        logits = self.classifier(pooled_output)
        
        # Loss
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
        
        return {
            'loss': loss,
            'logits': logits,
            'hidden_states': normalized_hidden
        }
    
    def count_trainable_parameters(self):
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        frozen = total - trainable
        
        print(f"\n{'='*60}")
        print(f"Parameter Breakdown:")
        print(f"{'='*60}")
        print(f"Total parameters: {total:,}")
        print(f"Trainable (SOLS+Head): {trainable:,} ({100*trainable/total:.2f}%)")
        print(f"Frozen (Backbone): {frozen:,} ({100*frozen/total:.2f}%)")
        print(f"{'='*60}\n")
        return trainable, frozen

# ==================== DATASET ====================
class TextDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.texts = df["text"].astype(str).tolist()
        self.labels = df["label_3class"].map(LABEL_MAP).tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
            padding=False,
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

def collate_fn(batch):
    input_ids = pad_sequence([b['input_ids'] for b in batch], batch_first=True, padding_value=0)
    attention_mask = pad_sequence([b['attention_mask'] for b in batch], batch_first=True, padding_value=0)
    labels = torch.stack([b['labels'] for b in batch])
    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels
    }

# ==================== EVALUATION FUNCTIONS ====================
def evaluate_model(model, loader, device):
    """Evaluate and return metrics"""
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0.0
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            
            if outputs['loss'] is not None:
                total_loss += outputs['loss'].item() * batch['labels'].size(0)
            
            preds = outputs['logits'].argmax(dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch['labels'].cpu().tolist())
    
    avg_loss = total_loss / len(all_labels)
    accuracy = sum([p == l for p, l in zip(all_preds, all_labels)]) / len(all_labels)
    
    return all_preds, all_labels, avg_loss, accuracy

# ==================== MAIN TRAINING ====================
def main():
    print(f"\n{'='*60}")
    print(f"SOLS + TituLLM - ULTIMATE BALANCED DATA Training")
    print(f"{'='*60}")
    print(f"Device: {DEVICE}")
    print(f"Backbone: {BACKBONE_NAME}")
    print(f"Balanced data dir: {BALANCED_DIR}")
    print(f"Output dir: {OUTPUT_DIR}\n")
    
    # ✅ FIXED: Load CORRECT filenames from ultimate_balance
    print("Loading ULTIMATE balanced datasets...")
    train_df = pd.read_csv(BALANCED_DIR / "/kaggle/input/ultimate-balance/ultimate_train.csv")
    val_df = pd.read_csv(BALANCED_DIR / "/kaggle/input/ultimate-balance/ultimate_val.csv")
    test_df = pd.read_csv(BALANCED_DIR / "/kaggle/input/ultimate-balance/ultimate_test.csv")
    
    print(f"\n✅ Loaded ULTIMATE balanced data:")
    print(f" Train: {len(train_df):,} rows")
    print(f" Val: {len(val_df):,} rows")
    print(f" Test: {len(test_df):,} rows\n")
    
    print("Train label distribution:")
    print(train_df['label_3class'].value_counts(normalize=True).round(3))
    
    if 'script_type' in train_df.columns:
        print("\nTrain script distribution:")
        print(train_df['script_type'].value_counts(normalize=True).round(3))
    
    # Initialize SOLS model
    print()
    model = SOLSModel(
        backbone_name=BACKBONE_NAME,
        num_labels=3,
        freeze_backbone=True
    ).to(DEVICE)
    
    model.count_trainable_parameters()
    
    # Create datasets
    train_ds = TextDataset(train_df, model.tokenizer, MAX_LEN)
    val_ds = TextDataset(val_df, model.tokenizer, MAX_LEN)
    test_ds = TextDataset(test_df, model.tokenizer, MAX_LEN)
    
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,  # Fixed for Kaggle
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )
    
    print(f"Batches - Train: {len(train_loader)}, Val: {len(val_loader)}, Test: {len(test_loader)}\n")
    
    # Optimizer (only trainable params)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR,
        weight_decay=0.01
    )
    
    # Scheduler
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )
    
    # Training loop
    def run_epoch(loader, train_mode: bool):
        model.train(train_mode)
        total_loss = 0.0
        total = 0
        correct = 0
        
        pbar = tqdm(loader, desc="Training" if train_mode else "Validation")
        for batch in pbar:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            
            if train_mode:
                optimizer.zero_grad()
            
            outputs = model(**batch)
            loss = outputs['loss']
            
            if train_mode:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
            
            total_loss += loss.item() * batch['labels'].size(0)
            preds = outputs['logits'].argmax(dim=-1)
            correct += (preds == batch['labels']).sum().item()
            total += batch['labels'].size(0)
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{(correct/total):.4f}'
            })
        
        return total_loss / total, correct / total
    
    # Training
    print(f"{'='*60}")
    print(f"Training for {EPOCHS} epochs on ULTIMATE BALANCED DATA")
    print(f"{'='*60}\n")
    
    best_val_acc = -1
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        print("-" * 60)
        
        train_loss, train_acc = run_epoch(train_loader, True)
        val_loss, val_acc = run_epoch(val_loader, False)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"\ntrain loss {train_loss:.4f} acc {train_acc:.4f} | val loss {val_loss:.4f} acc {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
            }, OUTPUT_DIR / "best_sols_balanced.pt")
            print(f" → Best model saved (val_acc: {val_acc:.4f})")
    
    # Save training history
    pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)
    
    # Final evaluation on test set
    print(f"\n{'='*60}")
    print("Final Evaluation on Test Set")
    print(f"{'='*60}\n")
    
    # Load best model
    checkpoint = torch.load(OUTPUT_DIR / "best_sols_balanced.pt", map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded best model from epoch {checkpoint['epoch']+1}")
    
    # Evaluate test
    test_preds, test_labels, test_loss, test_acc = evaluate_model(model, test_loader, DEVICE)
    
    # Enhanced Confusion Matrix
    cm = confusion_matrix(test_labels, test_preds, labels=list(IDX2LABEL.keys()))
    print(f"\n{'='*60}")
    print("CONFUSION MATRIX (Rows=True Label, Cols=Predicted)")
    print(f"{'='*60}")
    label_names = [IDX2LABEL[i] for i in IDX2LABEL.keys()]
    header_label = "True\\Pred"
    print(f"{header_label:>12}", end="")
    for name in label_names:
        print(f"{name:>12}", end="")
    print()
    for i, name in enumerate(label_names):
        print(f"{name:>12}", end="")
        for j in range(len(label_names)):
            print(f"{cm[i, j]:>12}", end="")
        print()
    print(f"{'='*60}")
    
    # Classification report with emphasis on neutral (hardest class)
    print(f"\n{'='*60}")
    print("CLASSIFICATION REPORT (Note: Neutral is typically the hardest class)")
    print(f"{'='*60}")
    print(classification_report(
        test_labels,
        test_preds,
        labels=list(IDX2LABEL.keys()),
        target_names=list(IDX2LABEL.values()),
        digits=4
    ))
    
    # Macro F1
    macro_f1 = f1_score(test_labels, test_preds, average='macro')
    print(f"Macro F1-Score: {macro_f1:.4f}\n")
    
    # ==================== PER-SCRIPT EVALUATION (KEY CONTRIBUTION) ====================
    print(f"{'='*60}")
    print("PER-SCRIPT EVALUATION (SOLS Key Contribution)")
    print(f"{'='*60}\n")
    
    # Get script types for test data
    test_scripts = test_df['script_type'].tolist() if 'script_type' in test_df.columns else None
    
    script_results = {}
    if test_scripts is not None:
        script_types = ['bengali', 'romanized', 'mixed']
        
        for script in script_types:
            # Get indices for this script
            script_indices = [i for i, s in enumerate(test_scripts) if s == script]
            if len(script_indices) == 0:
                continue
            
            # Get predictions and labels for this script
            script_preds = [test_preds[i] for i in script_indices]
            script_labels = [test_labels[i] for i in script_indices]
            
            # Calculate metrics
            script_acc = sum([p == l for p, l in zip(script_preds, script_labels)]) / len(script_labels)
            script_f1 = f1_score(script_labels, script_preds, average='macro', labels=list(IDX2LABEL.keys()), zero_division=0)
            
            script_results[script] = {
                'accuracy': script_acc,
                'macro_f1': script_f1,
                'num_samples': len(script_indices)
            }
            
            print(f"📊 {script.upper()} Script:")
            print(f"   Samples: {len(script_indices):,}")
            print(f"   Accuracy: {script_acc:.4f} ({script_acc*100:.2f}%)")
            print(f"   Macro F1: {script_f1:.4f}")
            
            # Per-class F1 for this script
            script_f1_per_class = f1_score(script_labels, script_preds, average=None, labels=list(IDX2LABEL.keys()), zero_division=0)
            print(f"   Per-class F1: ", end="")
            for idx, label_name in enumerate([IDX2LABEL[i] for i in IDX2LABEL.keys()]):
                print(f"{label_name}={script_f1_per_class[idx]:.4f}", end="")
                if idx < len(script_f1_per_class) - 1:
                    print(", ", end="")
            print("\n")
        
        # Calculate Script-Gap (key metric)
        if len(script_results) > 1:
            script_accs = [script_results[s]['accuracy'] for s in script_results.keys()]
            max_acc = max(script_accs)
            min_acc = min(script_accs)
            script_gap = max_acc - min_acc
            
            print(f"{'='*60}")
            print("SCRIPT-GAP ANALYSIS (Lower is Better - SOLS reduces this gap)")
            print(f"{'='*60}")
            print(f"Best script accuracy: {max_acc:.4f} ({max_acc*100:.2f}%)")
            print(f"Worst script accuracy: {min_acc:.4f} ({min_acc*100:.2f}%)")
            print(f"🎯 SCRIPT-GAP: {script_gap:.4f} ({script_gap*100:.2f} percentage points)")
            print(f"{'='*60}\n")
    else:
        print("⚠️  Script type information not available in test data\n")
        script_gap = None
    
    # Save results
    results = {
        'test_loss': test_loss,
        'test_accuracy': test_acc,
        'macro_f1': macro_f1,
        'best_val_acc': best_val_acc,
        'confusion_matrix': cm.tolist(),
        'per_script_results': script_results if test_scripts is not None else None,
        'script_gap': script_gap if test_scripts is not None else None
    }
    
    import json
    with open(OUTPUT_DIR / "test_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    # Final summary
    print(f"{'='*60}")
    print("FINAL RESULTS - SOLS + TituLLM (ULTIMATE BALANCED DATA)")
    print(f"{'='*60}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Best Val Acc: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    
    if script_gap is not None:
        print(f"\n🎯 SCRIPT-GAP (SOLS Contribution): {script_gap:.4f} ({script_gap*100:.2f} pp)")
        print(f"   (Lower gap = better script-agnostic performance)")
    
    print(f"\nResults saved to: {OUTPUT_DIR}")
    print(f" - best_sols_balanced.pt")
    print(f" - training_history.csv")
    print(f" - test_results.json (includes per-script metrics)")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()
