import os, gc
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Dict, Any

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score
from tqdm.auto import tqdm

print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# Paths
# =========================
DATA_PATH = "../data/reviews_cleaned.csv"
CHECKPOINT_DIR = "./checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

assert os.path.exists(DATA_PATH), f"CSV not found at {DATA_PATH}. Please upload it or update DATA_PATH."

df = pd.read_csv(DATA_PATH)
print("Columns:", list(df.columns))
print("Rows:", len(df))
df.head()

# =========================
# Configure columns & basic cleaning
# =========================
TARGET_COLS = ["story", "animation", "sound", "character", "enjoyment", "overall"]
TEXT_COL = "review"
ID_COL = "uid"

# Drop rows with missing text or missing targets
df = df.dropna(subset=[TEXT_COL] + TARGET_COLS).copy()

# Coerce numeric targets
for c in TARGET_COLS:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=TARGET_COLS)

print("After cleaning:", df.shape)

# Detect label range for ordinal setup (assumes contiguous integer scale)
y_min = int(np.floor(df[TARGET_COLS].min().min()))
y_max = int(np.ceil(df[TARGET_COLS].max().max()))
num_classes = (y_max - y_min + 1)
print(f"Detected score range across targets: {y_min}..{y_max} (classes={num_classes})")

# Train/val/test split
train_val, test_df = train_test_split(df, test_size=0.15, random_state=42, shuffle=True)
n_val = int(round(len(df) * 0.15))
train_df, val_df = train_test_split(train_val, test_size=n_val, random_state=42, shuffle=True)

print(len(train_df), len(val_df), len(test_df))

MODEL_NAME = "allenai/longformer-base-4096"
MAX_LEN = 2048
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# =========================
# Dataset / Collator
# =========================
class ReviewsDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, text_col: str, target_cols: List[str]):
        self.texts = frame[text_col].astype(str).tolist()
        self.targets = frame[target_cols].values.astype(float)
        self.ids = frame[ID_COL].astype(str).tolist() if ID_COL in frame.columns else [str(i) for i in range(len(frame))]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {
            "text": self.texts[idx],
            "labels_reg": torch.tensor(self.targets[idx], dtype=torch.float),
            "labels_ord": torch.tensor((self.targets[idx] - y_min).round().astype(int), dtype=torch.long),
            "uid": self.ids[idx],
        }

@dataclass
class DataCollatorLongformer:
    tokenizer: Any
    max_length: int

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        texts = [b["text"] for b in batch]
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        # Global attention: set the first token as global
        global_attention_mask = torch.zeros_like(enc["attention_mask"])
        global_attention_mask[:, 0] = 1

        labels_reg = torch.stack([b["labels_reg"] for b in batch])
        labels_ord = torch.stack([b["labels_ord"] for b in batch])

        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "global_attention_mask": global_attention_mask,
            "labels_reg": labels_reg,
            "labels_ord": labels_ord,
        }

collator = DataCollatorLongformer(tokenizer, max_length=MAX_LEN)

train_ds = ReviewsDataset(train_df, TEXT_COL, TARGET_COLS)
val_ds   = ReviewsDataset(val_df,   TEXT_COL, TARGET_COLS)
test_ds  = ReviewsDataset(test_df,  TEXT_COL, TARGET_COLS)

BATCH_SIZE = 8
NUM_WORKERS = 2

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  collate_fn=collator, num_workers=NUM_WORKERS, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, collate_fn=collator, num_workers=NUM_WORKERS, pin_memory=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, collate_fn=collator, num_workers=NUM_WORKERS, pin_memory=True)

# =========================
# Models
# =========================
class LongformerEncoder(nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        self.hidden = self.backbone.config.hidden_size

    def forward(self, input_ids, attention_mask, global_attention_mask):
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            global_attention_mask=global_attention_mask,
            return_dict=True,
        )
        last_hidden = outputs.last_hidden_state  # [B, L, H]

        # Mean pooling over valid tokens
        mask = attention_mask.unsqueeze(-1)  # [B, L, 1]
        summed = (last_hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        pooled = summed / counts  # [B, H]
        return pooled

class CoralOrdinalHead(nn.Module):
    """
    CORAL head: for each target, learn (K-1) binary classifiers for cumulative probabilities.
    """
    def __init__(self, in_dim: int, num_targets: int, num_classes: int):
        super().__init__()
        self.num_targets = num_targets
        self.num_classes = num_classes
        self.km1 = num_classes - 1
        self.fc = nn.Linear(in_dim, num_targets * self.km1)

    def forward(self, x):
        logits = self.fc(x)  # [B, T*(K-1)]
        return logits.view(-1, self.num_targets, self.km1)  # [B, T, K-1]

def coral_targets(y: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    y: [B, T] class indices 0..K-1
    returns: [B, T, K-1] indicators of y > t (t from 0..K-2)
    """
    km1 = num_classes - 1
    thresholds = torch.arange(km1, device=y.device).view(1, 1, km1)
    return (y.unsqueeze(-1) > thresholds).float()

@torch.no_grad()
def coral_predict_class(logits: torch.Tensor) -> torch.Tensor:
    """
    logits: [B, T, K-1]
    returns: predicted class indices [B, T] in 0..K-1
    """
    probs = torch.sigmoid(logits)
    return (probs > 0.5).sum(dim=-1)

# =========================
# Metrics
# =========================
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    out = {}
    maes, rmses, r2s = [], [], []
    for i, col in enumerate(TARGET_COLS):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        mae = mean_absolute_error(yt, yp)
        mse_val = mean_squared_error(yt, yp)
        rmse = float(np.sqrt(mse_val))
        r2 = r2_score(yt, yp)
        out[col] = {"MAE": mae, "RMSE": rmse, "R2": r2}
        maes.append(mae); rmses.append(rmse); r2s.append(r2)
    out["macro"] = {"MAE": float(np.mean(maes)),
                    "RMSE": float(np.mean(rmses)),
                    "R2": float(np.mean(r2s))}
    return out

def ordinal_metrics(y_true_scores: np.ndarray, y_pred_scores: np.ndarray) -> Dict[str, Any]:
    """
    Discrete integer evaluation (MAE + exact accuracy).
    """
    out = {}
    maes, accs = [], []
    for i, col in enumerate(TARGET_COLS):
        mae = mean_absolute_error(y_true_scores[:, i], y_pred_scores[:, i])
        acc = (y_true_scores[:, i] == y_pred_scores[:, i]).mean()
        out[col] = {"MAE": mae, "Acc": acc}
        maes.append(mae); accs.append(acc)
    out["macro"] = {"MAE": float(np.mean(maes)), "Acc": float(np.mean(accs))}
    return out

def print_metrics(title: str, metrics: Dict[str, Any]):
    print(f"\n== {title} ==")
    for k in TARGET_COLS:
        m = metrics[k]
        if "R2" in m:
            print(f"{k:<11}  MAE={m['MAE']:.4f}  RMSE={m['RMSE']:.4f}  R2={m['R2']:.4f}")
        else:
            print(f"{k:<11}  MAE={m['MAE']:.4f}  Acc={m['Acc']:.4f}")
    m = metrics["macro"]
    if "R2" in m:
        print(f"{'macro':<11}  MAE={m['MAE']:.4f}  RMSE={m['RMSE']:.4f}  R2={m['R2']:.4f}")
    else:
        print(f"{'macro':<11}  MAE={m['MAE']:.4f}  Acc={m['Acc']:.4f}")

def run_eval_ord(model_enc, head_ord, loader):
    model_enc.eval(); head_ord.eval()
    ys, ps = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            gmask = batch["global_attention_mask"].to(device)
            labels_ord = batch["labels_ord"].to(device)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                pooled = model_enc(input_ids, attn, gmask)
                logits = head_ord(pooled)
                pred_idx = coral_predict_class(logits)

            true_scores = (labels_ord + y_min).detach().cpu().numpy()
            pred_scores = (pred_idx + y_min).detach().cpu().numpy()
            ys.append(true_scores)
            ps.append(pred_scores)

    y = np.vstack(ys); p = np.vstack(ps)
    return ordinal_metrics(y, p)

# =========================
# Train Ordinal (CORAL)
# =========================
gc.collect(); torch.cuda.empty_cache()

encoder_ord = LongformerEncoder(MODEL_NAME).to(device)
head_ord = CoralOrdinalHead(encoder_ord.hidden, num_targets=len(TARGET_COLS), num_classes=num_classes).to(device)

EPOCHS = 8
LR = 2e-5
WEIGHT_DECAY = 0.01
GRAD_ACCUM_STEPS = 1

no_decay = ["bias", "LayerNorm.weight"]
optim_groups = [
    {
        "params": [p for n, p in list(encoder_ord.named_parameters()) + list(head_ord.named_parameters())
                   if not any(nd in n for nd in no_decay)],
        "weight_decay": WEIGHT_DECAY,
    },
    {
        "params": [p for n, p in list(encoder_ord.named_parameters()) + list(head_ord.named_parameters())
                   if any(nd in n for nd in no_decay)],
        "weight_decay": 0.0,
    },
]
optimizer = torch.optim.AdamW(optim_groups, lr=LR)
num_steps = (len(train_loader) // GRAD_ACCUM_STEPS) * EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * num_steps), num_steps)
scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

bce = nn.BCEWithLogitsLoss()
best_val = float("inf")

ordinal_ckpt_file = os.path.join(CHECKPOINT_DIR, "best_ordinal.pt")

for epoch in range(1, EPOCHS + 1):
    encoder_ord.train(); head_ord.train()
    pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"[Ord] Epoch {epoch}")
    optimizer.zero_grad(set_to_none=True)
    running = 0.0

    for step, batch in pbar:
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        gmask = batch["global_attention_mask"].to(device)
        y_idx = batch["labels_ord"].to(device)

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            pooled = encoder_ord(input_ids, attn, gmask)
            logits = head_ord(pooled)
            target = coral_targets(y_idx, num_classes)
            loss = bce(logits, target)

        scaler.scale(loss / GRAD_ACCUM_STEPS).backward()
        running += loss.item()

        if (step + 1) % GRAD_ACCUM_STEPS == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(list(encoder_ord.parameters()) + list(head_ord.parameters()), 1.0)
            scaler.step(optimizer); scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        if (step + 1) % (GRAD_ACCUM_STEPS * 5) == 0:
            pbar.set_postfix(loss=running / (GRAD_ACCUM_STEPS * 5))
            running = 0.0

    val_metrics = run_eval_ord(encoder_ord, head_ord, val_loader)
    print_metrics("Ordinal (CORAL) - Validation", val_metrics)

    if val_metrics["macro"]["MAE"] < best_val:
        best_val = val_metrics["macro"]["MAE"]
        torch.save(
            {"enc": encoder_ord.state_dict(), "head": head_ord.state_dict(), "y_min": y_min, "y_max": y_max},
            ordinal_ckpt_file
        )
        print(f"Saved best ordinal model to: {ordinal_ckpt_file}")

# Load best ordinal and test
ckpt = torch.load(ordinal_ckpt_file, map_location=device)
encoder_ord.load_state_dict(ckpt["enc"])
head_ord.load_state_dict(ckpt["head"])
test_metrics_ord = run_eval_ord(encoder_ord, head_ord, test_loader)
print_metrics("Ordinal (CORAL) - TEST", test_metrics_ord)

# =========================
# Built-in Regression (Longformer)
# =========================
gc.collect(); torch.cuda.empty_cache()

num_labels = len(TARGET_COLS)

model_reg = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels,
)
model_reg.config.problem_type = "regression"
model_reg.to(device)

EPOCHS = 8
LR = 2e-5
WEIGHT_DECAY = 0.01
GRAD_ACCUM_STEPS = 1

no_decay = ["bias", "LayerNorm.weight"]
optim_groups = [
    {
        "params": [p for n, p in model_reg.named_parameters() if not any(nd in n for nd in no_decay)],
        "weight_decay": WEIGHT_DECAY,
    },
    {
        "params": [p for n, p in model_reg.named_parameters() if any(nd in n for nd in no_decay)],
        "weight_decay": 0.0,
    },
]
optimizer = torch.optim.AdamW(optim_groups, lr=LR)
num_steps = (len(train_loader) // GRAD_ACCUM_STEPS) * EPOCHS
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(0.06 * num_steps),
    num_training_steps=num_steps
)
scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

best_val = float("inf")
reg_ckpt_dir = os.path.join(CHECKPOINT_DIR, "best_regression_cls")

def run_eval_reg_cls(model, loader):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            gmask = batch["global_attention_mask"].to(device)
            labels = batch["labels_reg"].cpu().numpy()

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                out = model(
                    input_ids=input_ids,
                    attention_mask=attn,
                    global_attention_mask=gmask,
                    return_dict=True,
                )
                logits = out.logits
            ys.append(labels)
            ps.append(logits.detach().cpu().numpy())

    y = np.vstack(ys); p = np.vstack(ps)
    return regression_metrics(y, p)

for epoch in range(1, EPOCHS + 1):
    model_reg.train()
    pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"[RegCLS] Epoch {epoch}")
    optimizer.zero_grad(set_to_none=True)
    running = 0.0

    for step, batch in pbar:
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        gmask = batch["global_attention_mask"].to(device)
        labels = batch["labels_reg"].to(device)

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            outputs = model_reg(
                input_ids=input_ids,
                attention_mask=attn,
                global_attention_mask=gmask,
                labels=labels,
                return_dict=True,
            )
            loss = outputs.loss

        scaler.scale(loss / GRAD_ACCUM_STEPS).backward()
        running += loss.item()

        if (step + 1) % GRAD_ACCUM_STEPS == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model_reg.parameters(), 1.0)
            scaler.step(optimizer); scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        if (step + 1) % (GRAD_ACCUM_STEPS * 5) == 0:
            pbar.set_postfix(loss=running / (GRAD_ACCUM_STEPS * 5))
            running = 0.0

    val_metrics = run_eval_reg_cls(model_reg, val_loader)
    print_metrics("Built-in Regression - Validation", val_metrics)

    if val_metrics["macro"]["MAE"] < best_val:
        best_val = val_metrics["macro"]["MAE"]
        model_reg.save_pretrained(reg_ckpt_dir)
        tokenizer.save_pretrained(reg_ckpt_dir)
        print(f"Saved best regression model to: {reg_ckpt_dir}")

# =========================
# Final: Load models and compare
# =========================
print("\n>>> Loading models for final evaluation...")

# Reload regression model
model_reg = AutoModelForSequenceClassification.from_pretrained(reg_ckpt_dir).to(device)
model_reg.eval()

# Reload ordinal model
ckpt = torch.load(ordinal_ckpt_file, map_location=device)
encoder_ord = LongformerEncoder(MODEL_NAME).to(device)
head_ord = CoralOrdinalHead(
    in_dim=encoder_ord.hidden,
    num_targets=len(TARGET_COLS),
    num_classes=(int(ckpt["y_max"]) - int(ckpt["y_min"]) + 1)
).to(device)
encoder_ord.load_state_dict(ckpt["enc"])
head_ord.load_state_dict(ckpt["head"])
encoder_ord.eval()
head_ord.eval()

saved_y_min = int(ckpt["y_min"])
saved_y_max = int(ckpt["y_max"])
print(f"Ordinal model range: {saved_y_min}-{saved_y_max}")

def get_fixed_5_bins(scores: np.ndarray) -> np.ndarray:
    """
    Map 1-10 scores to 1-5 bins:
      1-2->1, 3-4->2, 5-6->3, 7-8->4, 9-10->5
    """
    return np.ceil(scores / 2.0).astype(int)

def calculate_discrete_metrics(y_true: np.ndarray, y_pred: np.ndarray, feature_name: str) -> Dict[str, Any]:
    """
    Discrete evaluation only:
      - Round y_true and y_pred to integers
      - Clamp predictions to [saved_y_min, saved_y_max]
      - Report MAE, RMSE, Acc (Exact), Acc (5-Grp)
    """
    metrics = {"Target": feature_name}

    y_true_int = np.rint(y_true).astype(int)
    y_pred_int = np.clip(np.rint(y_pred), saved_y_min, saved_y_max).astype(int)

    mse = mean_squared_error(y_true_int, y_pred_int)
    metrics["RMSE"] = float(np.sqrt(mse))
    metrics["MAE"] = float(mean_absolute_error(y_true_int, y_pred_int))
    metrics["Acc"] = float(accuracy_score(y_true_int, y_pred_int))

    y_true_bin = get_fixed_5_bins(y_true_int)
    y_pred_bin = get_fixed_5_bins(y_pred_int)
    metrics["Acc (5-Grp)"] = float(accuracy_score(y_true_bin, y_pred_bin))

    return metrics

print("\n>>> Running inference on test set...")

true_labels_list = []
preds_reg_list = []
preds_ord_list = []

with torch.no_grad():
    for batch in tqdm(test_loader, desc="Testing"):
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        gmask = batch["global_attention_mask"].to(device)
        labels = batch["labels_reg"].cpu().numpy()

        # Regression forward (float logits)
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            out_reg = model_reg(
                input_ids=input_ids,
                attention_mask=attn,
                global_attention_mask=gmask,
                return_dict=True
            )
            p_reg = out_reg.logits.detach().cpu().numpy()

        # Ordinal forward (integer-decoded scores)
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            pooled = encoder_ord(input_ids, attn, gmask)
            logits_ord = head_ord(pooled)
            pred_idx = coral_predict_class(logits_ord)
            p_ord = (pred_idx + saved_y_min).detach().cpu().numpy()

        true_labels_list.append(labels)
        preds_reg_list.append(p_reg)
        preds_ord_list.append(p_ord)

Y_true = np.vstack(true_labels_list)
Y_pred_reg = np.vstack(preds_reg_list)
Y_pred_ord = np.vstack(preds_ord_list)

print(f"Inference complete. Shapes: True{Y_true.shape}, Reg{Y_pred_reg.shape}, Ord{Y_pred_ord.shape}")

print("\n>>> Calculating metrics...")

results_reg = []
results_ord = []

for i, col in enumerate(TARGET_COLS):
    results_reg.append(calculate_discrete_metrics(Y_true[:, i], Y_pred_reg[:, i], col))
    results_ord.append(calculate_discrete_metrics(Y_true[:, i], Y_pred_ord[:, i], col))

cols_order = ["Target", "MAE", "RMSE", "Acc", "Acc (5-Grp)"]

df_reg = pd.DataFrame(results_reg)[cols_order]
df_ord = pd.DataFrame(results_ord)[cols_order]

# Add macro average row
df_reg.loc["Macro Avg"] = df_reg.mean(numeric_only=True)
df_reg.at["Macro Avg", "Target"] = "Macro Average"

df_ord.loc["Macro Avg"] = df_ord.mean(numeric_only=True)
df_ord.at["Macro Avg", "Target"] = "Macro Average"

print("\n" + "#" * 60)
print("  EVALUATION RESULTS: Regression")
print("  * Metrics use round(pred) clipped to score range")
print("#" * 60)
print(df_reg.round(4).to_string(index=False))

print("\n" + "#" * 60)
print("  EVALUATION RESULTS: Ordinal CORAL")
print("#" * 60)
print(df_ord.round(4).to_string(index=False))
