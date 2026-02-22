# Predict on a NEW dataset with the best ModernBERT model and save CSV
import os
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

# =========================
# Choose which best model to load: "regression" (built-in head) or "ordinal" (CORAL)
# =========================
CHOICE = "ordinal"  # "regression" or "ordinal"

# =========================
# Paths
# =========================
NEW_DATA_PATH = "../data/raw_after_2022_09.csv"
OUT_CSV_PATH  = "./raw_after_2022_09_with_predicted_aspect_score.csv"

CHECKPOINT_DIR = "./checkpoints"   # same as training code
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Auto-derived checkpoint paths (same naming as training code)
REG_CKPT_DIR  = os.path.join(CHECKPOINT_DIR, "best_regression_cls")
ORD_CKPT_PATH = os.path.join(CHECKPOINT_DIR, "best_ordinal.pt")

assert os.path.exists(NEW_DATA_PATH), f"New CSV not found at {NEW_DATA_PATH}"

# =========================
# Columns
# =========================
TARGET_COLS = ["story", "animation", "sound", "character", "enjoyment", "overall"]
TEXT_COL = "review"

# =========================
# ModernBERT config
# =========================
MODEL_NAME = "answerdotai/ModernBERT-base"
MAX_LEN = 2048
BATCH_SIZE = 8
NUM_WORKERS = 2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# =========================
# Inference Dataset / Collator (NO labels)
# =========================
class InferenceDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, text_col: str):
        self.texts = frame[text_col].astype(str).tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx]

class SimpleModernBertCollator:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch_texts):
        enc = self.tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return enc  # {"input_ids":..., "attention_mask":...}

# =========================
# CORAL Model parts (ModernBERT)
# =========================
class ModernBERTEncoder(nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        self.hidden = self.backbone.config.hidden_size

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        last_hidden = outputs.last_hidden_state  # [B, L, H]
        mask = attention_mask.unsqueeze(-1)      # [B, L, 1]
        pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return pooled

class CoralOrdinalHead(nn.Module):
    """
    CORAL: for each target, learn (K-1) binary classifiers for cumulative probabilities.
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

@torch.no_grad()
def coral_predict_class(logits: torch.Tensor) -> torch.Tensor:
    """
    logits: [B, T, K-1]
    returns: predicted class indices [B, T] in 0..K-1
    """
    probs = torch.sigmoid(logits)
    return (probs > 0.5).sum(dim=-1)

# =========================
# Predict helpers
# =========================
@torch.no_grad()
def predict_regression_built_in(model, loader):
    model.eval()
    preds = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            out = model(input_ids=input_ids, attention_mask=attn, return_dict=True)
            logits = out.logits  # [B, num_labels]
        preds.append(logits.detach().cpu().numpy())
    return np.vstack(preds)

@torch.no_grad()
def predict_ordinal_coral(ckpt_path, loader, model_name=MODEL_NAME, num_targets=6):
    ckpt = torch.load(ckpt_path, map_location=device)
    y_min = int(ckpt.get("y_min", 1))
    y_max = int(ckpt.get("y_max", 10))
    num_classes = y_max - y_min + 1

    enc = ModernBERTEncoder(model_name).to(device)
    head = CoralOrdinalHead(enc.hidden, num_targets=num_targets, num_classes=num_classes).to(device)

    enc.load_state_dict(ckpt["enc"])
    head.load_state_dict(ckpt["head"])
    enc.eval(); head.eval()

    preds = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            pooled = enc(input_ids, attn)
            logits = head(pooled)        # [B, T, K-1]
            idx = coral_predict_class(logits)  # [B, T] in 0..K-1
            scores = (idx + y_min).detach().cpu().numpy()  # ints in [y_min, y_max]

        preds.append(scores)

    return np.vstack(preds), y_min, y_max

# =========================
# Load data
# =========================
new_df = pd.read_csv(NEW_DATA_PATH)
if TEXT_COL not in new_df.columns:
    raise ValueError(f"Column '{TEXT_COL}' not found in the new dataset.")

infer_ds = InferenceDataset(new_df, TEXT_COL)
infer_loader = DataLoader(
    infer_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=SimpleModernBertCollator(tokenizer, MAX_LEN),
    num_workers=NUM_WORKERS,
    pin_memory=True,
)

# =========================
# Run inference
# =========================
if CHOICE.lower() == "regression":
    assert os.path.exists(REG_CKPT_DIR), f"Regression checkpoint dir not found: {REG_CKPT_DIR}"
    model_reg = AutoModelForSequenceClassification.from_pretrained(REG_CKPT_DIR).to(device)
    model_reg.config.problem_type = "regression"
    pred_array = predict_regression_built_in(model_reg, infer_loader)  # [N, 6]

    # (Optional) clip to a typical review scale if desired (uncomment if your labels were 1..10)
    # pred_array = np.clip(pred_array, 1, 10)

elif CHOICE.lower() == "ordinal":
    assert os.path.exists(ORD_CKPT_PATH), f"Ordinal checkpoint not found: {ORD_CKPT_PATH}"
    pred_array, y_min, y_max = predict_ordinal_coral(
        ORD_CKPT_PATH,
        infer_loader,
        num_targets=len(TARGET_COLS),
    )  # [N, 6] ints
    print(f"[Ordinal] predicted score range should be within: {y_min}..{y_max}")

else:
    raise ValueError("CHOICE must be 'regression' or 'ordinal'.")

# =========================
# Attach predictions and save
# =========================
if pred_array.shape[1] != len(TARGET_COLS):
    raise ValueError(f"Pred shape mismatch: got {pred_array.shape}, expected second dim={len(TARGET_COLS)}")

for i, col in enumerate(TARGET_COLS):
    new_df[col] = pred_array[:, i]

new_df.to_csv(OUT_CSV_PATH, index=False)
print(f"Saved predictions to: {OUT_CSV_PATH}")
new_df.head()