import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from types import SimpleNamespace
import os


# =========================
#  Utility: metrics
# =========================

def rmse(pred, true):
    pred = pred.reshape(-1)
    true = true.reshape(-1)
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def mae(pred, true):
    pred = pred.reshape(-1)
    true = true.reshape(-1)
    return float(np.mean(np.abs(pred - true)))


# =========================
#  Datasets
# =========================

class CFMTrainDataset(Dataset):
    """
    For CFM train:
      columns: [user, item, rating, c1, c2, ..., cC]
    """

    def __init__(self, df, criteria_num):
        vals = df.values
        self.users = vals[:, 0].astype(np.int64)
        self.items = vals[:, 1].astype(np.int64)
        self.ratings = vals[:, 2].astype(np.float32)
        self.sub_ratings = vals[:, 3:3 + criteria_num].astype(np.float32)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        return (self.users[idx],
                self.items[idx],
                self.ratings[idx],
                self.sub_ratings[idx])


class TestDataset(Dataset):
    """For val/test: [user, item, rating] (no criteria)."""

    def __init__(self, df):
        vals = df.values
        self.users = vals[:, 0].astype(np.int64)
        self.items = vals[:, 1].astype(np.int64)
        self.ratings = vals[:, 2].astype(np.float32)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        return (self.users[idx],
                self.items[idx],
                self.ratings[idx])


# =========================
#  Model: CFM
# =========================

class CFM(nn.Module):
    """
    Criteria Fusion Model in PyTorch:
      - global branch (user/item embeddings + biases + fixed global mean)
      - criteria branch (per-criterion embeddings + biases + fixed per-criterion means)
      - fusion: (1 - alpha) * global_pred + alpha * f(sub_pred)

    This version ONLY uses predicted sub-ratings for fusion.
    """

    def __init__(self, num_users, num_items, K,
                 criteria_num,
                 global_mean,
                 sub_means,
                 alpha=0.01,
                 lambd=0.01,
                 min_rating=1.0,
                 max_rating=10.0,
                 use_attention: bool = False):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.K = K
        self.criteria_num = criteria_num
        self.alpha = alpha
        self.lambd = lambd
        self.min_rating = min_rating
        self.max_rating = max_rating
        self.use_attention = use_attention

        # ===== Global branch =====
        self.user_emb = nn.Embedding(num_users, K)
        self.item_emb = nn.Embedding(num_items, K)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)

        self.register_buffer(
            "global_bias",
            torch.tensor([float(global_mean)], dtype=torch.float32)
        )

        nn.init.normal_(self.user_emb.weight, std=0.1 / (K ** 0.5))
        nn.init.normal_(self.item_emb.weight, std=0.1 / (K ** 0.5))
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

        # ===== Criteria branch =====
        self.user_sub = nn.Embedding(num_users, K * criteria_num)
        self.item_sub = nn.Embedding(num_items, K * criteria_num)
        self.user_sub_bias = nn.Embedding(num_users, criteria_num)
        self.item_sub_bias = nn.Embedding(num_items, criteria_num)

        nn.init.normal_(self.user_sub.weight, std=0.1 / (K ** 0.5))
        nn.init.normal_(self.item_sub.weight, std=0.1 / (K ** 0.5))
        nn.init.zeros_(self.user_sub_bias.weight)
        nn.init.zeros_(self.item_sub_bias.weight)

        self.register_buffer(
            "global_sub_bias",
            torch.tensor(sub_means, dtype=torch.float32)
        )

        # ===== Fusion head =====
        if not self.use_attention:
            self.regressor = nn.Linear(criteria_num, 1)
        else:
            self.attn_net = nn.Sequential(
                nn.Linear(2 * K, K),
                nn.ReLU(),
                nn.Linear(K, criteria_num)
            )

    def forward(self, user, item, clamp=False):
        B = user.size(0)

        # ----- Global branch -----
        u = self.user_emb(user)                       # [B,K]
        v = self.item_emb(item)                       # [B,K]
        dot = (u * v).sum(dim=-1, keepdim=True)       # [B,1]

        bu = self.user_bias(user)                     # [B,1]
        bi = self.item_bias(item)                     # [B,1]

        global_pred = (dot + self.global_bias + bu + bi).squeeze(-1)  # [B]

        # ----- Criteria branch -----
        u_sub = self.user_sub(user).view(B, self.K, self.criteria_num)  # [B,K,C]
        v_sub = self.item_sub(item).view(B, self.K, self.criteria_num)  # [B,K,C]

        sub_dot = (u_sub * v_sub).sum(dim=1)          # [B,C]
        bs_u = self.user_sub_bias(user)               # [B,C]
        bs_i = self.item_sub_bias(item)               # [B,C]

        sub_pred = sub_dot + self.global_sub_bias + bs_u + bs_i        # [B,C]

        # ----- Fusion -----
        if not self.use_attention:
            crit_score = self.regressor(sub_pred).squeeze(-1)          # [B]
            fused = (1.0 - self.alpha) * global_pred + self.alpha * crit_score
            attn_weights = None
        else:
            ctx = torch.cat([u, v], dim=-1)                           # [B,2K]
            attn_logits = self.attn_net(ctx)                          # [B,C]
            attn_weights = torch.softmax(attn_logits / 0.5, dim=-1)
            attn_score = (attn_weights * sub_pred).sum(dim=-1)        # [B]
            fused = (1.0 - self.alpha) * global_pred + self.alpha * attn_score

        if clamp:
            sub_pred = torch.clamp(sub_pred, self.min_rating, self.max_rating)
            fused = torch.clamp(fused, self.min_rating, self.max_rating)
            global_pred = torch.clamp(global_pred, self.min_rating, self.max_rating)

        return fused, sub_pred, global_pred, attn_weights


# =========================
#  Training / Evaluation
# =========================

def l2_regularization(model, users, items,
                      u_reg, i_reg, bias_reg, regression_reg):
    reg = 0.0

    u_ids = users.unique()
    i_ids = items.unique()

    # Global branch
    u_w = model.user_emb(u_ids)
    i_w = model.item_emb(i_ids)
    bu = model.user_bias(u_ids)
    bi = model.item_bias(i_ids)
    reg += u_reg * 0.5 * u_w.pow(2).sum()
    reg += i_reg * 0.5 * i_w.pow(2).sum()
    reg += bias_reg * 0.5 * (bu.pow(2).sum() + bi.pow(2).sum())

    # Criteria branch
    u_sub_w = model.user_sub(u_ids)
    i_sub_w = model.item_sub(i_ids)
    bu_sub = model.user_sub_bias(u_ids)
    bi_sub = model.item_sub_bias(i_ids)
    reg += u_reg * 0.5 * u_sub_w.pow(2).sum()
    reg += i_reg * 0.5 * i_sub_w.pow(2).sum()
    reg += bias_reg * 0.5 * (bu_sub.pow(2).sum() + bi_sub.pow(2).sum())

    # Head regularization
    if model.use_attention:
        for p in model.attn_net.parameters():
            reg += regression_reg * 0.5 * p.pow(2).sum()
    else:
        reg += regression_reg * 0.5 * model.regressor.weight.pow(2).sum()
        reg += regression_reg * 0.5 * model.regressor.bias.pow(2).sum()

    return reg


def evaluate(model, data_loader, device):
    model.eval()
    all_pred = []
    all_true = []
    with torch.no_grad():
        for users, items, ratings in data_loader:
            users = users.to(device)
            items = items.to(device)
            ratings = ratings.to(device)

            fused, _, _, _ = model(users, items, clamp=True)
            all_pred.append(fused.cpu().numpy())
            all_true.append(ratings.cpu().numpy())

    all_pred = np.concatenate(all_pred)
    all_true = np.concatenate(all_true)
    return rmse(all_pred, all_true), mae(all_pred, all_true), all_pred


def train_cfm(args, train_df, val_df, num_users, num_items, device):
    global_mean = float(train_df.values[:, 2].mean())
    sub_means = train_df.values[:, 3:3 + args.criteriaNum].mean(axis=0).astype(np.float32)

    model = CFM(
        num_users, num_items, args.K,
        criteria_num=args.criteriaNum,
        global_mean=global_mean,
        sub_means=sub_means,
        alpha=args.alpha,
        lambd=args.lam,
        min_rating=args.minR,
        max_rating=args.maxR,
        use_attention=args.useAttn
    ).to(device)

    train_ds = CFMTrainDataset(train_df, args.criteriaNum)
    val_ds = TestDataset(val_df)

    train_loader = DataLoader(train_ds, batch_size=args.batchSize, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batchSize, shuffle=False, num_workers=0)

    optim_cls = {
        'adam': torch.optim.Adam,
        'sgd': torch.optim.SGD,
        'rmsprop': torch.optim.RMSprop,
        'adagrad': torch.optim.Adagrad
    }.get(args.learner.lower(), torch.optim.Adam)

    optimizer = optim_cls(model.parameters(), lr=args.lr)
    mse_loss = nn.MSELoss()

    best_val_rmse = float('inf')
    best_val_mae = None
    best_epoch = None
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for users, items, ratings, sub_ratings in train_loader:
            users = users.to(device)
            items = items.to(device)
            ratings = ratings.to(device)
            sub_ratings = sub_ratings.to(device)

            optimizer.zero_grad()

            fused_pred, sub_pred, _, _ = model(users, items, clamp=False)

            rating_loss = mse_loss(fused_pred, ratings)

            sub_diff = sub_pred - sub_ratings
            sub_loss = 0.5 * torch.mean(sub_diff.pow(2))

            reg_loss = l2_regularization(
                model, users, items,
                u_reg=args.uR,
                i_reg=args.iR,
                bias_reg=args.biasR,
                regression_reg=args.regressionR
            )

            loss = rating_loss + args.lam * sub_loss + reg_loss
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * users.size(0)

        train_loss = running_loss / len(train_ds)
        val_rmse, val_mae, _ = evaluate(model, val_loader, device)

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_val_mae = val_mae
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"[CFM] Epoch {epoch}/{args.epochs} "
              f"trainLoss={train_loss:.4f} "
              f"valRMSE={val_rmse:.4f} valMAE={val_mae:.4f}")

    model.load_state_dict(best_state)

    print(f"[CFM] Best validation at epoch {best_epoch}: "
          f"RMSE={best_val_rmse:.4f}, MAE={best_val_mae:.4f}")

    return model, best_val_rmse, best_val_mae


def run_with_args(args):
    device = torch.device('cuda' if args.GPU > 0 and torch.cuda.is_available() else 'cpu')
    print("Using device:", device)

    # ----- load train / val / test -----
    base_dir = os.path.join("datasets", args.dataset)
    train_path = os.path.join(base_dir, "train.tsv")  # [u, i, overall, c1..cC]
    val_path = os.path.join(base_dir, "val.tsv")      # [u, i, overall]
    test_path = os.path.join(base_dir, "test.tsv")    # [u, i, overall]

    train = pd.read_csv(train_path, sep='\t', header=None)
    val = pd.read_csv(val_path, sep='\t', header=None)
    test = pd.read_csv(test_path, sep='\t', header=None)

    # infer #users / #items from union
    user_num = int(max(train.values[:, 0].max(),
                       val.values[:, 0].max(),
                       test.values[:, 0].max())) + 1
    item_num = int(max(train.values[:, 1].max(),
                       val.values[:, 1].max(),
                       test.values[:, 1].max())) + 1

    print(f"#users={user_num}, #items={item_num}")

    # train CFM (using val as early-stopping criterion)
    model, best_val_rmse, best_val_mae = train_cfm(
        args, train_df=train, val_df=val,
        num_users=user_num, num_items=item_num,
        device=device
    )
    print(f"Best validation RMSE: {best_val_rmse:.4f}, MAE: {best_val_mae:.4f}")

    # test
    test_ds = TestDataset(test)
    test_loader = DataLoader(test_ds, batch_size=args.batchSize, shuffle=False, num_workers=0)
    test_rmse, test_mae, test_pred = evaluate(model, test_loader, device)

    print("Test RMSE:", test_rmse)
    print("Test MAE:", test_mae)

    # save model checkpoint
    os.makedirs('checkpoints', exist_ok=True)
    attn_tag = "attn" if getattr(args, "useAttn", False) else "noAttn"
    ckpt_name = (
        f"checkpoints/CFM_{args.dataset}"
        f"_{attn_tag}"
        f"_TEST_RMSE{test_rmse:.4f}_MAE{test_mae:.4f}.pt"
    )

    payload = {
        'args': vars(args),
        'state_dict': model.state_dict(),
        'num_users': user_num,
        'num_items': item_num
    }
    torch.save(payload, ckpt_name)
    print("Saved model checkpoint to", ckpt_name)

    return model, ckpt_name


if __name__ == '__main__':

    # ===== 1) load raw csv =====
    df = pd.read_csv(
        '../data/raw_after_2022_09_with_predicted_aspect_score.csv'
    )

    # ===== 2) columns =====
    sub_cols = ['story', 'character', 'animation', 'sound', 'enjoyment']
    user_col = 'author'
    item_col = 'workId'
    global_col = 'overallRating'

    # ===== 3) encode user/item =====
    u_enc = LabelEncoder().fit(df[user_col])
    i_enc = LabelEncoder().fit(df[item_col])
    df[user_col] = u_enc.transform(df[user_col])
    df[item_col] = i_enc.transform(df[item_col])

    # ===== 4) drop NA rows =====
    df = df.dropna(subset=[global_col] + sub_cols)

    # ===== 5) split train/val/test =====
    seed = 42
    train_val, test = train_test_split(df, test_size=0.15, random_state=seed, shuffle=True)

    n_val = int(round(len(df) * 0.15))
    train, val = train_test_split(train_val, test_size=n_val, random_state=seed, shuffle=True)

    dataset_name = 'myanime'
    base_dir = os.path.join('datasets', dataset_name)
    os.makedirs(base_dir, exist_ok=True)
    os.makedirs('logs', exist_ok=True)

    # ===== 6) save datasets (simpler paths) =====
    # train: overall + sub ratings
    cols_out = [user_col, item_col, global_col] + sub_cols
    train[cols_out].to_csv(
        os.path.join(base_dir, 'train.tsv'),
        sep='\t', header=False, index=False
    )

    # val/test: only overall
    val[[user_col, item_col, global_col]].to_csv(
        os.path.join(base_dir, 'val.tsv'),
        sep='\t', header=False, index=False
    )
    test[[user_col, item_col, global_col]].to_csv(
        os.path.join(base_dir, 'test.tsv'),
        sep='\t', header=False, index=False
    )

    print('Done. train/val/test sizes:', len(train), len(val), len(test))
    print('Saved to:', base_dir)

    # ===== 7) args =====
    args = SimpleNamespace(
        dataset=dataset_name,
        K=50,
        criteriaNum=len(sub_cols),

        epochs=50,
        batchSize=8,
        lr=0.04,
        learner='sgd',

        maxR=10,
        minR=1,

        biasR=0.01,
        uR=0.01,
        iR=0.01,
        regressionR=1e-4,
        lam=5,
        alpha=0.01,
        useAttn=False,

        GPU=1,
    )

    model, ckpt_name = run_with_args(args)


