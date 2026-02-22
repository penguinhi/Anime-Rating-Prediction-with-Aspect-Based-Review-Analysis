# rating_prediction

本プロジェクトは，第一段階のアスペクトスコア予測モデル（ModernBERT+CORAL）で推定したアスペクトスコア（story / character / animation / sound / enjoyment）を活用し，**特定のユーザのアニメ作品に対する総合評価値（overall rating）を予測**するための実装です。  


---

## 1. フォルダ構成

```text
rating_prediction/
├── BMF/
│   └── bmf.py
├── CFM/
│   ├── cfm.py
│   └── cfm_with_attn.py
└── data/
```

---

## 2. モデル概要

## 2.1 BMF（Biased Matrix Factorization）
**ファイル**：`BMF/bmf.py`  
- Surprise の `SVD` を用いた BMF ベースライン。
- 入力：`(user, item, overallRating)` のみ
- 目的：総合評価の RMSE/MAE を最小化

---

## 2.2 CFM（Collective Factor Model）
**ファイル**：`CFM/cfm.py`（注意機構なし） / `CFM/cfm_with_attn.py`（注意機構ありの拡張）

CFM は「総合評価」と「アスペクト評価（多基準）」を同時に扱う枠組みで，総合評価の予測にアスペクト情報を組み込みます。

---

## 3. 各ファイルの説明

### `BMF/bmf.py`
- Surprise SVD によるベースライン
- データ分割：train/val/test = 70/15/15
- チューニング：`n_epochs`（エポック数）を探索し，val RMSE 最良のモデルを採用

### `CFM/cfm.py` / `CFM/cfm_with_attn.py`
- PyTorch 実装の CFM（学習・評価・チェックポイント保存まで）
- データ分割：train/val/test = 70/15/15
- save-best-only：検証データの RMSE が小さくなった（改善した）場合にのみ保存する。
- 2つのファイルは、useAttn パラメータの値（True/False）の違い以外は同一です。

---

## 4. 主要パラメータ説明（BMF / CFM）

## 4.1 BMF（Surprise SVD）の主なパラメータ
- `n_factors`：潜在因子数（埋め込み次元）
- `n_epochs`：学習エポック数（探索対象）
- `lr_all`：学習率
- `reg_all`：L2 正則化係数

---

## 4.2 CFM（PyTorch）の主なパラメータ（args）

### データ/学習設定
- `dataset`：保存先フォルダ名（`datasets/<dataset>/` に train/val/test.tsv を作る）
- `epochs`：学習エポック数
- `batchSize`：バッチサイズ
- `lr`：学習率
- `learner`：最適化手法（`adam/sgd/rmsprop/adagrad`）
- `GPU`：GPU を使うか（`>0` かつ CUDA 利用可能なら cuda）

### モデル容量
- `K`：潜在因子数（ユーザ/アイテム埋め込みの次元）
- `criteriaNum`：アスペクト数（例：5）

### 予測レンジ
- `minR`, `maxR`：予測値を clamp する範囲（例：1〜10）

### 正則化（L2）
- `biasR`：バイアス項の正則化係数
- `uR`：ユーザ埋め込みの正則化係数
- `iR`：アイテム埋め込みの正則化係数
- `regressionR`：回帰ヘッドの正則化係数

### 損失の重み
- `lam`：サブ評価（アスペクト）損失の重み  
  - 全体損失は概ね  
    `loss = rating_loss + lam * sub_loss + reg_loss`
- `alpha`：**融合比率**（global 予測と aspect 側の寄与割合）
  - `fused = (1-alpha)*global_pred + alpha*(sub_pred)`

### `useAttn`（重要：手法が変わる点）

`useAttn` は CFM の「アスペクト統合（fusion）」部分の方法を切り替えます。
- `useAttn = False`（標準の CFM）
  - 「全サンプルで共通の重み付け」になる設計。
- `useAttn = True`（提案：Attention による重み付け）
  - user/item の埋め込み（`u` と `v`）から Attention 重み `w_ui` を生成し，ユーザや作品の特性に応じて，どのアスペクトが効くかを動的に最適化。

---

## 5. 実行環境

### Python / 主要ライブラリ
- Python: 3.12.12
- torch: 2.9.0+cu126
- numpy: 1.26.4
- pandas: 2.2.2
- scikit-learn: 1.6.1
- scikit-surprise: 1.1.4

## 6. 実行の流れ

### (A) BMF（ベースライン）

```bash
cd BMF
python bmf.py
```

1. `raw_after_2022_09.csv` を読み込む
2. train/val/test に分割
3. `n_epochs` を探索し，val RMSE 最良モデルで test を評価

### (B) CFM（多基準）

```bash
cd CFM
python cfm.py
```

1. `raw_after_2022_09_with_predicted_aspect_score.csv` を読み込む
2. train/val/test を作り `datasets/myanime/` に TSV を保存
3. `useAttn`を`False`に設定
4. `run_with_args(args)` で学習し，最良 val を選んで test を評価
5. `checkpoints/` に学習済みモデルを保存

### (C) CFM_with_Attn（多基準）

```bash
cd CFM
python cfm_with_attn.py
```
1. `raw_after_2022_09_with_predicted_aspect_score.csv` を読み込む
2. train/val/test を作り `datasets/myanime/` に TSV を保存
3. `useAttn`を`True`に設定
4. `run_with_args(args)` で学習し，最良 val を選んで test を評価
5. `checkpoints/` に学習済みモデルを保存