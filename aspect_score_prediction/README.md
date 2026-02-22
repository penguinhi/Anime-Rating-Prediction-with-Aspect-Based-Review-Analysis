# aspect_score_prediction

本プロジェクトは，アニメ作品レビュー（長文）から **アスペクトスコア**（story / character / animation / sound / enjoyment）を予測するための実装です。  
予測モデルとして **ModernBERT + CORAL（順序回帰）** を中心に，線形回帰（Linear Regression）との比較も行います。  
推定されたアスペクトスコアは，第二段階（`rating_prediction`）で総合評価値の予測に利用される。

---

## 1. フォルダ構成

```text
aspect_score_prediction/
├── data/
├── DeBERTaV3/
│   └── debertaV3.py
├── Longformer/
│   └── longformer.py
├── ModernBERT/
│   ├── modernbert.py
│   └── predict_on_dataset.py
└── utils/
    └── process.py
````

---

## 2. モデル概要

## 2.1 ModernBERT + CORAL（主手法：順序回帰）

**ファイル**：`ModernBERT/modernbert.py`

* ModernBERT を微調整し，レビューから埋め込みを取得
* **CORAL（Consistent RAnk Logits）** により，順序尺度（1〜10）の性質を保って推定
* 6ターゲット（story/character/animation/sound/enjoyment/overall）を同時に学習

---

## 2.2 ModernBERT + Linear（線形回帰）

**ファイル**：`ModernBERT/modernbert.py`

* ModernBERT を微調整し，レビューから埋め込みを取得
* `AutoModelForSequenceClassification` の回帰ヘッドで 6次元の連続値を直接推定
* 順序回帰（CORAL）との差を比較するベースライン

---

## 2.3 DeBERTaV3 / Longformer

**ファイル**：`DeBERTaV3/debertaV3.py`, `Longformer/longformer.py`

* ModernBERT 版と同様の枠組みで，バックボーンを DeBERTaV3 / Longformer に差し替えた実装

---

## 3. 各ファイルの説明

### `ModernBERT/modernbert.py`

* `reviews_cleaned.csv` を読み込み，train/val/test に分割
* (A) **Ordinal（CORAL）** を学習して best を保存

  * `ModernBERT/checkpoints/best_ordinal.pt`
* (B) **Regression（回帰）** を学習して best を保存

  * `ModernBERT/checkpoints/best_regression_cls/`
* テストで両者の指標（MAE/RMSE/Acc 等）を比較出力

### `ModernBERT/predict_on_dataset.py`

* 学習済み best モデルで新規CSVを推論し，予測列を付与して保存
* `CHOICE = "ordinal" or "regression"` で使用モデルを切替

### `utils/process.py`

* 生データCSV（`raw_data/Anime Dataset with Reviews/reviews.csv`）から学習用の `reviews_cleaned.csv` を作る前処理パイプライン。
* 主な処理：
  - **アスペクト列生成**：文字列の辞書（`scores`）を `overall/story/animation/sound/character/enjoyment` の 数値列に展開。元の `scores` 列は削除。
  - **テキスト清掃**：先頭の余分な空白や末尾の `Helpful` 表記を削除
  - **データクリーニング**：`uid` 重複行、スコアに 0 を含む行、`rating` と全サブスコアが完全一致する行を削除。

### `DeBERTaV3/debertaV3.py`

* ModernBERT と同様の学習・推論コード（バックボーンが DeBERTaV3）

### `Longformer/longformer.py`

* ModernBERT と同様の学習・推論コード（バックボーンが Longformer）

---

## 4. 主要パラメータ説明（ModernBERT）

## 4.1 データ設定

* `DATA_PATH`：学習データ（`../data/reviews_cleaned.csv`）
* `TARGET_COLS`：推定対象（6列）
* `TEXT_COL`：入力テキスト列（`review`）
* `ID_COL`：ID列（`uid`）

## 4.2 ラベルレンジ（Ordinal用）

* `y_min`, `y_max`：教師スコアの最小/最大（データから自動検出）
* `num_classes`：`y_max - y_min + 1`（CORAL のクラス数）

## 4.3 モデル/トークン長

* `MODEL_NAME`：`answerdotai/ModernBERT-base`
* `MAX_LEN`：最大入力長（例：2048）

  * 長くすると長文保持できるが GPU メモリ/計算負荷が増える

## 4.4 学習設定

* `EPOCHS`：学習エポック数
* `BATCH_SIZE`：バッチサイズ
* `LR`：学習率
* `WEIGHT_DECAY`：重み減衰（L2）
* `GRAD_ACCUM_STEPS`：勾配蓄積ステップ数
* `optimizer`: AdamW(Weight Decay: 0.01)
* `scheduler`：linear warmup（warmup比率 6%）

---

## 5. 実行環境

### Python / 主要ライブラリ
- Python: 3.12.12
- torch: 2.9.0+cu126
- transformers: 5.0.0
- numpy: 1.26.4
- pandas: 2.2.2
- scikit-learn: 1.6.1
- tqdm: 4.67.2

## 6. 実行の流れ
> CUDA 環境では自動的に GPU（cuda）を使用します（ログに `CUDA available: True` が出ます）。

### (A) 学習・評価（ModernBERT）

```bash
cd ModernBERT
python modernbert.py
```

### (B) 新規データに推論して保存

```bash
cd ModernBERT
python predict_on_dataset.py
```

`predict_on_dataset.py` の `CHOICE` は `"ordinal"` または `"regression"` に切り替えられます。
