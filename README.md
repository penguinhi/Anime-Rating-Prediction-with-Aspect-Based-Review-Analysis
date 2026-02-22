# Anime Rating Prediction with Aspect-Based Review Analysis

アニメ作品レビューを使って、(1) アスペクト別スコアを推定し、(2) その結果を用いて特定のユーザのアニメ作品に対する総合評価値（overall rating）を予測する2段階手法の実装です。

---

## 概要

- **`aspect_score_prediction/`**  
  レビューテキストから **アスペクトスコア**（例：story / character / animation / sound / enjoyment / overall）を予測するモジュール。  
  主に ModernBERT + CORAL（順序回帰）を中心に、回帰ベースの比較や、他バックボーン（DeBERTaV3 / Longformer）も含みます。  
  学習済みモデルで新規データに推論し、推定アスペクトスコア列を付与したCSVを作成します。  
  ※詳細は `aspect_score_prediction/README.md` を参照してください。


- **`rating_prediction/`**  
  `aspect_score_prediction` で推定した **アスペクトスコア（多基準）** を利用して、ユーザ×作品の **総合評価値** を予測するモジュール。  
  ベースライン（BMF）と、多基準モデル（CFM / Attention拡張）を実装しています。  
  ※詳細は `rating_prediction/README.md` を参照してください。


- **`raw_data/`**  
  生データ。前処理用の入力として使い、学習コードはここを直接編集しません。  
  - Anime Dataset with Reviews - MyAnimeList（アスペクトスコア予測モデル用）  
    https://www.kaggle.com/datasets/marlesson/myanimelist-dataset-animes-profiles-reviews
  - MyAnimeList Comment Dataset V2 (MALCoDv2)（レーティング予測モデル用）  
    https://www.kaggle.com/datasets/natlee/myanimelist-comment-dataset-v2

---
