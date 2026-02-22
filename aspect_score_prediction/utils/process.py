import pandas as pd
import ast
import re


def process_anime_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """
    Process anime review dataset with the following transformations:
    - Rename columns: score->rating, profile->user_id, anime_uid->anime_id, text->review
    - Parse scores dictionary into separate lowercase columns (overall, story, animation, sound, character, enjoyment)
    - Clean review text by removing rating blocks and "Helpful" section
    """

    df_processed = df.copy()

    # 1) Rename columns
    column_mapping = {
        "score": "rating",
        "profile": "user_id",
        "anime_uid": "anime_id",
        "text": "review",
    }
    df_processed = df_processed.rename(columns=column_mapping)

    # 2) Parse scores column -> sub-score columns
    def parse_scores(scores_str):
        try:
            if pd.isna(scores_str) or scores_str == "":
                return {}
            scores_dict = ast.literal_eval(scores_str)
            out = {}
            for k, v in scores_dict.items():
                try:
                    out[k] = int(v)
                except:
                    out[k] = v
            return out
        except:
            return {}

    if "scores" in df_processed.columns:
        scores_data = df_processed["scores"].apply(parse_scores)
        scores_df = pd.DataFrame(scores_data.tolist())

        for col in ["Overall", "Story", "Animation", "Sound", "Character", "Enjoyment"]:
            df_processed[col.lower()] = scores_df[col] if col in scores_df.columns else None

        df_processed = df_processed.drop("scores", axis=1)

    # 3) Clean review text
    def clean_review_text(text):
        if pd.isna(text):
            return ""
        text = str(text)

        pattern_ratings = (
            r"\s*more pics\s+Overall\s+\d+\s+Story\s+\d+\s+Animation\s+\d+"
            r"\s+Sound\s+\d+\s+Character\s+\d+\s+Enjoyment\s+\d+\s*"
        )
        text = re.sub(pattern_ratings, "", text, flags=re.IGNORECASE)

        pattern_helpful = r"\s*Helpful\s*$"
        text = re.sub(pattern_helpful, "", text)

        return text.lstrip()

    if "review" in df_processed.columns:
        df_processed["review"] = df_processed["review"].apply(clean_review_text)

    # 4) Reorder columns (only those that exist)
    column_order = [
        "uid",
        "user_id",
        "anime_id",
        "rating",
        "overall",
        "story",
        "animation",
        "sound",
        "character",
        "enjoyment",
        "review",
        "link",
    ]
    existing_columns = [c for c in column_order if c in df_processed.columns]
    df_processed = df_processed[existing_columns]

    return df_processed


def check_data_quality(df: pd.DataFrame) -> dict:
    """
    Perform data quality checks on the processed dataframe
    """
    print("=" * 60)
    print("DATA QUALITY CHECK REPORT")
    print("=" * 60)

    total_rows = len(df)

    # 1) Duplicate uid
    print("\n1. DUPLICATE UID CHECK:")
    print("-" * 40)
    duplicate_rows = pd.DataFrame()
    if "uid" in df.columns:
        duplicate_rows = df[df.duplicated(subset=["uid"], keep=False)]
        dup_pct = (len(duplicate_rows) / total_rows * 100) if total_rows else 0
        print(f"Duplicate rows: {len(duplicate_rows)} out of {total_rows} ({dup_pct:.2f}%)")
    else:
        print("Column 'uid' not found; skipping duplicate check.")

    # 2) Any zero in scores
    print("\n2. ZERO VALUE CHECK:")
    print("-" * 40)
    score_columns = ["rating", "overall", "story", "animation", "sound", "character", "enjoyment"]
    score_cols_present = [c for c in score_columns if c in df.columns]

    rows_with_any_zero = pd.DataFrame()
    if score_cols_present:
        tmp = df[score_cols_present].apply(pd.to_numeric, errors="coerce")
        rows_with_any_zero = df[(tmp == 0).any(axis=1)]
        zero_pct = (len(rows_with_any_zero) / total_rows * 100) if total_rows else 0
        print(f"Rows containing at least one zero: {len(rows_with_any_zero)} out of {total_rows} ({zero_pct:.2f}%)")
    else:
        print("No score columns found; skipping zero check.")

    # 3) Sub-scores equal rating
    print("\n3. SUB-SCORES EQUAL TO RATING CHECK:")
    print("-" * 40)

    rows_all_match = pd.DataFrame()
    match_count = 0

    if "rating" in df.columns:
        sub_score_columns = ["overall", "story", "animation", "sound", "character", "enjoyment"]
        sub_cols_present = [c for c in sub_score_columns if c in df.columns]

        if sub_cols_present:
            rating_num = pd.to_numeric(df["rating"], errors="coerce")

            for col in sub_cols_present:
                col_num = pd.to_numeric(df[col], errors="coerce")
                matching_rows = df[rating_num == col_num]
                if len(matching_rows) > 0:
                    print(f"  {col} = rating: {len(matching_rows)} rows ({len(matching_rows) / len(df) * 100:.1f}%)")

            all_match_mask = True
            for col in sub_cols_present:
                col_num = pd.to_numeric(df[col], errors="coerce")
                all_match_mask = all_match_mask & (rating_num == col_num)
                match_count += 1

            rows_all_match = df[all_match_mask]
            all_match_pct = (len(rows_all_match) / total_rows * 100) if total_rows else 0
            print(f"\nRows where ALL sub-scores equal rating: {len(rows_all_match)} ({all_match_pct:.2f}%)")
        else:
            print("No sub-score columns found; skipping sub-score comparison.")
    else:
        print("Column 'rating' not found; skipping sub-score comparison.")

    print("\n" + "=" * 60)
    print("END OF REPORT")
    print("=" * 60)

    return {
        "duplicate_rows": duplicate_rows,
        "rows_with_zeros": rows_with_any_zero,
        "rows_all_scores_match_rating": rows_all_match if match_count > 0 else pd.DataFrame(),
    }


def remove_problematic_rows(
    df: pd.DataFrame,
    remove_duplicates: bool = False,
    remove_zeros: bool = False,
    remove_matching_scores: bool = False,
) -> pd.DataFrame:
    """
    Remove problematic rows based on user's decision
    - remove_duplicates: Remove duplicate UIDs (keeps first occurrence)
    - remove_zeros: Remove rows with any zero scores
    - remove_matching_scores: Remove rows where all sub-scores equal rating
    """
    df_cleaned = df.copy()
    initial_count = len(df_cleaned)

    print("\nCLEANING DATASET...")
    print("-" * 40)

    if remove_duplicates and "uid" in df_cleaned.columns:
        before = len(df_cleaned)
        df_cleaned = df_cleaned.drop_duplicates(subset=["uid"], keep="first")
        after = len(df_cleaned)
        print(f"Removed {before - after} duplicate rows (kept first occurrence)")

    if remove_zeros:
        score_columns = ["rating", "overall", "story", "animation", "sound", "character", "enjoyment"]
        score_cols_present = [c for c in score_columns if c in df_cleaned.columns]
        if score_cols_present:
            before = len(df_cleaned)
            tmp = df_cleaned[score_cols_present].apply(pd.to_numeric, errors="coerce")
            df_cleaned = df_cleaned[~(tmp == 0).any(axis=1)]
            after = len(df_cleaned)
            print(f"Removed {before - after} rows with zero scores")

    if remove_matching_scores:
        sub_score_columns = ["overall", "story", "animation", "sound", "character", "enjoyment"]
        sub_cols_present = [c for c in sub_score_columns if c in df_cleaned.columns]

        if "rating" in df_cleaned.columns and sub_cols_present:
            before = len(df_cleaned)

            rating_num = pd.to_numeric(df_cleaned["rating"], errors="coerce")
            keep_mask = False
            for col in sub_cols_present:
                col_num = pd.to_numeric(df_cleaned[col], errors="coerce")
                keep_mask = keep_mask | (rating_num != col_num)

            df_cleaned = df_cleaned[keep_mask]
            after = len(df_cleaned)
            print(f"Removed {before - after} rows where all sub-scores equal rating")

    final_count = len(df_cleaned)
    print(f"\nTotal rows removed: {initial_count - final_count}")
    print(f"Remaining rows: {final_count}")

    return df_cleaned


def run_pipeline(
    input_csv_path: str,
    output_csv_path: str = "reviews_cleaned.csv",
    remove_duplicates: bool = True,
    remove_zeros: bool = True,
    remove_matching_scores: bool = True,
) -> None:
    """
    One-run pipeline:
    read -> process -> quality report -> clean (optional) -> save ONLY final result
    (no intermediate CSV output)
    """
    df_raw = pd.read_csv(input_csv_path)

    df_processed = process_anime_reviews(df_raw)
    print("\nProcessing complete (not saved as intermediate).")
    print(f"Columns: {list(df_processed.columns)}")
    print(f"Shape: {df_processed.shape}")

    check_data_quality(df_processed)

    df_cleaned = remove_problematic_rows(
        df_processed,
        remove_duplicates=remove_duplicates,
        remove_zeros=remove_zeros,
        remove_matching_scores=remove_matching_scores,
    )

    df_cleaned.to_csv(output_csv_path, index=False)
    print(f"\nSaved final output only: {output_csv_path}")


if __name__ == "__main__":
    run_pipeline(
        input_csv_path="../../raw_data/Anime Dataset with Reviews/reviews.csv",
        output_csv_path="./reviews_cleaned.csv",
        remove_duplicates=True,
        remove_zeros=True,
        remove_matching_scores=True,
    )