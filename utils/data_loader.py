"""
Author: Moamen Yehia
Student ID: 222101702
Course: AIE425 - Intelligent Recommender Systems
Module: utils/data_loader.py
Purpose: Loads Goodbooks-10k ratings.csv, cleans duplicates/invalid entries,
         applies documented reproducible subsampling, and saves the working subset.
"""

from pathlib import Path
import pandas as pd


def get_project_root() -> Path:
    """Returns the root directory of the repository using relative path resolution."""
    return Path(__file__).resolve().parent.parent


def load_and_clean_ratings(
    raw_filename: str = "ratings.csv",
    max_users: int = 3000,
    max_items: int = 1500,
    save_subset: bool = True,
) -> pd.DataFrame:
    """
    Loads raw ratings, removes invalid/duplicate records, and filters to a
    reproducible active subset meeting all assignment minimums (>=1000 users,
    >=500 items, >=100,000 ratings).
    """
    dataset_dir = get_project_root() / "dataset"
    raw_path = dataset_dir / raw_filename

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Could not find {raw_path}. Please place ratings.csv inside dataset/."
        )

    # 1. Load raw CSV (columns: user_id, book_id, rating)
    df = pd.read_csv(raw_path)
    initial_rows = len(df)

    # 2. Drop missing values and enforce valid explicit rating range [1, 5]
    df = df.dropna(subset=["user_id", "book_id", "rating"])
    df["user_id"] = df["user_id"].astype(int)
    df["book_id"] = df["book_id"].astype(int)
    df["rating"] = df["rating"].astype(float)
    df = df[(df["rating"] >= 1.0) & (df["rating"] <= 5.0)]

    # 3. Resolve duplicate (user_id, book_id) records by keeping the last entry
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["user_id", "book_id"], keep="last")
    duplicates_removed = before_dedup - len(df)

    print(f"[Data Cleaning] Initial rows: {initial_rows:,}")
    print(f"[Data Cleaning] Duplicates removed: {duplicates_removed:,}")

    # 4. Reproducible subsampling: keep top active users and most rated books
    # Sort ties deterministically by ID so results are 100% reproducible
    user_counts = df["user_id"].value_counts()
    top_users = (
        user_counts.reset_index()
        .sort_values(by=["count", "user_id"], ascending=[False, True])
        .head(max_users)["user_id"]
    )
    df_sub = df[df["user_id"].isin(top_users)].copy()

    item_counts = df_sub["book_id"].value_counts()
    top_items = (
        item_counts.reset_index()
        .sort_values(by=["count", "book_id"], ascending=[False, True])
        .head(max_items)["book_id"]
    )
    df_sub = df_sub[df_sub["book_id"].isin(top_items)].copy()

    # Re-verify counts after joint filtering
    n_users = df_sub["user_id"].nunique()
    n_items = df_sub["book_id"].nunique()
    n_ratings = len(df_sub)
    sparsity = (1.0 - (n_ratings / (n_users * n_items))) * 100.0

    print(
        f"[Filtered Subset] Users: {n_users:,} | Items: {n_items:,} | "
        f"Ratings: {n_ratings:,} | Sparsity: {sparsity:.2f}%"
    )

    assert n_users >= 1000, "Dataset fails minimum 1,000 users requirement!"
    assert n_items >= 500, "Dataset fails minimum 500 items requirement!"
    assert n_ratings >= 100000, "Dataset fails minimum 100,000 ratings requirement!"

    if save_subset:
        subset_path = dataset_dir / "goodbooks_subset.csv"
        df_sub.to_csv(subset_path, index=False)
        print(f"[Saved] Reproducible subset written to {subset_path}")

    return df_sub


if __name__ == "__main__":
    load_and_clean_ratings()