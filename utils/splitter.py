"""
Author: Moamen Yehia
Student ID: 222101702
Course: AIE425 - Intelligent Recommender Systems
Module: utils/splitter.py
Purpose: Performs reproducible 80/20 Train/Test and Validation splits (seed=425)
         while guaranteeing every test user and item appears in training, and
         selects 30 stratified target users across low, medium, and high activity.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def split_train_test_safe(
    df: pd.DataFrame, test_ratio: float = 0.20, seed: int = 425
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits observed ratings into Train (80%) and Test (20%) using seed=425,
    ensuring every user and item in Test has at least one observation in Train.
    """
    rng = np.random.default_rng(seed)

    # Shuffle deterministically
    shuffled_indices = rng.permutation(df.index.to_numpy())
    df_shuffled = df.loc[shuffled_indices].reset_index(drop=True)

    # Step 1: Lock 1 mandatory training rating per user and 1 per item
    # so zero cold-start users or items exist in the test set.
    train_mask = np.zeros(len(df_shuffled), dtype=bool)

    seen_users = set()
    seen_items = set()
    for idx, row in enumerate(df_shuffled.itertuples(index=False)):
        u, i = row.user_id, row.book_id
        if u not in seen_users or i not in seen_items:
            train_mask[idx] = True
            seen_users.add(u)
            seen_items.add(i)

    # Step 2: Fill remaining training quota up to (1 - test_ratio) * N
    target_train_size = int(round((1.0 - test_ratio) * len(df_shuffled)))
    remaining_candidates = np.where(~train_mask)[0]
    needed = max(0, target_train_size - int(train_mask.sum()))

    chosen_extra = rng.choice(remaining_candidates, size=needed, replace=False)
    train_mask[chosen_extra] = True

    train_df = df_shuffled[train_mask].reset_index(drop=True)
    test_df = df_shuffled[~train_mask].reset_index(drop=True)

    # Sanity assertions
    assert set(test_df["user_id"]).issubset(set(train_df["user_id"]))
    assert set(test_df["book_id"]).issubset(set(train_df["book_id"]))

    return train_df, test_df


def select_30_target_users(
    train_df: pd.DataFrame, test_df: pd.DataFrame, seed: int = 425
) -> dict:
    """
    Selects 30 target users with >=20 training ratings and >=10 test ratings,
    stratified into 10 low-, 10 medium-, and 10 high-activity users.
    """
    rng = np.random.default_rng(seed)

    train_counts = train_df["user_id"].value_counts()
    test_counts = test_df["user_id"].value_counts()

    eligible_users = []
    for uid, tr_cnt in train_counts.items():
        te_cnt = int(test_counts.get(uid, 0))
        if tr_cnt >= 20 and te_cnt >= 10:
            eligible_users.append((int(uid), int(tr_cnt), te_cnt))

    if len(eligible_users) < 30:
        raise ValueError(
            f"Only {len(eligible_users)} eligible users found; need at least 30."
        )

    # Sort by training activity count to divide into 3 activity tiers
    eligible_users.sort(key=lambda x: (x[1], x[0]))
    tertiles = np.array_split(eligible_users, 3)

    tier_names = ["low_activity", "medium_activity", "high_activity"]
    selected = {}

    for tier_name, group in zip(tier_names, tertiles):
        chosen_idx = rng.choice(len(group), size=10, replace=False)
        selected[tier_name] = [
            {
                "user_id": int(group[i][0]),
                "train_count": int(group[i][1]),
                "test_count": int(group[i][2]),
            }
            for i in sorted(chosen_idx)
        ]

    return selected


def build_sparse_dicts(df: pd.DataFrame) -> tuple[dict, dict]:
    """
    Converts a ratings DataFrame into nested sparse dictionaries:
    user_ratings[u][i] = r  and  item_ratings[i][u] = r
    """
    user_ratings: dict[int, dict[int, float]] = {}
    item_ratings: dict[int, dict[int, float]] = {}

    for row in df.itertuples(index=False):
        u, i, r = int(row.user_id), int(row.book_id), float(row.rating)
        user_ratings.setdefault(u, {})[i] = r
        item_ratings.setdefault(i, {})[u] = r

    return user_ratings, item_ratings


def prepare_experiment_data() -> None:
    root = get_project_root()
    dataset_dir = root / "dataset"
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    subset_path = dataset_dir / "goodbooks_subset.csv"
    if not subset_path.exists():
        raise FileNotFoundError("Run utils/data_loader.py first to generate goodbooks_subset.csv.")

    df = pd.read_csv(subset_path)

    # 1. Split 80% Train / 20% Fixed Test
    full_train_df, test_df = split_train_test_safe(df, test_ratio=0.20, seed=425)

    # 2. Split 20% Validation out of Train (for tuning beta and k)
    sub_train_df, val_df = split_train_test_safe(full_train_df, test_ratio=0.20, seed=425)

    full_train_df.to_csv(dataset_dir / "train_full.csv", index=False)
    sub_train_df.to_csv(dataset_dir / "train_sub.csv", index=False)
    val_df.to_csv(dataset_dir / "validation.csv", index=False)
    test_df.to_csv(dataset_dir / "test.csv", index=False)

    print(
        f"[Splits Saved] Full Train: {len(full_train_df):,} | "
        f"Sub-Train: {len(sub_train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}"
    )

    # 3. Select 30 Target Users (evaluated against sub_train/val AND full_train/test)
    target_users = select_30_target_users(sub_train_df, test_df, seed=425)
    target_path = results_dir / "target_users.json"
    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(target_users, f, indent=2)

    print(f"[Target Users] Saved 30 stratified target users to {target_path}")


if __name__ == "__main__":
    prepare_experiment_data()