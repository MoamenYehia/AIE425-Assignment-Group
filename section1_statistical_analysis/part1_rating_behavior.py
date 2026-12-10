"""
Author: Moamen Yehia
Student ID: 222101702
Course: AIE425 - Intelligent Recommender Systems
Module: section1_statistical_analysis/part1_rating_behavior.py
Purpose: Section 1 Part 1 - Statistical profiling of rating distributions,
         matrix sparsity/density, popularity concentration, user rating
         habits, and counterexample extraction.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def get_project_root() -> Path:
    """Walks upward from the current file until it finds the root containing 'dataset'."""
    current = Path(__file__).resolve().parent
    for parent in [current, *current.parents]:
        if (parent / "dataset").exists():
            return parent
    raise FileNotFoundError("Could not locate project root containing 'dataset/' folder.")


def compute_basic_stats_and_sparsity(
    df: pd.DataFrame, results_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Tasks 1 & 2:
    - Computes per-user and per-item rating counts and mean ratings.
    - Calculates matrix dimensions (m, n), observed count (N_r), density, and sparsity.
    - Saves user_stats.csv, item_stats.csv, and summary_metrics.json.
    """
    # --- Task 1: Per-User Statistics ---
    user_stats = (
        df.groupby("user_id")["rating"]
        .agg(rating_count="count", mean_rating="mean", std_rating="std")
        .reset_index()
    )
    # Fill NaN std (occurs only if a user has 1 rating) with 0.0
    user_stats["std_rating"] = user_stats["std_rating"].fillna(0.0)

    # --- Task 1: Per-Item Statistics ---
    item_stats = (
        df.groupby("book_id")["rating"]
        .agg(rating_count="count", mean_rating="mean", std_rating="std")
        .reset_index()
    )
    item_stats["std_rating"] = item_stats["std_rating"].fillna(0.0)

    # --- Task 1: Global Rating Distribution ---
    global_dist = (
        df["rating"]
        .value_counts()
        .sort_index()
        .rename_axis("rating_value")
        .reset_index(name="frequency")
    )
    global_dist["percentage"] = (global_dist["frequency"] / len(df)) * 100.0

    # --- Task 2: Matrix Density & Sparsity ---
    m_users = int(df["user_id"].nunique())
    n_items = int(df["book_id"].nunique())
    n_observed = int(len(df))
    total_possible = m_users * n_items

    density_pct = (n_observed / total_possible) * 100.0
    sparsity_pct = (1.0 - (n_observed / total_possible)) * 100.0

    # Sanity check: Density + Sparsity must equal 100%
    assert np.isclose(density_pct + sparsity_pct, 100.0), "Density + Sparsity != 100%"

    summary = {
        "m_users": m_users,
        "n_items": n_items,
        "N_r_observed_ratings": n_observed,
        "total_possible_entries": total_possible,
        "density_percent": round(density_pct, 4),
        "sparsity_percent": round(sparsity_pct, 4),
        "global_mean_rating": round(float(df["rating"].mean()), 4),
        "global_std_rating": round(float(df["rating"].std()), 4),
    }

    # Save intermediate files for report and later sections
    user_stats.to_csv(results_dir / "s1_user_stats.csv", index=False)
    item_stats.to_csv(results_dir / "s1_item_stats.csv", index=False)
    global_dist.to_csv(results_dir / "s1_global_rating_distribution.csv", index=False)

    with open(results_dir / "s1_summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== TASK 1 & 2: MATRIX PROFILE ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("\nGlobal Rating Frequency:")
    print(global_dist.to_string(index=False))

    return user_stats, item_stats, summary


if __name__ == "__main__":
    root = get_project_root()
    data_path = root / "dataset" / "goodbooks_subset.csv"
    out_dir = root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    ratings_df = pd.read_csv(data_path)
    compute_basic_stats_and_sparsity(ratings_df, out_dir)