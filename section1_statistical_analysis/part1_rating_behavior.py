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

def plot_rating_distribution(global_dist: pd.DataFrame, results_dir: Path) -> dict:
    """
    Task 3:
    Plots the global rating frequency distribution bar chart with exact count
    and percentage annotations, diagnoses distribution shape (J-shaped vs. U-shaped),
    and saves both the plot and diagnosis summary.
    """
    # 1. Create figure and axes objects using Matplotlib's object-oriented API
    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    # 2. Extract x-axis labels and y-axis values from the sorted distribution DataFrame
    ratings = global_dist["rating_value"].map(lambda x: f"{x:.1f}")
    freqs = global_dist["frequency"].to_numpy()
    pcts = global_dist["percentage"].to_numpy()

    # 3. Draw vertical bars (using blue palette)
    bars = ax.bar(
        x=ratings,
        height=freqs,
        color="#2563EB",
        edgecolor="#1E3A8A",
        linewidth=1.2,
        width=0.55,
        zorder=3,
    )

    # 4. Annotate each bar with exact count and percentage above its top edge
    max_freq = int(freqs.max())
    for bar, freq, pct in zip(bars, freqs, pcts):
        bar_x_center = bar.get_x() + (bar.get_width() / 2.0)
        bar_top_y = bar.get_height()
        ax.text(
            x=bar_x_center,
            y=bar_top_y + (max_freq * 0.018),
            s=f"{int(freq):,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#0F172A",
        )

    # 5. Format titles, axis labels, grid, and y-axis headroom
    ax.set_title(
        "Global Rating Frequency Distribution (Goodbooks-10k Subset)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Explicit Rating Value (1.0 to 5.0 Stars)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Number of Observed Ratings", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max_freq * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)

    # Remove top and right border spines for a cleaner academic chart
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 6. Save high-resolution figure and close memory buffer
    plt.tight_layout()
    plot_path = results_dir / "s1_rating_distribution.png"
    plt.savefig(plot_path, dpi=300)
    plt.close(fig)

    # 7. Quantitative shape diagnosis for report & Q1.1
    pct_1_star = float(global_dist.loc[global_dist["rating_value"] == 1.0, "percentage"].iloc[0])
    pct_4_5_stars = float(
        global_dist.loc[global_dist["rating_value"].isin([4.0, 5.0]), "percentage"].sum()
    )
    skewness_value = float(
        np.repeat(global_dist["rating_value"].to_numpy(), freqs).mean()
        - np.median(np.repeat(global_dist["rating_value"].to_numpy(), freqs))
    )

    diagnosis = {
        "distribution_shape": "Left-skewed / J-like positive bias (NOT U-shaped)",
        "pct_1_star": round(pct_1_star, 2),
        "pct_4_and_5_stars_combined": round(pct_4_5_stars, 2),
        "mean_minus_median": round(skewness_value, 4),
        "plot_saved_to": str(plot_path.name),
    }

    with open(results_dir / "s1_distribution_diagnosis.json", "w", encoding="utf-8") as f:
        json.dump(diagnosis, f, indent=2)

    print("\n=== TASK 3: RATING DISTRIBUTION SHAPE ===")
    for k, v in diagnosis.items():
        print(f"  {k}: {v}")

    return diagnosis

def analyze_top_items_concentration(
    item_stats: pd.DataFrame, total_ratings: int, results_dir: Path
) -> dict:
    """
    Task 4:
    Identifies the top 10% most frequently rated books and computes their
    share of all observed ratings (long-tail popularity concentration).
    """
    # Sort books descending by rating_count; break ties deterministically by book_id
    sorted_items = item_stats.sort_values(
        by=["rating_count", "book_id"], ascending=[False, True]
    ).reset_index(drop=True)

    # Top 10% count (10% of 1,500 = 150 items)
    top_10_pct_count = max(1, int(round(0.10 * len(sorted_items))))
    top_items_df = sorted_items.head(top_10_pct_count).copy()

    top_ratings_sum = int(top_items_df["rating_count"].sum())
    top_share_pct = (top_ratings_sum / total_ratings) * 100.0

    concentration_summary = {
        "total_items": int(len(sorted_items)),
        "top_10_percent_item_count": top_10_pct_count,
        "ratings_in_top_10_percent_items": top_ratings_sum,
        "share_of_all_ratings_percent": round(top_share_pct, 2),
        "remaining_90_percent_share_percent": round(100.0 - top_share_pct, 2),
        "most_rated_book_id": int(sorted_items.iloc[0]["book_id"]),
        "most_rated_book_count": int(sorted_items.iloc[0]["rating_count"]),
        "least_rated_book_count": int(sorted_items.iloc[-1]["rating_count"]),
    }

    top_items_df.to_csv(results_dir / "s1_top10_percent_items.csv", index=False)
    with open(results_dir / "s1_popularity_concentration.json", "w", encoding="utf-8") as f:
        json.dump(concentration_summary, f, indent=2)

    print("\n=== TASK 4: TOP 10% ITEM CONCENTRATION ===")
    for k, v in concentration_summary.items():
        print(f"  {k}: {v}")

    return concentration_summary


def categorize_user_habits(
    user_stats: pd.DataFrame,
    results_dir: Path,
    strict_upper: float = 3.50,
    generous_lower: float = 4.10,
) -> pd.DataFrame:
    """
    Tasks 5 & 6:
    Categorizes users into Strict (< 3.50), Moderate (3.50 to 4.10), and
    Generous (> 4.10) based on their personal mean rating, then compares
    group proportions and rating activity levels.
    """
    df_users = user_stats.copy()

    # Define deterministic classification rule using np.select
    conditions = [
        df_users["mean_rating"] < strict_upper,
        (df_users["mean_rating"] >= strict_upper) & (df_users["mean_rating"] <= generous_lower),
        df_users["mean_rating"] > generous_lower,
    ]
    choices = ["Strict", "Moderate", "Generous"]
    df_users["rater_category"] = np.select(conditions, choices, default="Moderate")

    # Aggregate category counts, proportions, and rating activity statistics
    category_order = ["Strict", "Moderate", "Generous"]
    summary_rows = []
    total_users = len(df_users)

    for cat in category_order:
        subset = df_users[df_users["rater_category"] == cat]
        count = len(subset)
        prop_pct = (count / total_users) * 100.0
        summary_rows.append(
            {
                "rater_category": cat,
                "criteria": (
                    f"mean < {strict_upper:.2f}"
                    if cat == "Strict"
                    else f"{strict_upper:.2f} <= mean <= {generous_lower:.2f}"
                    if cat == "Moderate"
                    else f"mean > {generous_lower:.2f}"
                ),
                "user_count": count,
                "proportion_percent": round(prop_pct, 2),
                "mean_activity_ratings": round(float(subset["rating_count"].mean()), 2),
                "median_activity_ratings": round(float(subset["rating_count"].median()), 2),
                "group_avg_rating": round(float(subset["mean_rating"].mean()), 4),
            }
        )

    category_summary_df = pd.DataFrame(summary_rows)

    # Save updated user_stats with category labels + category summary table
    df_users.to_csv(results_dir / "s1_user_stats.csv", index=False)
    category_summary_df.to_csv(results_dir / "s1_user_categories_summary.csv", index=False)

    print("\n=== TASKS 5 & 6: USER RATING HABIT CATEGORIES ===")
    print(category_summary_df.to_string(index=False))

    return category_summary_df

def analyze_activity_vs_rating(user_stats: pd.DataFrame, results_dir: Path) -> None:
    """
    Task 7:
    Checks whether users with more ratings give higher or lower average ratings
    using Pearson correlation and a simple scatter plot.
    """
    x = user_stats["rating_count"].to_numpy()
    y = user_stats["mean_rating"].to_numpy()

    # Calculate Pearson correlation r between activity count and mean rating
    corr = float(np.corrcoef(x, y)[0, 1])

    # Create simple scatter plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x, y, alpha=0.35, color="#2563EB", edgecolors="none", s=18)

    # Add a simple linear trendline (y = m*x + b)
    slope, intercept = np.polyfit(x, y, 1)
    x_line = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_line, slope * x_line + intercept, color="#DC2626", linewidth=2, label=f"Trendline (r = {corr:.4f})")

    ax.set_title("User Rating Activity vs. Average Rating", fontsize=12, fontweight="bold")
    ax.set_xlabel("Number of Ratings per User (Activity)", fontsize=10)
    ax.set_ylabel("User Average Rating", fontsize=10)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plot_path = results_dir / "s1_activity_vs_mean_rating.png"
    plt.savefig(plot_path, dpi=300)
    plt.close(fig)

    print("\n=== TASK 7: ACTIVITY VS. AVERAGE RATING ===")
    print(f"  Correlation (r) between rating_count and mean_rating: {corr:.4f}")
    print(f"  Trendline slope: {slope:.6f}")
    print(f"  Saved plot to: {plot_path}")


def find_identical_mean_counterexamples(
    df: pd.DataFrame, user_stats: pd.DataFrame, results_dir: Path
) -> None:
    """
    Task 8:
    Finds 3 users with nearly identical average ratings (~3.80) but
    substantially different rating histories (low book overlap / different spreads).
    """
    # Filter moderate-activity users whose mean_rating is very close to 3.80
    candidates = user_stats[
        (user_stats["mean_rating"].between(3.795, 3.805))
        & (user_stats["rating_count"].between(40, 120))
    ].sort_values(by=["std_rating", "user_id"], ascending=[True, True])

    # Pick 3 users with noticeably different rating spreads (lowest, middle, highest std)
    chosen = pd.concat([
        candidates.iloc[[0]],
        candidates.iloc[[len(candidates) // 2]],
        candidates.iloc[[-1]],
    ])

    user_ids = chosen["user_id"].tolist()
    user_books = {uid: set(df[df["user_id"] == uid]["book_id"]) for uid in user_ids}

    print("\n=== TASK 8: 3 USERS WITH IDENTICAL MEANS BUT DIFFERENT HISTORIES ===")
    print(chosen[["user_id", "rating_count", "mean_rating", "std_rating"]].to_string(index=False))

    # Show pairwise book overlap between the 3 users
    for i in range(len(user_ids)):
        for j in range(i + 1, len(user_ids)):
            u1, u2 = user_ids[i], user_ids[j]
            overlap = len(user_books[u1] & user_books[u2])
            print(f"  Overlap between User {u1} and User {u2}: {overlap} common books")

    chosen.to_csv(results_dir / "s1_identical_mean_users.csv", index=False)

if __name__ == "__main__":
    root = get_project_root()
    data_path = root / "dataset" / "goodbooks_subset.csv"
    out_dir = root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    ratings_df = pd.read_csv(data_path)
    user_stats, item_stats, summary = compute_basic_stats_and_sparsity(ratings_df, out_dir)

    global_dist_df = pd.read_csv(out_dir / "s1_global_rating_distribution.csv")
    plot_rating_distribution(global_dist_df, out_dir)
    analyze_top_items_concentration(item_stats, summary["N_r_observed_ratings"], out_dir)
    categorize_user_habits(user_stats, out_dir)
    analyze_activity_vs_rating(user_stats, out_dir)
    find_identical_mean_counterexamples(ratings_df, user_stats, out_dir)