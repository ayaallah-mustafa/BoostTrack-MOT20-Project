
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# 1. Paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SORT_FILE = (
    PROJECT_ROOT / "results" / "evaluation"
    / "SORT_MOT20_val_half_metrics.csv"
)

BOOSTTRACK_FILE = (
    PROJECT_ROOT / "official_BoostTrack" / "results"
    / "evaluation" / "boosttrack_metrics.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. Check files
# =========================================================

for file_path in [SORT_FILE, BOOSTTRACK_FILE]:
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")


# =========================================================
# 3. Load CSV files
# =========================================================

sort_df = pd.read_csv(SORT_FILE)
boost_df = pd.read_csv(BOOSTTRACK_FILE)

# SORT has an unnamed first column containing sequence names.
sort_df = sort_df.rename(
    columns={sort_df.columns[0]: "sequence"}
)

# Add tracker name.
sort_df["version"] = "SORT"


# =========================================================
# 4. Validate essential columns
# =========================================================

essential_columns = [
    "version",
    "sequence",
    "num_frames",
    "mota",
    "motp",
    "idf1",
    "idp",
    "idr",
    "num_switches",
]

for column in essential_columns:
    if column not in sort_df.columns:
        raise ValueError(f"Missing essential SORT column: {column}")

    if column not in boost_df.columns:
        raise ValueError(
            f"Missing essential BoostTrack column: {column}"
        )


# =========================================================
# 5. Use common columns
# =========================================================

optional_columns = [
    "num_false_positives",
    "num_misses",
    "num_objects",
]

available_optional = [
    column
    for column in optional_columns
    if column in sort_df.columns and column in boost_df.columns
]

selected_columns = essential_columns + available_optional

sort_df = sort_df[selected_columns].copy()
boost_df = boost_df[selected_columns].copy()

comparison_df = pd.concat(
    [sort_df, boost_df],
    ignore_index=True
)

# Convert numeric columns.
numeric_columns = [
    column for column in selected_columns
    if column not in ["version", "sequence"]
]

for column in numeric_columns:
    comparison_df[column] = pd.to_numeric(
        comparison_df[column],
        errors="coerce"
    )


# =========================================================
# 6. Save combined results
# =========================================================

all_results_path = OUTPUT_DIR / "all_trackers_comparison.csv"

comparison_df.to_csv(
    all_results_path,
    index=False
)


# =========================================================
# 7. Extract overall results
# =========================================================

overall_df = comparison_df[
    comparison_df["sequence"].astype(str).str.upper() == "OVERALL"
].copy()

if overall_df.empty:
    raise ValueError("No OVERALL rows found.")

overall_path = OUTPUT_DIR / "overall_trackers_comparison.csv"

overall_df.to_csv(
    overall_path,
    index=False
)


# =========================================================
# 8. Print comparison table
# =========================================================

display_columns = [
    column for column in [
        "version",
        "num_frames",
        "mota",
        "motp",
        "idf1",
        "num_switches",
        "num_false_positives",
        "num_misses",
    ]
    if column in overall_df.columns
]

print("\n" + "=" * 80)
print("OVERALL TRACKER COMPARISON")
print("=" * 80)

print(
    overall_df[display_columns].to_string(
        index=False,
        formatters={
            column: "{:.4f}".format
            for column in ["mota", "motp", "idf1"]
            if column in display_columns
        }
    )
)


# =========================================================
# 9. Plot metrics
# =========================================================

metrics = {
    "mota": ("MOTA Comparison", "MOTA"),
    "idf1": ("IDF1 Comparison", "IDF1"),
    "motp": ("MOTP Comparison", "MOTP (distance)"),
    "num_switches": (
        "ID Switches Comparison",
        "Number of ID Switches"
    ),
    "num_false_positives": (
        "False Positives Comparison",
        "Number of False Positives"
    ),
    "num_misses": (
        "Misses Comparison",
        "Number of Misses"
    ),
}

for metric, (title, ylabel) in metrics.items():

    if metric not in overall_df.columns:
        print(f"Skipping chart; column unavailable: {metric}")
        continue

    plt.figure(figsize=(10, 6))

    plt.bar(
        overall_df["version"],
        overall_df[metric]
    )

    plt.title(title)
    plt.xlabel("Tracker")
    plt.ylabel(ylabel)
    plt.xticks(rotation=15)
    plt.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()

    chart_path = OUTPUT_DIR / f"comparison_{metric}.png"

    plt.savefig(chart_path, dpi=300)
    plt.close()

    print(f"Saved: {chart_path}")


# =========================================================
# 10. Final report
# =========================================================

print("\n" + "=" * 80)
print("COMPARISON COMPLETED SUCCESSFULLY")
print("=" * 80)

print(f"Combined CSV: {all_results_path}")
print(f"Overall CSV:  {overall_path}")
print(f"Output folder: {OUTPUT_DIR}")

print("\nAvailable columns:")
print(selected_columns)
