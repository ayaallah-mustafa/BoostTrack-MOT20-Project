from pathlib import Path
import pandas as pd


# =========================
# Paths
# =========================
PROJECT_PATH = Path(__file__).resolve().parent.parent

EVALUATION_PATH = PROJECT_PATH / "results" / "evaluation"

SEQUENCES = [
    "MOT20-01",
    "MOT20-02",
    "MOT20-03",
    "MOT20-05",
]


# =========================
# Load results
# =========================
def main():

    rows = []

    for sequence in SEQUENCES:

        file_path = EVALUATION_PATH / f"{sequence}_metrics.csv"

        if not file_path.exists():
            print(f"Missing results: {sequence}")
            continue

        df = pd.read_csv(file_path, index_col=0)

        row = df.iloc[0].to_dict()
        row["sequence"] = sequence

        rows.append(row)

    if not rows:
        print("No evaluation files found.")
        return

    results = pd.DataFrame(rows)

    # =========================
    # Aggregate calculations
    # =========================
    total_objects = results["num_objects"].sum()
    total_fp = results["num_false_positives"].sum()
    total_misses = results["num_misses"].sum()
    total_switches = results["num_switches"].sum()

    aggregate_mota = (
        1 - (total_fp + total_misses + total_switches) / total_objects
    )

    mean_mota = results["mota"].mean()
    mean_idf1 = results["idf1"].mean()

    # =========================
    # Display table
    # =========================
    columns = [
        "sequence",
        "num_frames",
        "mota",
        "idf1",
        "idp",
        "idr",
        "num_switches",
        "num_false_positives",
        "num_misses",
        "num_objects",
    ]

    results = results[columns]

    print("\n========== BASELINE RESULTS ==========\n")
    print(results.to_string(index=False))

    print("\n========== SUMMARY ==========\n")
    print(f"Total Frames: {results['num_frames'].sum():,}")
    print(f"Total GT Objects: {total_objects:,}")
    print(f"Total ID Switches: {total_switches:,}")
    print(f"Total False Positives: {total_fp:,}")
    print(f"Total Misses: {total_misses:,}")
    print(f"Aggregate MOTA: {aggregate_mota:.4f} ({aggregate_mota*100:.2f}%)")
    print(f"Mean MOTA: {mean_mota:.4f} ({mean_mota*100:.2f}%)")
    print(f"Mean IDF1: {mean_idf1:.4f} ({mean_idf1*100:.2f}%)")

    # =========================
    # Save
    # =========================
    output_file = EVALUATION_PATH / "baseline_summary.csv"

    results.to_csv(output_file, index=False)

    print(f"\nSaved to: {output_file}")


if __name__ == "__main__":
    main()