
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

SEQUENCES = [
    "MOT20-01",
    "MOT20-02",
    "MOT20-03",
    "MOT20-05",
]

# Original SORT baseline
BASELINE = {
    "MOT20-01": {
        "mota": 0.482184, "motp": 0.084990, "idf1": 0.550098,
        "idp": 0.734775, "idr": 0.439607,
        "num_switches": 81, "num_false_positives": 1113,
        "num_misses": 9095, "num_objects": 19870, "num_frames": 429,
    },
    "MOT20-02": {
        "mota": 0.452133, "motp": 0.079285, "idf1": 0.479603,
        "idp": 0.677398, "idr": 0.371211,
        "num_switches": 494, "num_false_positives": 7170,
        "num_misses": 77114, "num_objects": 154742, "num_frames": 2782,
    },
    "MOT20-03": {
        "mota": 0.425703, "motp": 0.135572, "idf1": 0.503139,
        "idp": 0.767675, "idr": 0.374194,
        "num_switches": 1212, "num_false_positives": 9076,
        "num_misses": 169845, "num_objects": 313658, "num_frames": 2405,
    },
    "MOT20-05": {
        "mota": 0.418050, "motp": 0.124367, "idf1": 0.447801,
        "idp": 0.655601, "idr": 0.340026,
        "num_switches": 2085, "num_false_positives": 31468,
        "num_misses": 342587, "num_objects": 646344, "num_frames": 3315,
    },
}

# Experiment folders
EXPERIMENTS = [
    ("IoU=0.2", "iou_0.2"),
    ("MaxAge=15", "max_age_15"),
    ("MaxAge=60", "max_age_60"),
    ("MinHits=1", "min_hits_1"),
    ("Combined: MaxAge=60 + MinHits=1", "combined_age60_hits1"),
    ("DTC: MaxAge=60 + MinHits=1", "DTC_age60_hits1"),
]

METRICS = [
    "mota",
    "motp",
    "idf1",
    "idp",
    "idr",
    "num_switches",
    "num_false_positives",
    "num_misses",
    "num_objects",
    "num_frames",
]


def read_metrics(csv_path):
    df = pd.read_csv(csv_path)

    if df.empty:
        raise ValueError(f"Empty metrics file: {csv_path}")

    row = df.iloc[0].to_dict()

    # Convert numeric values
    result = {}
    for metric in METRICS:
        if metric in row and pd.notna(row[metric]):
            result[metric] = float(row[metric])

    return result


def add_experiment(rows, experiment_name, folder_name):
    experiment_dir = RESULTS / "experiments" / folder_name

    for sequence in SEQUENCES:
        csv_path = (
            experiment_dir
            / sequence
            / f"{sequence}_metrics.csv"
        )

        if not csv_path.exists():
            print(f"Missing: {csv_path}")
            continue

        metrics = read_metrics(csv_path)

        row = {
            "experiment": experiment_name,
            "sequence": sequence,
        }
        row.update(metrics)
        rows.append(row)


def build_comparison():
    rows = []

    # Add baseline
    for sequence in SEQUENCES:
        row = {
            "experiment": "Baseline",
            "sequence": sequence,
        }
        row.update(BASELINE[sequence])
        rows.append(row)

    # Add all experiments
    for experiment_name, folder_name in EXPERIMENTS:
        add_experiment(rows, experiment_name, folder_name)

    comparison = pd.DataFrame(rows)

    output_path = RESULTS / "experiment_comparison.csv"
    comparison.to_csv(output_path, index=False)

    print("\n========== EXPERIMENT COMPARISON ==========\n")
    print(comparison.to_string(index=False))
    print(f"\nSaved: {output_path}")

    return comparison


def build_summary(comparison):
    summary_rows = []

    for experiment_name, group in comparison.groupby(
        "experiment", sort=False
    ):
        total_objects = group["num_objects"].sum()

        total_switches = group["num_switches"].sum()
        total_fp = group["num_false_positives"].sum()
        total_misses = group["num_misses"].sum()
        total_frames = group["num_frames"].sum()

        aggregate_mota = (
            1 - (
                total_switches + total_fp + total_misses
            ) / total_objects
        )

        summary_rows.append({
            "experiment": experiment_name,
            "sequences": group["sequence"].nunique(),
            "aggregate_mota": aggregate_mota,
            "mean_mota": group["mota"].mean(),
            "mean_idf1": group["idf1"].mean(),
            "mean_motp": group["motp"].mean(),
            "total_id_switches": total_switches,
            "total_false_positives": total_fp,
            "total_misses": total_misses,
            "total_objects": total_objects,
            "total_frames": total_frames,
        })

    summary = pd.DataFrame(summary_rows)

    output_path = RESULTS / "experiment_summary.csv"
    summary.to_csv(output_path, index=False)

    print("\n========== EXPERIMENT SUMMARY ==========\n")
    print(summary.to_string(index=False))
    print(f"\nSaved: {output_path}")

    return summary


if __name__ == "__main__":
    comparison = build_comparison()
    build_summary(comparison)

    print("\nComparison completed successfully!")
