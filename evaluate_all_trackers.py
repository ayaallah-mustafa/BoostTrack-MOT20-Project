import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

# NumPy 2.x compatibility with motmetrics 1.4.0
if not hasattr(np, "asfarray"):
    def asfarray_compat(a, dtype=float):
        return np.asarray(a, dtype=dtype)
    np.asfarray = asfarray_compat

import motmetrics as mm


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent

ANNOTATIONS = ROOT / "data" / "MOT20" / "annotations" / "val_half.json"
SORT_FOLDER = PROJECT_ROOT / "results" / "SORT_val_half"
BOOSTTRACK_ROOT = ROOT / "results" / "trackers" / "MOT20-val"

TRACKERS = {
    "SORT": SORT_FOLDER,

    # BoostTrack without CMC and without ReID
    "Original": BOOSTTRACK_ROOT / "MOT20_FULL_CPU" / "data",
    "Linear": BOOSTTRACK_ROOT / "MOT20_FULL_CPU_post" / "data",
    "GBI": BOOSTTRACK_ROOT / "MOT20_FULL_CPU_post_gbi" / "data",

    # BoostTrack with CMC enabled and ReID disabled
    "CMC Original": BOOSTTRACK_ROOT / "MOT20_CMC_CPU" / "data",
    "CMC Linear": BOOSTTRACK_ROOT / "MOT20_CMC_CPU_post" / "data",
    "CMC GBI": BOOSTTRACK_ROOT / "MOT20_CMC_CPU_post_gbi" / "data",
}

SEQUENCES = ["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"]
IOU_THRESHOLD = 0.5

METRICS = [
    "num_frames", "mota", "motp", "idf1", "idp", "idr",
    "num_switches", "num_false_positives", "num_misses",
    "precision", "recall",
]

OUTPUT_DIR = ROOT / "results" / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# New filenames preserve the previous evaluation CSV files.
OUTPUT_FILE_NAME = "unified_tracker_metrics_with_cmc.csv"
OVERALL_FILE_NAME = "unified_overall_comparison_with_cmc.csv"


# ============================================================
# 2. LOAD GROUND TRUTH
# ============================================================

def load_ground_truth():
    if not ANNOTATIONS.exists():
        raise FileNotFoundError(f"Ground Truth not found: {ANNOTATIONS}")

    with ANNOTATIONS.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    images_by_id = {}
    sequence_lengths = {}

    for image in dataset["images"]:
        sequence = Path(image["file_name"]).parts[0]
        if sequence not in SEQUENCES:
            continue

        image_id = image["id"]
        frame_id = int(image["frame_id"])
        images_by_id[image_id] = (sequence, frame_id)
        sequence_lengths[sequence] = max(
            sequence_lengths.get(sequence, 0), frame_id
        )

    ground_truth = {sequence: {} for sequence in SEQUENCES}

    for annotation in dataset["annotations"]:
        image_id = annotation["image_id"]
        if image_id not in images_by_id:
            continue

        # Pedestrian category only; exclude crowd annotations.
        if annotation["category_id"] != 1:
            continue
        if annotation.get("iscrowd", 0) != 0:
            continue

        sequence, frame = images_by_id[image_id]
        track_id = int(annotation["track_id"])
        x, y, width, height = annotation["bbox"]

        ground_truth[sequence].setdefault(frame, []).append(
            (track_id, float(x), float(y), float(width), float(height))
        )

    print("\nGROUND TRUTH LOADED")
    for sequence in SEQUENCES:
        total_annotations = sum(
            len(rows) for rows in ground_truth[sequence].values()
        )
        print(
            f"{sequence}: {sequence_lengths[sequence]} frames | "
            f"{total_annotations} annotations"
        )

    return ground_truth, sequence_lengths


# ============================================================
# 3. LOAD TRACKER RESULTS
# ============================================================

def load_tracker_file(file_path, sequence_length):
    if not file_path.exists():
        raise FileNotFoundError(f"Tracker file not found: {file_path}")

    tracker_by_frame = {}

    with file_path.open("r", encoding="utf-8") as file:
        reader = csv.reader(file)

        for line_number, row in enumerate(reader, start=1):
            if not row:
                continue

            if len(row) < 6:
                raise ValueError(
                    f"Invalid MOT row in {file_path}, line {line_number}"
                )

            try:
                frame = int(float(row[0]))
                track_id = int(float(row[1]))
                x = float(row[2])
                y = float(row[3])
                width = float(row[4])
                height = float(row[5])
            except ValueError as error:
                raise ValueError(
                    f"Invalid values in {file_path}, "
                    f"line {line_number}: {row}"
                ) from error

            if frame < 1 or frame > sequence_length:
                continue
            if width <= 0 or height <= 0:
                continue

            tracker_by_frame.setdefault(frame, []).append(
                (track_id, x, y, width, height)
            )

    return tracker_by_frame


# ============================================================
# 4. CONVERT BOXES
# ============================================================

def get_boxes(rows):
    if len(rows) == 0:
        return np.empty((0, 4), dtype=float)

    return np.asarray([row[1:5] for row in rows], dtype=float)


# ============================================================
# 5. EVALUATE ONE SEQUENCE
# ============================================================

def evaluate_sequence(ground_truth, tracker_results, sequence_length):
    accumulator = mm.MOTAccumulator(auto_id=True)

    # Evaluate every validation frame, including empty frames.
    for frame in range(1, sequence_length + 1):
        gt_rows = ground_truth.get(frame, [])
        tracker_rows = tracker_results.get(frame, [])

        gt_ids = np.asarray([row[0] for row in gt_rows], dtype=int)
        tracker_ids = np.asarray([row[0] for row in tracker_rows], dtype=int)

        gt_boxes = get_boxes(gt_rows)
        tracker_boxes = get_boxes(tracker_rows)

        distances = mm.distances.iou_matrix(
            gt_boxes, tracker_boxes, max_iou=IOU_THRESHOLD
        )

        accumulator.update(gt_ids, tracker_ids, distances)

    return accumulator


# ============================================================
# 6. MAIN EVALUATION
# ============================================================

def evaluate_all_trackers():
    print("=" * 75)
    print("UNIFIED MOT20 TRACKER EVALUATION - INCLUDING CMC")
    print("=" * 75)

    ground_truth, sequence_lengths = load_ground_truth()

    # Validate all expected files before starting evaluation.
    print("\nCHECKING TRACKER RESULT FILES")
    for tracker_name, tracker_folder in TRACKERS.items():
        for sequence in SEQUENCES:
            tracker_file = tracker_folder / f"{sequence}.txt"
            if not tracker_file.exists():
                raise FileNotFoundError(
                    f"Missing result for {tracker_name}: {tracker_file}"
                )
    print("All tracker result files were found.")

    all_results = []

    for tracker_name, tracker_folder in TRACKERS.items():
        print("\n" + "=" * 75)
        print(f"EVALUATING: {tracker_name}")
        print("=" * 75)

        accumulators = []
        sequence_names = []

        for sequence in SEQUENCES:
            tracker_file = tracker_folder / f"{sequence}.txt"
            tracker_results = load_tracker_file(
                tracker_file, sequence_lengths[sequence]
            )

            accumulator = evaluate_sequence(
                ground_truth[sequence],
                tracker_results,
                sequence_lengths[sequence],
            )

            accumulators.append(accumulator)
            sequence_names.append(sequence)

            summary = mm.metrics.create().compute(
                accumulator, metrics=METRICS, name=sequence
            )
            row = summary.loc[sequence].to_dict()
            row["version"] = tracker_name
            row["sequence"] = sequence
            all_results.append(row)

            print(f"\n{sequence}")
            print(f"Frames: {sequence_lengths[sequence]}")
            print(f"MOTA: {row['mota']:.4f}")
            print(f"IDF1: {row['idf1']:.4f}")
            print(f"MOTP: {row['motp']:.4f}")
            print(f"ID Switches: {row['num_switches']}")
            print(f"FP: {row['num_false_positives']}")
            print(f"FN: {row['num_misses']}")

        # Overall results across all four sequences.
        overall = mm.metrics.create().compute_many(
            accumulators,
            names=sequence_names,
            metrics=METRICS,
            generate_overall=True,
        )

        overall_row = overall.loc["OVERALL"].to_dict()
        overall_row["version"] = tracker_name
        overall_row["sequence"] = "OVERALL"
        all_results.append(overall_row)

        print(f"\n--- {tracker_name} OVERALL ---")
        print(f"MOTA: {overall_row['mota']:.4f}")
        print(f"IDF1: {overall_row['idf1']:.4f}")
        print(f"MOTP: {overall_row['motp']:.4f}")
        print(f"ID Switches: {overall_row['num_switches']}")
        print(f"FP: {overall_row['num_false_positives']}")
        print(f"FN: {overall_row['num_misses']}")

    # ========================================================
    # 7. SAVE RESULTS
    # ========================================================

    results_df = pd.DataFrame(all_results)
    ordered_columns = ["version", "sequence"] + METRICS
    results_df = results_df[ordered_columns]

    output_file = OUTPUT_DIR / OUTPUT_FILE_NAME
    results_df.to_csv(output_file, index=False)

    overall_df = results_df[
        results_df["sequence"] == "OVERALL"
    ].copy()

    overall_file = OUTPUT_DIR / OVERALL_FILE_NAME
    overall_df.to_csv(overall_file, index=False)

    # ========================================================
    # 8. PRINT FINAL COMPARISON
    # ========================================================

    display_columns = [
        "version", "num_frames", "mota", "motp", "idf1",
        "num_switches", "num_false_positives", "num_misses",
    ]

    print("\n" + "=" * 100)
    print("FINAL UNIFIED TRACKER COMPARISON - INCLUDING CMC")
    print("=" * 100)
    print(
        overall_df[display_columns].to_string(
            index=False,
            formatters={
                "mota": "{:.4f}".format,
                "motp": "{:.4f}".format,
                "idf1": "{:.4f}".format,
            },
        )
    )

    print("\n" + "=" * 75)
    print("EVALUATION COMPLETED")
    print("=" * 75)
    print(f"Full results: {output_file}")
    print(f"Overall results: {overall_file}")


# ============================================================
# 9. RUN
# ============================================================

if __name__ == "__main__":
    evaluate_all_trackers()
