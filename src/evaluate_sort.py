
from pathlib import Path
import json

import numpy as np
import pandas as pd

# Compatibility fix for motmetrics
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=None: np.asarray(
        a, dtype=dtype if dtype is not None else float
    )

import motmetrics as mm


# ============================================================
# PATHS
# ============================================================

PROJECT_PATH = Path(__file__).resolve().parent.parent

GT_JSON = (
    PROJECT_PATH
    / "data"
    / "MOT20"
    / "annotations"
    / "val_half.json"
)

SORT_FOLDER = PROJECT_PATH / "results" / "SORT"

OUTPUT_FOLDER = PROJECT_PATH / "results" / "evaluation"

REMAPPED_FOLDER = PROJECT_PATH / "results" / "SORT_val_half"

SEQUENCES = [
    "MOT20-01",
    "MOT20-02",
    "MOT20-03",
    "MOT20-05",
]

METRICS = [
    "num_frames",
    "mota",
    "motp",
    "idf1",
    "idp",
    "idr",
    "num_switches",
    "num_false_positives",
    "num_misses",
    "num_objects",
]


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

def load_validation_data():

    print("\nLoading validation annotations...")

    if not GT_JSON.exists():
        raise FileNotFoundError(
            f"Ground Truth JSON not found: {GT_JSON}"
        )

    with open(GT_JSON, "r", encoding="utf-8") as file:
        data = json.load(file)

    images_by_id = {
        image["id"]: image
        for image in data["images"]
    }

    frame_maps = {
        sequence: {}
        for sequence in SEQUENCES
    }

    sequence_lengths = {
        sequence: 0
        for sequence in SEQUENCES
    }

    # Original frame number -> validation frame number
    for image in data["images"]:

        sequence = Path(image["file_name"]).parts[0]

        if sequence not in frame_maps:
            continue

        original_frame = int(
            Path(image["file_name"]).stem
        )

        validation_frame = int(image["frame_id"])

        frame_maps[sequence][original_frame] = validation_frame

        sequence_lengths[sequence] = max(
            sequence_lengths[sequence],
            validation_frame
        )

    ground_truth = {
        sequence: {}
        for sequence in SEQUENCES
    }

    # Load pedestrian annotations
    for annotation in data["annotations"]:

        image = images_by_id[annotation["image_id"]]

        sequence = Path(image["file_name"]).parts[0]

        if sequence not in ground_truth:
            continue

        if annotation["category_id"] != 1:
            continue

        if annotation.get("iscrowd", 0) != 0:
            continue

        original_frame = int(
            Path(image["file_name"]).stem
        )

        validation_frame = frame_maps[sequence][
            original_frame
        ]

        track_id = int(annotation["track_id"])

        x, y, width, height = annotation["bbox"]

        ground_truth[sequence].setdefault(
            validation_frame, []
        ).append(
            (
                track_id,
                float(x),
                float(y),
                float(width),
                float(height),
            )
        )

    print("\nValidation data loaded:")

    for sequence in SEQUENCES:

        print(
            f"{sequence}: "
            f"{sequence_lengths[sequence]} frames, "
            f"{sum(len(v) for v in ground_truth[sequence].values())} GT objects"
        )

        if not frame_maps[sequence]:
            raise ValueError(
                f"No validation frames found for {sequence}"
            )

    return ground_truth, frame_maps, sequence_lengths


# ============================================================
# LOAD AND REMAP SORT RESULTS
# ============================================================

def prepare_sort_results(frame_maps):

    print("\nPreparing SORT results...")

    REMAPPED_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    tracker_results = {}

    for sequence in SEQUENCES:

        source_file = (
            SORT_FOLDER / f"{sequence}.txt"
        )

        if not source_file.exists():
            raise FileNotFoundError(
                f"SORT result not found: {source_file}"
            )

        tracker = pd.read_csv(
            source_file,
            header=None
        )

        if tracker.shape[1] < 6:
            raise ValueError(
                f"Invalid MOT format in {source_file}"
            )

        tracker[0] = tracker[0].astype(int)

        frame_map = frame_maps[sequence]

        # Keep only frames belonging to val_half
        tracker = tracker[
            tracker[0].isin(frame_map.keys())
        ].copy()

        if tracker.empty:
            raise ValueError(
                f"No SORT detections matched validation frames in {sequence}"
            )

        # Convert original frame numbers to validation frame numbers
        tracker[0] = tracker[0].map(frame_map).astype(int)

        tracker[1] = tracker[1].astype(int)

        # Save remapped results without changing original SORT files
        tracker = tracker.sort_values(
            by=[0, 1]
        )

        output_file = (
            REMAPPED_FOLDER / f"{sequence}.txt"
        )

        tracker.to_csv(
            output_file,
            header=False,
            index=False
        )

        tracker_results[sequence] = tracker

        print(
            f"{sequence}: "
            f"{len(tracker)} detections prepared"
        )

    return tracker_results


# ============================================================
# CONVERT BOUNDING BOXES
# ============================================================

def get_boxes(rows):

    if len(rows) == 0:
        return np.empty((0, 4), dtype=float)

    return np.asarray(
        [row[1:5] for row in rows],
        dtype=float
    )


# ============================================================
# EVALUATE ONE SEQUENCE
# ============================================================

def evaluate_sequence(
    sequence,
    gt_frames,
    tracker,
    sequence_length
):

    accumulator = mm.MOTAccumulator(
        auto_id=True
    )

    tracker_by_frame = {}

    for row in tracker.itertuples(
        index=False,
        name=None
    ):

        frame = int(row[0])
        track_id = int(row[1])

        bbox = (
            float(row[2]),
            float(row[3]),
            float(row[4]),
            float(row[5]),
        )

        tracker_by_frame.setdefault(
            frame, []
        ).append(
            (track_id, *bbox)
        )

    # Evaluate every validation frame, including empty frames
    for frame in range(1, sequence_length + 1):

        gt_rows = gt_frames.get(frame, [])

        tracker_rows = tracker_by_frame.get(
            frame, []
        )

        gt_ids = np.asarray(
            [row[0] for row in gt_rows],
            dtype=int
        )

        tracker_ids = np.asarray(
            [row[0] for row in tracker_rows],
            dtype=int
        )

        gt_boxes = get_boxes(gt_rows)

        tracker_boxes = get_boxes(tracker_rows)

        distances = mm.distances.iou_matrix(
            gt_boxes,
            tracker_boxes,
            max_iou=0.5
        )

        accumulator.update(
            gt_ids,
            tracker_ids,
            distances
        )

    return accumulator


# ============================================================
# MAIN
# ============================================================

def evaluate():

    print("=" * 60)
    print("SORT EVALUATION - MOT20 VALIDATION")
    print("=" * 60)

    ground_truth, frame_maps, sequence_lengths = (
        load_validation_data()
    )

    tracker_results = prepare_sort_results(
        frame_maps
    )

    accumulators = []
    sequence_names = []

    print("\nStarting evaluation...")

    for sequence in SEQUENCES:

        print(f"\nEvaluating {sequence}...")

        accumulator = evaluate_sequence(
            sequence=sequence,
            gt_frames=ground_truth[sequence],
            tracker=tracker_results[sequence],
            sequence_length=sequence_lengths[sequence],
        )

        accumulators.append(accumulator)
        sequence_names.append(sequence)

    metrics_handler = mm.metrics.create()

    summary = metrics_handler.compute_many(
        accumulators,
        metrics=METRICS,
        names=sequence_names,
        generate_overall=True,
    )

    print("\n" + "=" * 60)
    print("SORT MOT20 VALIDATION RESULTS")
    print("=" * 60)

    print(summary.to_string())

    OUTPUT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        OUTPUT_FOLDER
        / "SORT_MOT20_val_half_metrics.csv"
    )

    summary.to_csv(output_file)

    print("\nEvaluation completed successfully.")

    print(f"\nMetrics CSV:\n{output_file}")

    print(f"\nRemapped SORT results:\n{REMAPPED_FOLDER}")


if __name__ == "__main__":
    evaluate()
