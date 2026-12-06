
import json
import csv
import shutil
from pathlib import Path

import numpy as np
import trackeval


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

ANNOTATIONS = ROOT / "data" / "MOT20" / "annotations" / "val_half.json"

OUTPUT = ROOT / "results" / "hota_evaluation"

GT_ROOT = OUTPUT / "gt"
TRACKERS_ROOT = OUTPUT / "trackers"
SUMMARY_ROOT = OUTPUT / "summaries"

SEQUENCES = [
    "MOT20-01",
    "MOT20-02",
    "MOT20-03",
    "MOT20-05",
]

VERSIONS = {
    "Original": ROOT / "results" / "trackers" / "MOT20-val" / "MOT20_FULL_CPU" / "data",
    "Linear": ROOT / "results" / "trackers" / "MOT20-val" / "MOT20_FULL_CPU_post" / "data",
    "GBI": ROOT / "results" / "trackers" / "MOT20-val" / "MOT20_FULL_CPU_post_gbi" / "data",
}

OUTPUT.mkdir(parents=True, exist_ok=True)
GT_ROOT.mkdir(parents=True, exist_ok=True)
TRACKERS_ROOT.mkdir(parents=True, exist_ok=True)
SUMMARY_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. LOAD VALIDATION ANNOTATIONS
# ============================================================

print("=" * 65)
print("STEP 1: Loading MOT20 validation annotations")
print("=" * 65)

if not ANNOTATIONS.exists():
    raise FileNotFoundError(f"Annotations not found: {ANNOTATIONS}")

with ANNOTATIONS.open("r", encoding="utf-8") as f:
    dataset = json.load(f)

images_by_sequence = {}
image_id_to_frame = {}
annotations_by_image = {}

for image in dataset["images"]:
    seq = image["file_name"].split("/")[0]

    if seq not in SEQUENCES:
        continue

    image_id_to_frame[image["id"]] = image["frame_id"]

    images_by_sequence.setdefault(seq, []).append(image)

for ann in dataset["annotations"]:
    image_id = ann["image_id"]

    if image_id not in image_id_to_frame:
        continue

    if ann.get("iscrowd", 0):
        continue

    annotations_by_image.setdefault(image_id, []).append(ann)

sequence_lengths = {}

for seq in SEQUENCES:
    images = images_by_sequence.get(seq, [])

    if not images:
        raise RuntimeError(f"No validation images found for {seq}")

    frames = [image["frame_id"] for image in images]

    if sorted(frames) != list(range(1, len(frames) + 1)):
        raise RuntimeError(f"Unexpected frame numbering in {seq}")

    sequence_lengths[seq] = len(frames)

    print(f"{seq}: {len(frames)} frames")


# ============================================================
# 2. CREATE TRACK EVAL GROUND TRUTH
# ============================================================

print("\n" + "=" * 65)
print("STEP 2: Preparing Ground Truth")
print("=" * 65)

for seq in SEQUENCES:

    gt_file = GT_ROOT / seq / "gt" / "gt.txt"
    gt_file.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    for image in images_by_sequence[seq]:
        frame = image["frame_id"]
        image_id = image["id"]

        for ann in annotations_by_image.get(image_id, []):

            track_id = ann["track_id"]
            x, y, w, h = ann["bbox"]

            # MOTChallenge columns:
            # frame, id, x, y, width, height,
            # confidence/mark, class, visibility

            rows.append(
                (frame, track_id, x, y, w, h, 1, 1, 1)
            )

    rows.sort(key=lambda row: (row[0], row[1]))

    with gt_file.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(",".join(str(value) for value in row) + "\n")

    print(f"{seq}: {len(rows)} GT annotations created")


# ============================================================
# 3. PREPARE TRACKER RESULT FOLDERS
# ============================================================

print("\n" + "=" * 65)
print("STEP 3: Preparing tracker results")
print("=" * 65)

for version, source_dir in VERSIONS.items():

    if not source_dir.exists():
        raise FileNotFoundError(f"Missing results folder: {source_dir}")

    destination = TRACKERS_ROOT / version / "data"
    destination.mkdir(parents=True, exist_ok=True)

    for seq in SEQUENCES:

        source_file = source_dir / f"{seq}.txt"
        destination_file = destination / f"{seq}.txt"

        if not source_file.exists():
            raise FileNotFoundError(f"Missing tracker file: {source_file}")

        shutil.copy2(source_file, destination_file)

    print(f"{version}: 4 result files prepared")


# ============================================================
# 4. CONFIGURE TRACKEVAL
# ============================================================

print("\n" + "=" * 65)
print("STEP 4: Configuring TrackEval")
print("=" * 65)

eval_config = trackeval.Evaluator.get_default_eval_config()

eval_config.update({
    "USE_PARALLEL": False,
    "PRINT_CONFIG": False,
    "PRINT_RESULTS": True,
    "PRINT_ONLY_COMBINED": False,
    "OUTPUT_SUMMARY": True,
    "OUTPUT_DETAILED": True,
    "PLOT_CURVES": False,
    "TIME_PROGRESS": True,
    "DISPLAY_LESS_PROGRESS": False,
    "BREAK_ON_ERROR": True,
})

dataset_config = (
    trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
)

dataset_config.update({
    "GT_FOLDER": str(GT_ROOT),
    "TRACKERS_FOLDER": str(TRACKERS_ROOT),
    "OUTPUT_FOLDER": str(SUMMARY_ROOT),

    "TRACKERS_TO_EVAL": list(VERSIONS.keys()),
    "TRACKER_SUB_FOLDER": "data",

    "BENCHMARK": "MOT20",
    "SPLIT_TO_EVAL": "val",

    "CLASSES_TO_EVAL": ["pedestrian"],
    "DO_PREPROC": True,

    "SKIP_SPLIT_FOL": True,
    "SEQ_INFO": sequence_lengths,

    "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt/gt.txt",

    "OUTPUT_SUB_FOLDER": "",
    "PRINT_CONFIG": False,
})

evaluator = trackeval.Evaluator(eval_config)

dataset_class = trackeval.datasets.MotChallenge2DBox
mot_dataset = dataset_class(dataset_config)

hota_metric = trackeval.metrics.HOTA()

print("TrackEval configured successfully.")


# ============================================================
# 5. RUN HOTA EVALUATION
# ============================================================

print("\n" + "=" * 65)
print("STEP 5: Running HOTA evaluation")
print("=" * 65)

results, messages = evaluator.evaluate(
    [mot_dataset],
    [hota_metric]
)


# ============================================================
# 6. EXTRACT AND SAVE RESULTS
# ============================================================

print("\n" + "=" * 65)
print("STEP 6: Extracting HOTA results")
print("=" * 65)

csv_file = OUTPUT / "hota_metrics.csv"

metric_names = ["HOTA", "DetA", "AssA", "LocA"]

csv_rows = []

for version in VERSIONS:

    if version not in results:
        print(f"Warning: No results returned for {version}")
        continue

    version_results = results[version]

    for seq, seq_result in version_results.items():

        if seq not in SEQUENCES and seq != "COMBINED_SEQ":
            continue

        if "pedestrian" not in seq_result:
            continue

        metrics = seq_result["pedestrian"]

        row = {
            "version": version,
            "sequence": seq,
        }

        for metric_name in metric_names:

            value = metrics.get(metric_name)

            if value is None:
                row[metric_name] = ""
            else:
                row[metric_name] = float(np.mean(value))

        csv_rows.append(row)

        print(f"\n{version} | {seq}")

        for metric_name in metric_names:
            value = row[metric_name]

            if value != "":
                print(f"{metric_name}: {value:.4f}")


# Save CSV
columns = ["version", "sequence"] + metric_names

with csv_file.open("w", newline="", encoding="utf-8-sig") as f:

    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(csv_rows)


# ============================================================
# FINISHED
# ============================================================

print("\n" + "=" * 65)
print("HOTA EVALUATION FINISHED")
print("=" * 65)

print(f"CSV: {csv_file}")
print(f"TrackEval summaries: {SUMMARY_ROOT}")
print(f"Rows saved: {len(csv_rows)}")
