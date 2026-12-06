import json
import csv
from pathlib import Path
import motmetrics as mm

ROOT = Path(".")
ANNOTATIONS = ROOT / "data/MOT20/annotations/val_half.json"
OUTPUT = ROOT / "results/evaluation"

SEQUENCES = [
    "MOT20-01",
    "MOT20-02",
    "MOT20-03",
    "MOT20-05",
]

VERSIONS = {
    "Original": ROOT / "results/trackers/MOT20-val/MOT20_FULL_CPU/data",
    "Linear": ROOT / "results/trackers/MOT20-val/MOT20_FULL_CPU_post/data",
    "GBI": ROOT / "results/trackers/MOT20-val/MOT20_FULL_CPU_post_gbi/data",
}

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
    "precision",
    "recall",
]

OUTPUT.mkdir(parents=True, exist_ok=True)

# Load validation annotations
with ANNOTATIONS.open() as f:
    dataset = json.load(f)

images_by_sequence = {}

for image in dataset["images"]:
    seq = image["file_name"].split("/")[0]
    images_by_sequence.setdefault(seq, {})[image["id"]] = image["frame_id"]

# Create validation GT files directly from JSON annotations
gt_dir = OUTPUT / "ground_truth"
gt_dir.mkdir(parents=True, exist_ok=True)

for seq in SEQUENCES:
    image_mapping = images_by_sequence[seq]
    rows = []

    for ann in dataset["annotations"]:
        image_id = ann["image_id"]

        if image_id not in image_mapping:
            continue

        if ann.get("iscrowd", 0):
            continue

        frame = image_mapping[image_id]
        track_id = ann["track_id"]
        x, y, w, h = ann["bbox"]

        rows.append(
            (frame, track_id, x, y, w, h, 1, 1, -1)
        )

    rows.sort(key=lambda row: (row[0], row[1]))

    gt_file = gt_dir / f"{seq}.txt"

    with gt_file.open("w") as f:
        for row in rows:
            f.write(",".join(map(str, row)) + "\n")

    print(f"Created GT: {seq} | {len(rows)} annotations")

# Evaluate all versions
all_csv_rows = []

for version, result_dir in VERSIONS.items():
    print(f"\n{'=' * 60}")
    print(f"Evaluating: {version}")
    print("=" * 60)

    accumulators = []
    names = []

    for seq in SEQUENCES:
        gt_file = gt_dir / f"{seq}.txt"
        tracker_file = result_dir / f"{seq}.txt"

        if not tracker_file.exists():
            raise FileNotFoundError(f"Missing tracker result: {tracker_file}")

        gt = mm.io.loadtxt(str(gt_file), fmt="mot15-2D")
        tracker = mm.io.loadtxt(str(tracker_file), fmt="mot15-2D")

        acc = mm.utils.compare_to_groundtruth(
            gt, tracker, "iou", distth=0.5
        )

        accumulators.append(acc)
        names.append(seq)

        summary = mm.metrics.create().compute(
            acc,
            metrics=METRICS,
            name=seq
        )

        row = summary.loc[seq].to_dict()
        row["version"] = version
        row["sequence"] = seq
        all_csv_rows.append(row)

        print(f"\n{seq}")
        print(f"MOTA: {row['mota']:.4f}")
        print(f"IDF1: {row['idf1']:.4f}")
        print(f"MOTP: {row['motp']:.4f}")
        print(f"ID Switches: {row['num_switches']}")
        print(f"FP: {row['num_false_positives']}")
        print(f"FN: {row['num_misses']}")

    # Combined overall metrics across the four sequences
    overall = mm.metrics.create().compute_many(
        accumulators,
        names=names,
        metrics=METRICS,
        generate_overall=True
    )

    overall_row = overall.loc["OVERALL"].to_dict()
    overall_row["version"] = version
    overall_row["sequence"] = "OVERALL"
    all_csv_rows.append(overall_row)

    print(f"\n--- {version} OVERALL ---")
    print(f"MOTA: {overall_row['mota']:.4f}")
    print(f"IDF1: {overall_row['idf1']:.4f}")
    print(f"MOTP: {overall_row['motp']:.4f}")
    print(f"ID Switches: {overall_row['num_switches']}")
    print(f"FP: {overall_row['num_false_positives']}")
    print(f"FN: {overall_row['num_misses']}")

# Save CSV
csv_file = OUTPUT / "boosttrack_metrics.csv"

columns = ["version", "sequence"] + METRICS

with csv_file.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()

    for row in all_csv_rows:
        writer.writerow({
            key: row.get(key, "")
            for key in columns
        })

print("\n" + "=" * 60)
print("EVALUATION COMPLETED")
print(f"CSV saved to: {csv_file}")
print("=" * 60)
