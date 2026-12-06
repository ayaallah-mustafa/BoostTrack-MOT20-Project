from pathlib import Path
from datetime import datetime
import csv
import re
import shutil
import sys

import numpy as np
import trackeval


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path.cwd()

if not (ROOT / "main.py").exists():
    raise RuntimeError(
        "Run this script from the official_BoostTrack folder."
    )

SEQUENCES = {
    "MOT20-01": (216, 429),
    "MOT20-02": (1393, 2782),
    "MOT20-03": (1204, 2405),
    "MOT20-05": (1659, 3315),
}

LENGTHS = {
    "MOT20-01": 214,
    "MOT20-02": 1390,
    "MOT20-03": 1202,
    "MOT20-05": 1657,
}

RAW_GT = ROOT / "data" / "MOT20" / "train"

TRACKERS = {
    "SORT":
        ROOT.parent / "results" / "SORT_val_half",

    "BoostTrack_Original":
        ROOT / "results/trackers/MOT20-val/MOT20_FULL_CPU/data",

    "BoostTrack_Linear":
        ROOT / "results/trackers/MOT20-val/MOT20_FULL_CPU_post/data",

    "BoostTrack_GBI":
        ROOT / "results/trackers/MOT20-val/MOT20_FULL_CPU_post_gbi/data",

    "CMC_Original":
        ROOT / "results/trackers/MOT20-val/MOT20_CMC_CPU/data",

    "CMC_Linear":
        ROOT / "results/trackers/MOT20-val/MOT20_CMC_CPU_post/data",

    "CMC_GBI":
        ROOT / "results/trackers/MOT20-val/MOT20_CMC_CPU_post_gbi/data",
}

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

RUN = ROOT / "results" / "official_trackeval_val_half" / f"run_{STAMP}"

GT_ROOT = RUN / "gt"
TRACKER_ROOT = RUN / "trackers"
OUTPUT_ROOT = RUN / "trackeval_output"


# ============================================================
# 2. CHECK INPUT FILES
# ============================================================

print("\n" + "=" * 65)
print("STEP 1: CHECKING INPUT FILES")
print("=" * 65)

missing = []

for seq in SEQUENCES:
    gt = RAW_GT / seq / "gt" / "gt.txt"

    if not gt.exists():
        missing.append(str(gt))

for name, folder in TRACKERS.items():
    for seq in SEQUENCES:
        result = folder / f"{seq}.txt"

        if not result.exists():
            missing.append(str(result))

if missing:
    print("\nMissing files:")
    for item in missing:
        print(item)
    sys.exit("Evaluation stopped. Missing input files.")

print("All GT and tracker files found.")
print("Trackers:", len(TRACKERS))
print("Sequences:", len(SEQUENCES))


# ============================================================
# 3. CREATE VALIDATION-HALF GROUND TRUTH
# ============================================================

print("\n" + "=" * 65)
print("STEP 2: PREPARING ORIGINAL MOT20 GROUND TRUTH")
print("=" * 65)

for seq, (first_frame, last_frame) in SEQUENCES.items():

    source = RAW_GT / seq / "gt" / "gt.txt"

    target_dir = GT_ROOT / seq / "gt"
    target_dir.mkdir(parents=True, exist_ok=True)

    target = target_dir / "gt.txt"

    count = 0

    with source.open("r") as src, target.open("w") as dst:

        for line in src:

            fields = line.strip().split(",")

            if len(fields) != 9:
                raise ValueError(
                    f"Unexpected GT format in {source}"
                )

            original_frame = int(float(fields[0]))

            if first_frame <= original_frame <= last_frame:

                # Convert original frame to validation-half frame.
                fields[0] = str(
                    original_frame - first_frame + 1
                )

                # Keep all 9 original columns:
                # frame,id,x,y,w,h,mark,class,visibility
                dst.write(",".join(fields) + "\n")

                count += 1

    # Prepare seqinfo.ini with validation-half length.
    source_ini = RAW_GT / seq / "seqinfo.ini"
    target_ini = GT_ROOT / seq / "seqinfo.ini"

    ini_text = source_ini.read_text()

    updated, replacements = re.subn(
        r"(?m)^(\s*seqLength\s*=\s*)\d+\s*$",
        rf"\g<1>{LENGTHS[seq]}",
        ini_text,
        count=1
    )

    if replacements != 1:
        raise RuntimeError(
            f"Could not update seqLength for {seq}"
        )

    target_ini.write_text(updated)

    print(
        f"{seq}: {count:,} GT rows | "
        f"{LENGTHS[seq]} validation frames"
    )


# ============================================================
# 4. PREPARE TRACKER RESULTS
# ============================================================

print("\n" + "=" * 65)
print("STEP 3: PREPARING TRACKER RESULTS")
print("=" * 65)

for tracker_name, source_folder in TRACKERS.items():

    target_folder = (
        TRACKER_ROOT / tracker_name / "data"
    )

    target_folder.mkdir(parents=True, exist_ok=True)

    for seq in SEQUENCES:

        source = source_folder / f"{seq}.txt"
        target = target_folder / f"{seq}.txt"

        # MOTChallenge tracker detections are normalized to
        # 7 columns so TrackEval assigns pedestrian class 1.
        # Original 10-column result files remain untouched.
        with source.open("r") as src, target.open("w") as dst:

            for line in src:

                fields = line.strip().split(",")

                if len(fields) < 7:
                    raise ValueError(
                        f"Invalid tracker row in {source}: {line}"
                    )

                dst.write(",".join(fields[:7]) + "\n")

    print(f"{tracker_name}: prepared 4 sequences")


# ============================================================
# 5. CONFIGURE OFFICIAL TRACKEVAL
# ============================================================

print("\n" + "=" * 65)
print("STEP 4: CONFIGURING TRACKEVAL")
print("=" * 65)

dataset_config = (
    trackeval.datasets.MotChallenge2DBox
    .get_default_dataset_config()
)

dataset_config.update({

    "GT_FOLDER": str(GT_ROOT),

    "TRACKERS_FOLDER": str(TRACKER_ROOT),

    "OUTPUT_FOLDER": str(OUTPUT_ROOT),

    "TRACKERS_TO_EVAL": list(TRACKERS.keys()),

    "CLASSES_TO_EVAL": ["pedestrian"],

    "BENCHMARK": "MOT20",

    "SPLIT_TO_EVAL": "val_half",

    "INPUT_AS_ZIP": False,

    "DO_PREPROC": True,

    "TRACKER_SUB_FOLDER": "data",

    "OUTPUT_SUB_FOLDER": "",

    "SKIP_SPLIT_FOL": True,

    "SEQ_INFO": LENGTHS,

    "SEQMAP_FOLDER": None,

    "SEQMAP_FILE": None,

    "PRINT_CONFIG": True,
})

eval_config = trackeval.Evaluator.get_default_eval_config()

eval_config.update({

    "USE_PARALLEL": False,

    "PRINT_RESULTS": True,

    "PRINT_ONLY_COMBINED": False,

    "OUTPUT_SUMMARY": True,

    "OUTPUT_DETAILED": True,

    "PLOT_CURVES": False,

    "TIME_PROGRESS": True,
})

dataset = trackeval.datasets.MotChallenge2DBox(
    dataset_config
)

metrics = [
    trackeval.metrics.HOTA(),
    trackeval.metrics.CLEAR(),
    trackeval.metrics.Identity(),
]

print("Dataset configured successfully.")
print("Benchmark: MOT20")
print("Preprocessing: Enabled")
print("Metrics: HOTA, CLEAR, Identity")


# ============================================================
# 6. RUN EVALUATION
# ============================================================

print("\n" + "=" * 65)
print("STEP 5: RUNNING OFFICIAL TRACKEVAL")
print("=" * 65)

evaluator = trackeval.Evaluator(eval_config)

results, messages = evaluator.evaluate(
    [dataset],
    metrics
)

print("\nTrackEval evaluation completed.")


# ============================================================
# 7. EXTRACT COMBINED METRICS
# ============================================================

print("\n" + "=" * 65)
print("STEP 6: EXPORTING FINAL COMPARISON")
print("=" * 65)


def scalar(value):

    if isinstance(value, (list, tuple, np.ndarray)):
        return float(np.mean(value))

    return float(value)


dataset_name = dataset.get_name()

if dataset_name not in results:
    raise RuntimeError(
        f"Dataset result not found: {dataset_name}. "
        f"Available: {list(results.keys())}"
    )

rows = []

for tracker_name in TRACKERS:

    tracker_result = results[dataset_name][tracker_name]

    combined = tracker_result["COMBINED_SEQ"]["pedestrian"]

    hota = combined["HOTA"]
    clear = combined["CLEAR"]
    identity = combined["Identity"]

    row = {

        "Tracker": tracker_name,

        "HOTA": scalar(hota["HOTA"]),

        "DetA": scalar(hota["DetA"]),

        "AssA": scalar(hota["AssA"]),

        "MOTA": scalar(clear["MOTA"]),

        "IDF1": scalar(identity["IDF1"]),

        "ID_Switches": scalar(clear["IDSW"]),

        "False_Positives": scalar(clear["CLR_FP"]),

        "False_Negatives": scalar(clear["CLR_FN"]),

        "True_Positives": scalar(clear["CLR_TP"]),
    }

    rows.append(row)


# ============================================================
# 8. SAVE CSV
# ============================================================

csv_file = RUN / "official_trackeval_comparison.csv"

with csv_file.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)


# ============================================================
# 9. PRINT FINAL RESULTS
# ============================================================

print("\n" + "=" * 100)
print("FINAL MOT20 VALIDATION-HALF COMPARISON")
print("=" * 100)

for row in rows:

    print(f"\n{row['Tracker']}")

    print(f"HOTA: {row['HOTA']:.4f}")
    print(f"DetA: {row['DetA']:.4f}")
    print(f"AssA: {row['AssA']:.4f}")
    print(f"MOTA: {row['MOTA']:.4f}")
    print(f"IDF1: {row['IDF1']:.4f}")

    print(f"ID Switches: {row['ID_Switches']:.0f}")
    print(f"FP: {row['False_Positives']:.0f}")
    print(f"FN: {row['False_Negatives']:.0f}")


best = max(rows, key=lambda x: x["HOTA"])

print("\n" + "=" * 100)
print("BEST TRACKER BY HOTA:", best["Tracker"])
print("HOTA:", round(best["HOTA"], 4))
print("MOTA:", round(best["MOTA"], 4))
print("IDF1:", round(best["IDF1"], 4))

print("\nCSV saved to:")
print(csv_file)

print("\nNative TrackEval reports:")
print(OUTPUT_ROOT)

print("\nEvaluation completed successfully.")
print("=" * 100)

