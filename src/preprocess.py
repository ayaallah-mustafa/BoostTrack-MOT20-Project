from pathlib import Path
import configparser
import cv2
import numpy as np
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "MOT20"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "preprocessed"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


def read_sequence_info(sequence_path):
    config = configparser.ConfigParser()
    config.read(sequence_path / "seqinfo.ini")

    info = config["Sequence"]

    return {
        "width": int(info["imWidth"]),
        "height": int(info["imHeight"]),
        "length": int(info["seqLength"]),
    }


def validate_images(sequence_path, expected_length):
    image_path = sequence_path / "img1"

    images = sorted(image_path.glob("*.jpg"))

    readable_images = 0

    for image in images:
        img = cv2.imread(str(image))

        if img is not None:
            readable_images += 1

    return len(images), readable_images


def preprocess_detections(sequence_path, info):
    det_path = sequence_path / "det" / "det.txt"

    if not det_path.exists():
        print("Detection file missing!")
        return None

    df = pd.read_csv(det_path, header=None)

    if df.shape[1] < 6:
        print("Invalid detection format!")
        return None

    # Keep original data
    original_count = len(df)

    # Convert numeric columns
    df = df.apply(pd.to_numeric, errors="coerce")

    # Remove rows containing invalid numeric values
    df = df.dropna()

    # MOT detection columns
    frame = df.iloc[:, 0]
    x = df.iloc[:, 2]
    y = df.iloc[:, 3]
    w = df.iloc[:, 4]
    h = df.iloc[:, 5]

    # Remove invalid frames and boxes
    valid = (
        (frame >= 1)
        & (frame <= info["length"])
        & (w > 0)
        & (h > 0)
    )

    df = df.loc[valid].copy()

    # Clip bounding boxes to image boundaries
    df.iloc[:, 2] = df.iloc[:, 2].clip(0, info["width"])
    df.iloc[:, 3] = df.iloc[:, 3].clip(0, info["height"])

    df.iloc[:, 4] = np.minimum(
        df.iloc[:, 4],
        info["width"] - df.iloc[:, 2]
    )

    df.iloc[:, 5] = np.minimum(
        df.iloc[:, 5],
        info["height"] - df.iloc[:, 3]
    )

    # Remove boxes that became invalid after clipping
    valid_after_clipping = (
        (df.iloc[:, 4] > 0)
        & (df.iloc[:, 5] > 0)
    )

    df = df.loc[valid_after_clipping].copy()

    # Save processed detections
    output_path = OUTPUT_ROOT / sequence_path.name

    output_path.mkdir(parents=True, exist_ok=True)

    processed_file = output_path / "det_processed.txt"

    df.to_csv(
        processed_file,
        index=False,
        header=False,
        float_format="%.6f"
    )

    return original_count, len(df), processed_file


def main():
    train_path = DATA_ROOT / "train"

    sequences = sorted(
        folder for folder in train_path.iterdir()
        if folder.is_dir()
    )

    summary = []

    for sequence_path in sequences:

        print("\n" + "=" * 50)
        print(f"Processing: {sequence_path.name}")
        print("=" * 50)

        info = read_sequence_info(sequence_path)

        total_images, readable_images = validate_images(
            sequence_path,
            info["length"]
        )

        print(f"Images: {total_images}")
        print(f"Readable images: {readable_images}")

        detection_result = preprocess_detections(
            sequence_path,
            info
        )

        if detection_result is None:
            continue

        original_detections, processed_detections, output_file = (
            detection_result
        )

        print(f"Original detections: {original_detections}")
        print(f"Processed detections: {processed_detections}")
        print(f"Saved to: {output_file}")

        summary.append({
            "Sequence": sequence_path.name,
            "Images": total_images,
            "Readable Images": readable_images,
            "Original Detections": original_detections,
            "Processed Detections": processed_detections,
        })

    summary_df = pd.DataFrame(summary)

    summary_file = OUTPUT_ROOT / "preprocessing_summary.csv"

    summary_df.to_csv(summary_file, index=False)

    print("\n" + "=" * 50)
    print("PREPROCESSING COMPLETED")
    print("=" * 50)

    print(summary_df.to_string(index=False))

    print(f"\nSummary saved to: {summary_file}")


if __name__ == "__main__":
    main()