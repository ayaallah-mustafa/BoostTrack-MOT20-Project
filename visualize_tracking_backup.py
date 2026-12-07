import os
import json
import cv2
from collections import defaultdict

ANNOTATIONS = "data/MOT20/annotations/val_MOT20-01.json"
IMAGES_DIR = "data/MOT20/train"
RESULTS = "results/trackers/MOT20-val/MOT20-01_CPU_Test/data/MOT20-01.txt"
OUTPUT = "results/trackers/MOT20-val/MOT20-01_CPU_Test/MOT20-01_tracking.mp4"

# Load validation images and their frame numbers
with open(ANNOTATIONS, "r") as f:
    data = json.load(f)

images = sorted(data["images"], key=lambda x: x["frame_id"])

# Load tracking results
tracks = defaultdict(list)

with open(RESULTS, "r") as f:
    for line in f:
        values = line.strip().split(",")
        if len(values) < 7:
            continue

        frame = int(float(values[0]))
        track_id = int(float(values[1]))
        x, y, w, h = map(float, values[2:6])
        confidence = float(values[6])

        tracks[frame].append((track_id, x, y, w, h, confidence))

if not images:
    raise RuntimeError("No images found in validation JSON.")

first_path = os.path.join(IMAGES_DIR, images[0]["file_name"])
first_image = cv2.imread(first_path)

if first_image is None:
    raise FileNotFoundError(first_path)

height, width = first_image.shape[:2]
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

writer = cv2.VideoWriter(
    OUTPUT,
    cv2.VideoWriter_fourcc(*"mp4v"),
    15,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Could not create output video.")

for index, image_info in enumerate(images, start=1):
    image_path = os.path.join(IMAGES_DIR, image_info["file_name"])
    image = cv2.imread(image_path)

    if image is None:
        print("Skipped missing image:", image_path)
        continue

    for track_id, x, y, w, h, confidence in tracks[index]:
        x1, y1 = int(x), int(y)
        x2, y2 = int(x + w), int(y + h)

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"ID: {track_id} | {confidence:.2f}"
        cv2.putText(
            image, label, (x1, max(20, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            (0, 255, 0), 2
        )

    cv2.putText(
        image, f"Frame: {index}", (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 1,
        (0, 0, 255), 2
    )

    writer.write(image)

    if index % 25 == 0:
        print(f"Processed {index}/{len(images)} frames")

writer.release()
print("\nVideo created successfully:")
print(OUTPUT)

import json
import csv
import cv2
import colorsys

from pathlib import Path
from collections import defaultdict


BASE = Path(__file__).resolve().parent

ANNOTATIONS = BASE / "data/MOT20/annotations/test.json"
IMAGES_DIR = BASE / "data/MOT20/test"

RESULTS_DIR = (
    BASE / "results/trackers/MOT20-test/"
    "MOT20_Test_CMC_GBI_post_gbi/data"
)

OUTPUT_DIR = (
    BASE / "results/trackers/MOT20-test/"
    "MOT20_Test_CMC_GBI_post_gbi/videos"
)

SEQUENCES = [
    "MOT20-04",
    "MOT20-06",
    "MOT20-07",
    "MOT20-08",
]

FPS = 15


def track_color(track_id):
    hue = (track_id * 0.61803398875) % 1.0
    rgb = colorsys.hsv_to_rgb(hue, 0.85, 1.0)

    return tuple(
        int(v * 255) for v in reversed(rgb)
    )


def load_results(path):
    tracks = defaultdict(list)

    with open(path, "r", newline="") as file:
        reader = csv.reader(file)

        for row in reader:
            if len(row) < 7:
                continue

            frame_id = int(float(row[0]))
            track_id = int(float(row[1]))

            x, y, w, h = map(float, row[2:6])

            tracks[frame_id].append(
                (track_id, x, y, w, h)
            )

    return tracks


def draw_frame(frame, frame_id, detections):

    for track_id, x, y, w, h in detections:

        x1 = int(round(x))
        y1 = int(round(y))
        x2 = int(round(x + w))
        y2 = int(round(y + h))

        color = track_color(track_id)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            frame,
            f"ID: {track_id}",
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA
        )

    cv2.putText(
        frame,
        f"Frame: {frame_id}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Tracked Objects: {len(detections)}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    return frame


def create_video(sequence, images):

    print(f"\nStarting {sequence}")

    result_file = RESULTS_DIR / f"{sequence}.txt"

    if not result_file.exists():
        raise FileNotFoundError(result_file)

    tracks = load_results(result_file)

    images = sorted(
        images,
        key=lambda item: int(item["frame_id"])
    )

    if not images:
        raise RuntimeError(f"No images found for {sequence}")

    output_file = OUTPUT_DIR / f"{sequence}_tracking.mp4"

    writer = None
    processed = 0

    for image_info in images:

        frame_id = int(image_info["frame_id"])

        image_path = IMAGES_DIR / image_info["file_name"]

        frame = cv2.imread(str(image_path))

        if frame is None:
            print(f"Warning: cannot read {image_path}")
            continue

        detections = tracks.get(frame_id, [])

        frame = draw_frame(
            frame,
            frame_id,
            detections
        )

        if writer is None:

            height, width = frame.shape[:2]

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            writer = cv2.VideoWriter(
                str(output_file),
                fourcc,
                FPS,
                (width, height)
            )

            if not writer.isOpened():
                raise RuntimeError(
                    f"Cannot create video: {output_file}"
                )

        writer.write(frame)
        processed += 1

        if processed % 200 == 0:
            print(
                f"Processed {processed}/{len(images)} "
                f"frames in {sequence}"
            )

    if writer is not None:
        writer.release()

    print(f"Finished {sequence}")
    print(f"Frames processed: {processed}")
    print(f"Video saved: {output_file}")


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(ANNOTATIONS, "r") as file:
        data = json.load(file)

    print("MOT20 Test loaded")
    print(f"Total images: {len(data['images'])}")
    print(
        "Ground-truth annotations:",
        len(data.get("annotations", []))
    )

    grouped = defaultdict(list)

    for image_info in data["images"]:

        sequence = Path(
            image_info["file_name"]
        ).parts[0]

        if sequence in SEQUENCES:
            grouped[sequence].append(image_info)

    for sequence in SEQUENCES:

        print(
            f"{sequence}: {len(grouped[sequence])} images"
        )

        create_video(
            sequence,
            grouped[sequence]
        )

    print("\nAll MOT20 Test videos created successfully!")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
