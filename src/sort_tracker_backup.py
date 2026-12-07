
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter


# ==========================================
# 1. Bounding Box Utilities
# ==========================================

def bbox_to_measurement(box):
    x1, y1, x2, y2 = box

    width = max(x2 - x1, 1e-6)
    height = max(y2 - y1, 1e-6)

    center_x = x1 + width / 2
    center_y = y1 + height / 2

    area = width * height
    ratio = width / height

    return np.array([
        center_x,
        center_y,
        area,
        ratio
    ], dtype=float).reshape(4, 1)


def state_to_bbox(state):
    state = np.asarray(state, dtype=float).reshape(-1)

    center_x = float(state[0])
    center_y = float(state[1])
    area = max(float(state[2]), 1e-6)
    ratio = max(float(state[3]), 1e-6)

    width = np.sqrt(area * ratio)
    height = area / width

    return np.array([
        center_x - width / 2,
        center_y - height / 2,
        center_x + width / 2,
        center_y + height / 2
    ], dtype=float)


def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = max(0, box1[2] - box1[0]) * max(
        0, box1[3] - box1[1]
    )

    area2 = max(0, box2[2] - box2[0]) * max(
        0, box2[3] - box2[1]
    )

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


# ==========================================
# 2. Kalman Box Tracker
# ==========================================

class KalmanBoxTracker:

    count = 0

    def __init__(self, bbox, confidence=1.0):

        self.kf = KalmanFilter(dim_x=7, dim_z=4)

        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1]
        ], dtype=float)

        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ], dtype=float)

        self.kf.R[2:, 2:] *= 10
        self.kf.P[4:, 4:] *= 1000
        self.kf.P *= 10

        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = bbox_to_measurement(bbox)

        KalmanBoxTracker.count += 1
        self.id = KalmanBoxTracker.count

        self.time_since_update = 0
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

        # Detection confidence associated with this track
        self.confidence = float(np.clip(confidence, 0.0, 1.0))

        # Keep the most recent detection confidence
        self.last_detection_confidence = self.confidence

    def update(self, bbox, confidence=1.0):

        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1

        measurement = bbox_to_measurement(bbox)
        self.kf.update(measurement)

        self.confidence = float(np.clip(confidence, 0.0, 1.0))
        self.last_detection_confidence = self.confidence

    def predict(self):

        state = self.kf.x.reshape(-1)

        if state[6] + state[2] <= 0:
            self.kf.x[6, 0] = 0

        self.kf.predict()

        self.age += 1

        if self.time_since_update > 0:
            self.hit_streak = 0

        self.time_since_update += 1

        return state_to_bbox(self.kf.x)

    def get_tracklet_confidence(self, beta=0.9, s_init=7):
        """Detection-tracklet confidence component from BoostTrack (DTC)."""
        beta = float(np.clip(beta, 1e-6, 1.0 - 1e-6))
        s_init = max(int(s_init), 1)

        if self.age < s_init:
            exponent = s_init - self.age
        else:
            # time_since_update is 1 immediately after the prediction
            # following a detection update, matching last_update - 1.
            exponent = max(self.time_since_update - 1, 0)

        return float(beta ** exponent)

    def get_state(self):
        return state_to_bbox(self.kf.x)


def calculate_mahalanobis_similarity(
    detections,
    kalman_trackers,
    d_max=13.2767
):
    """BoostTrack Mahalanobis similarity (paper Algorithm 1).

    Computes squared Mahalanobis distance in the Kalman measurement space,
    clips distances at d_max, applies column-wise softmax to d_max - distance,
    and sets distances above d_max to zero similarity.
    """
    num_detections = len(detections)
    num_trackers = len(kalman_trackers)

    if num_detections == 0 or num_trackers == 0:
        return np.zeros((num_detections, num_trackers), dtype=float)

    raw_distances = np.full(
        (num_detections, num_trackers), np.inf, dtype=float
    )

    for d, detection in enumerate(detections):
        measurement = bbox_to_measurement(detection)

        for t, tracker in enumerate(kalman_trackers):
            kf = tracker.kf
            innovation = measurement - (kf.H @ kf.x)
            innovation_covariance = (
                kf.H @ kf.P @ kf.H.T + kf.R
            )

            try:
                solved = np.linalg.solve(
                    innovation_covariance, innovation
                )
            except np.linalg.LinAlgError:
                solved = np.linalg.pinv(
                    innovation_covariance
                ) @ innovation

            distance = float(
                (innovation.T @ solved).reshape(-1)[0]
            )
            raw_distances[d, t] = max(distance, 0.0)

    inadmissible = raw_distances > float(d_max)
    clipped_distances = np.minimum(raw_distances, float(d_max))
    similarity_logits = float(d_max) - clipped_distances

    similarities = np.zeros_like(similarity_logits)

    # Paper Algorithm 1: normalize each tracklet column independently.
    for t in range(num_trackers):
        column = similarity_logits[:, t]
        column = column - np.max(column)
        exp_values = np.exp(column)
        denominator = np.sum(exp_values)

        if denominator > 0 and np.isfinite(denominator):
            similarities[:, t] = exp_values / denominator

    similarities[inadmissible] = 0.0
    return similarities


# ==========================================
# 3. Detection Association
# ==========================================

def associate_detections(
    detections,
    trackers,
    threshold,
    detection_scores=None,
    tracklet_confidences=None,
    lambda_iou=0.5,
    kalman_trackers=None,
    lambda_mhd=0.25,
    mhd_max=13.2767,
    lambda_shape=0.25
):
    """Associate using DTC, Mahalanobis, and shape similarity boosts."""
    num_detections = len(detections)
    num_trackers = len(trackers)

    if num_trackers == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(num_detections),
            np.empty(0, dtype=int)
        )

    if num_detections == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.empty(0, dtype=int),
            np.arange(num_trackers)
        )

    if detection_scores is None:
        detection_scores = np.ones(num_detections, dtype=float)
    if tracklet_confidences is None:
        tracklet_confidences = np.ones(num_trackers, dtype=float)

    detection_scores = np.asarray(detection_scores, dtype=float).reshape(-1)
    tracklet_confidences = np.asarray(
        tracklet_confidences, dtype=float
    ).reshape(-1)

    if len(detection_scores) != num_detections:
        raise ValueError("Detection scores do not match detections.")
    if len(tracklet_confidences) != num_trackers:
        raise ValueError("Tracklet confidences do not match trackers.")

    iou_matrix = np.zeros((num_detections, num_trackers), dtype=float)
    for d, detection in enumerate(detections):
        for t, predicted_box in enumerate(trackers):
            iou_matrix[d, t] = calculate_iou(detection, predicted_box)

    # BoostTrack Eq. (3): only admissible detection-tracklet pairs
    # receive detection confidence multiplied by tracklet confidence.
    admissible = iou_matrix >= threshold
    confidence_matrix = (
        detection_scores[:, None]
        * tracklet_confidences[None, :]
        * admissible.astype(float)
    )

    # BoostTrack Eq. (4): confidence-scaled IoU similarity boost.
    boosted_similarity = (
        iou_matrix
        + float(lambda_iou) * confidence_matrix * iou_matrix
    )

    # BoostTrack Eq. (5) and Appendix A: add column-wise normalized
    # Mahalanobis similarity, using the predicted Kalman distributions.
    if kalman_trackers is not None and float(lambda_mhd) != 0.0:
        if len(kalman_trackers) != num_trackers:
            raise ValueError("Kalman trackers do not match tracker boxes.")

        mahalanobis_similarity = calculate_mahalanobis_similarity(
            detections,
            kalman_trackers,
            d_max=mhd_max
        )
        boosted_similarity += (
            float(lambda_mhd) * mahalanobis_similarity
        )

    # BoostTrack Eq. (6)-(8): shape difference and confidence-scaled
    # shape similarity. The confidence matrix is already zero for
    # inadmissible IoU pairs, as required by the paper.
    if float(lambda_shape) != 0.0:
        detection_widths = np.maximum(
            detections[:, 2] - detections[:, 0], 1e-6
        )
        detection_heights = np.maximum(
            detections[:, 3] - detections[:, 1], 1e-6
        )
        tracker_widths = np.maximum(
            trackers[:, 2] - trackers[:, 0], 1e-6
        )
        tracker_heights = np.maximum(
            trackers[:, 3] - trackers[:, 1], 1e-6
        )

        width_difference = (
            np.abs(detection_widths[:, None] - tracker_widths[None, :])
            / np.maximum(
                detection_widths[:, None], tracker_widths[None, :]
            )
        )
        height_difference = (
            np.abs(detection_heights[:, None] - tracker_heights[None, :])
            / np.maximum(
                detection_heights[:, None], tracker_heights[None, :]
            )
        )

        shape_distance = width_difference + height_difference
        shape_similarity = (
            confidence_matrix * np.exp(-shape_distance)
        )
        boosted_similarity += (
            float(lambda_shape) * shape_similarity
        )

    row_indices, col_indices = linear_sum_assignment(-boosted_similarity)

    matches = []
    matched_detections = set()
    matched_trackers = set()

    for d, t in zip(row_indices, col_indices):
        if admissible[d, t]:
            matches.append([d, t])
            matched_detections.add(d)
            matched_trackers.add(t)

    unmatched_detections = [
        d for d in range(num_detections) if d not in matched_detections
    ]
    unmatched_trackers = [
        t for t in range(num_trackers) if t not in matched_trackers
    ]

    return (
        np.asarray(matches, dtype=int).reshape(-1, 2),
        np.asarray(unmatched_detections, dtype=int),
        np.asarray(unmatched_trackers, dtype=int)
    )


# ==========================================
# 4. SORT Tracker
# ==========================================

class SORT:

    def __init__(
        self,
        max_age=30,
        min_hits=3,
        iou_threshold=0.3,
        beta=0.9,
        s_init=7,
        lambda_iou=0.5,
        lambda_mhd=0.25,
        mhd_max=13.2767,
        lambda_shape=0.25,
        beta_c=0.5,
        detection_threshold=0.4
    ):

        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.beta = beta
        self.s_init = s_init
        self.lambda_iou = lambda_iou
        self.lambda_mhd = lambda_mhd
        self.mhd_max = mhd_max
        self.lambda_shape = lambda_shape
        self.beta_c = float(beta_c)
        self.detection_threshold = float(detection_threshold)

        self.trackers = []
        self.frame_count = 0
        # DLO diagnostics: count detections whose score was raised and those filtered.
        self.dlo_boosted_count = 0
        self.dlo_filtered_count = 0
        self.dlo_kept_count = 0

    def update(self, detections, detection_scores=None):

        self.frame_count += 1

        detections = np.asarray(
            detections, dtype=float
        ).reshape(-1, 4)

        # Keep compatibility with old calls that provide boxes only
        if detection_scores is None:
            detection_scores = np.ones(len(detections), dtype=float)

        detection_scores = np.asarray(
            detection_scores, dtype=float
        ).reshape(-1)

        if len(detection_scores) != len(detections):
            raise ValueError(
                "Number of detection scores must match number of detections."
            )

        detection_scores = np.nan_to_num(
            detection_scores,
            nan=1.0,
            posinf=1.0,
            neginf=0.0
        )

        detection_scores = np.clip(
            detection_scores, 0.0, 1.0
        )

        predicted_boxes = []

        for tracker in self.trackers:
            predicted_boxes.append(tracker.predict())

        predicted_boxes = np.array(
            predicted_boxes, dtype=float
        ).reshape(-1, 4)

        # BoostTrack DLO (Eq. 10): raise detection confidence based on
        # its maximum IoU with any predicted tracklet, then apply the
        # MOT20 detection threshold tau_D = 0.4. The paper uses beta_c=0.5.
        if len(detections) and len(predicted_boxes):
            max_iou_per_detection = np.zeros(len(detections), dtype=float)
            for det_idx, det_box in enumerate(detections):
                max_iou_per_detection[det_idx] = max(
                    calculate_iou(det_box, track_box)
                    for track_box in predicted_boxes
                )
            boosted_scores = np.maximum(
                detection_scores,
                self.beta_c * max_iou_per_detection
            )
            self.dlo_boosted_count += int(
                np.sum(boosted_scores > detection_scores + 1e-12)
            )
            detection_scores = boosted_scores

        # Detections below tau_D are excluded unless DLO raises them
        # to the threshold. Apply the same mask to boxes and scores.
        keep = detection_scores >= self.detection_threshold
        self.dlo_kept_count += int(np.sum(keep))
        self.dlo_filtered_count += int(np.sum(~keep))
        detections = detections[keep]
        detection_scores = detection_scores[keep]

        tracklet_confidences = np.array(
            [
                tracker.get_tracklet_confidence(
                    beta=self.beta,
                    s_init=self.s_init
                )
                for tracker in self.trackers
            ],
            dtype=float
        )

        matches, unmatched_dets, unmatched_trks = (
            associate_detections(
                detections,
                predicted_boxes,
                self.iou_threshold,
                detection_scores=detection_scores,
                tracklet_confidences=tracklet_confidences,
                lambda_iou=self.lambda_iou,
                kalman_trackers=self.trackers,
                lambda_mhd=self.lambda_mhd,
                mhd_max=self.mhd_max,
                lambda_shape=self.lambda_shape
            )
        )

        # Update matched trackers with detection confidence
        for detection_idx, tracker_idx in matches:

            self.trackers[tracker_idx].update(
                detections[detection_idx],
                detection_scores[detection_idx]
            )

        # Create trackers for unmatched detections
        for detection_idx in unmatched_dets:

            new_tracker = KalmanBoxTracker(
                detections[detection_idx],
                detection_scores[detection_idx]
            )

            self.trackers.append(new_tracker)

        # Collect current tracking results
        results = []

        for tracker in self.trackers:

            if (
                tracker.time_since_update < 1
                and (
                    tracker.hit_streak >= self.min_hits
                    or self.frame_count <= self.min_hits
                )
            ):

                box = tracker.get_state()

                results.append([
                    box[0],
                    box[1],
                    box[2],
                    box[3],
                    tracker.id
                ])

        # Remove expired trackers
        self.trackers = [
            tracker
            for tracker in self.trackers
            if tracker.time_since_update <= self.max_age
        ]

        return np.array(
            results, dtype=float
        ).reshape(-1, 5)


# ==========================================
# 5. Run Tracker on MOT20
# ==========================================

def run_sequence(
    sequence,
    max_age,
    min_hits,
    iou_threshold,
    beta,
    s_init,
    lambda_iou,
    lambda_mhd,
    mhd_max,
    lambda_shape,
    beta_c,
    detection_threshold
):

    root = Path(__file__).resolve().parent.parent

    detection_file = (
        root
        / "outputs"
        / "preprocessed"
        / sequence
        / "det_processed.txt"
    )

    if not detection_file.exists():
        raise FileNotFoundError(
            f"Detection file not found: {detection_file}"
        )

    print("Loading detections...")

    df = pd.read_csv(detection_file, header=None)

    if df.shape[1] < 6:
        raise ValueError(
            "Detection file must contain at least 6 columns."
        )

    # MOTChallenge detection confidence is column 7 (index 6).
    # If unavailable, use 1.0 as a fallback.
    if df.shape[1] > 6:
        confidence_column = pd.to_numeric(
            df.iloc[:, 6], errors="coerce"
        ).fillna(1.0)
    else:
        confidence_column = pd.Series(
            np.ones(len(df)), index=df.index
        )

    df = df.sort_values(0)

    tracker = SORT(
        max_age=max_age,
        min_hits=min_hits,
        iou_threshold=iou_threshold,
        beta=beta,
        s_init=s_init,
        lambda_iou=lambda_iou,
        lambda_mhd=lambda_mhd,
        mhd_max=mhd_max,
        lambda_shape=lambda_shape,
        beta_c=beta_c,
        detection_threshold=detection_threshold
    )

    output_rows = []

    total_frames = int(df[0].max())

    frame_groups = {
        int(frame): group
        for frame, group in df.groupby(0)
    }

    print(f"Processing {sequence}...")
    print(f"Total frames: {total_frames}")

    for frame_number in range(1, total_frames + 1):

        frame_data = frame_groups.get(frame_number)

        detections = []
        detection_scores = []

        if frame_data is not None:

            for row in frame_data.itertuples(
                index=False, name=None
            ):

                x = float(row[2])
                y = float(row[3])
                w = float(row[4])
                h = float(row[5])

                confidence = (
                    float(row[6])
                    if len(row) > 6 and pd.notna(row[6])
                    else 1.0
                )

                detections.append([
                    x,
                    y,
                    x + w,
                    y + h
                ])

                detection_scores.append(confidence)

        detections = np.array(
            detections, dtype=float
        ).reshape(-1, 4)

        detection_scores = np.array(
            detection_scores, dtype=float
        )

        tracked_objects = tracker.update(
            detections,
            detection_scores
        )

        for item in tracked_objects:

            x1, y1, x2, y2, track_id = item

            output_rows.append([
                frame_number,
                int(track_id),
                x1,
                y1,
                x2 - x1,
                y2 - y1,
                1,
                -1,
                -1,
                -1
            ])

        if frame_number % 50 == 0:
            print(
                f"Processed frame {frame_number}/{total_frames}"
            )

    # Save results
    output_dir = root / "results" / "SORT"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{sequence}.txt"

    columns = [
        "frame",
        "id",
        "x",
        "y",
        "w",
        "h",
        "confidence",
        "class",
        "visibility",
        "extra"
    ]

    result_df = pd.DataFrame(
        output_rows,
        columns=columns
    )

    result_df.to_csv(
        output_file,
        header=False,
        index=False,
        float_format="%.3f"
    )

    print("\n========== DLO DIAGNOSTICS ==========")
    print(f"Detections boosted (score increased): {tracker.dlo_boosted_count}")
    print(f"Detections kept after threshold: {tracker.dlo_kept_count}")
    print(f"Detections filtered (< {tracker.detection_threshold}): {tracker.dlo_filtered_count}")

    print("\n========== SORT RESULTS ==========")
    print("Sequence:", sequence)
    print("Frames processed:", total_frames)
    print("Total tracked detections:", len(result_df))
    print("Unique Track IDs:", result_df["id"].nunique())
    print("Output file:", output_file)


# ==========================================
# 6. Main
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="SORT Baseline with Detection Confidence Support"
    )

    parser.add_argument(
        "--sequence",
        type=str,
        default="MOT20-01"
    )

    parser.add_argument(
        "--max-age",
        type=int,
        default=30
    )

    parser.add_argument(
        "--min-hits",
        type=int,
        default=3
    )

    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.3
    )

    parser.add_argument(
        "--beta",
        type=float,
        default=0.9,
        help="BoostTrack DTC confidence decay (paper default: 0.9)"
    )

    parser.add_argument(
        "--s-init",
        type=int,
        default=7,
        help="BoostTrack initial tracklet period (paper setting: 7)"
    )

    parser.add_argument(
        "--lambda-iou",
        type=float,
        default=0.5,
        help="Weight for DTC-scaled IoU similarity boost"
    )

    parser.add_argument(
        "--lambda-mhd",
        type=float,
        default=0.25,
        help="Weight for BoostTrack Mahalanobis similarity boost"
    )

    parser.add_argument(
        "--mhd-max",
        type=float,
        default=13.2767,
        help="Mahalanobis squared-distance limit (paper: 13.2767)"
    )

    parser.add_argument(
        "--lambda-shape",
        type=float,
        default=0.25,
        help="Weight for BoostTrack confidence-scaled shape similarity"
    )

    parser.add_argument(
        "--beta-c",
        type=float,
        default=0.5,
        help="DLO confidence boost coefficient for MOT20 (paper: 0.5)"
    )

    parser.add_argument(
        "--detection-threshold",
        type=float,
        default=0.4,
        help="Detection confidence threshold tau_D for MOT20 (paper: 0.4)"
    )

    args = parser.parse_args()

    run_sequence(
        sequence=args.sequence,
        max_age=args.max_age,
        min_hits=args.min_hits,
        iou_threshold=args.iou_threshold,
        beta=args.beta,
        s_init=args.s_init,
        lambda_iou=args.lambda_iou,
        lambda_mhd=args.lambda_mhd,
        mhd_max=args.mhd_max,
        lambda_shape=args.lambda_shape,
        beta_c=args.beta_c,
        detection_threshold=args.detection_threshold
    )
