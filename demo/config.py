from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
PROJECT_DIR = DEMO_DIR.parent

RESULTS_DIR = (
    PROJECT_DIR
    / "results/trackers/MOT20-test/"
    / "MOT20_Test_CMC_GBI_post_gbi/data"
)

VIDEOS_DIR = (
    PROJECT_DIR
    / "results/trackers/MOT20-test/"
    / "MOT20_Test_CMC_GBI_post_gbi/videos"
)

H264_VIDEOS_DIR = VIDEOS_DIR / "h264"

SEQUENCES = {
    "MOT20-04": 2080,
    "MOT20-06": 1008,
    "MOT20-07": 585,
    "MOT20-08": 806,
}
