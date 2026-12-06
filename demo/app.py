
import sys
from pathlib import Path

import streamlit as st
import pandas as pd


# =====================================
# PROJECT CONFIGURATION
# =====================================

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from config import (
    RESULTS_DIR,
    VIDEOS_DIR,
    H264_VIDEOS_DIR,
    SEQUENCES,
)


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="BoostTrack | MOT Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================
# CUSTOM CSS
# =====================================

st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
    }

    .main-title {
        font-size: 38px;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 0;
    }

    .subtitle {
        color: #9ca3af;
        font-size: 15px;
        margin-top: 5px;
    }

    .section-title {
        font-size: 22px;
        font-weight: 700;
        color: #ffffff;
        margin-top: 20px;
    }

    div[data-testid="stMetric"] {
        background: #1b2330;
        border: 1px solid #303b4b;
        padding: 18px;
        border-radius: 12px;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# =====================================
# VIDEO PATH HELPER
# =====================================

def get_video_path(sequence):

    h264_video = (
        H264_VIDEOS_DIR
        / f"{sequence}_tracking.mp4"
    )

    original_video = (
        VIDEOS_DIR
        / f"{sequence}_tracking.mp4"
    )

    if h264_video.exists():
        return h264_video

    if original_video.exists():
        return original_video

    return None


# =====================================
# LOAD TRACKING STATISTICS
# =====================================

@st.cache_data
def load_sequence_statistics(result_file):

    df = pd.read_csv(
        result_file,
        header=None,
        names=[
            "frame",
            "track_id",
            "x",
            "y",
            "width",
            "height",
            "confidence",
            "class",
            "visibility",
            "unused"
        ]
    )

    return {
        "detections": len(df),
        "unique_ids": int(df["track_id"].nunique()),
        "frames": int(df["frame"].nunique()),
        "first_frame": int(df["frame"].min()),
        "last_frame": int(df["frame"].max()),
    }


# =====================================
# LOAD TRACKING TABLE
# =====================================

@st.cache_data
def load_tracking_table(result_file):

    return pd.read_csv(
        result_file,
        header=None,
        names=[
            "Frame",
            "Track ID",
            "X",
            "Y",
            "Width",
            "Height",
            "Confidence",
            "Class",
            "Visibility",
            "Unused"
        ]
    )


# =====================================
# HEADER
# =====================================

st.markdown(
    '<div class="main-title">🎯 BoostTrack Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Multi-Object Tracking System | MOT20 Test Dataset'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Tracking Results",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Tracking Configuration")

st.sidebar.success("BoostTrack + CMC + GBI")

st.sidebar.markdown("""
**Dataset:** MOT20 Test

**ReID:** Disabled

**CMC:** Enabled

**Post-processing:** Linear Interpolation + GBI
""")


# =====================================
# DASHBOARD PAGE
# =====================================

if page == "Dashboard":

    st.markdown(
        '<div class="section-title">Dataset Overview</div>',
        unsafe_allow_html=True
    )

    total_frames = sum(SEQUENCES.values())

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Sequences",
        len(SEQUENCES)
    )

    col2.metric(
        "Total Frames",
        f"{total_frames:,}"
    )

    col3.metric(
        "Tracking Method",
        "BoostTrack"
    )

    col4.metric(
        "Post-processing",
        "GBI"
    )

    st.divider()

    st.markdown("### MOT20 Test Sequences")

    columns = st.columns(4)

    for index, (sequence, frames) in enumerate(
        SEQUENCES.items()
    ):

        with columns[index]:

            result_file = (
                RESULTS_DIR / f"{sequence}.txt"
            )

            video_file = get_video_path(sequence)

            if result_file.exists() and video_file:
                st.metric(
                    sequence,
                    f"{frames:,} Frames"
                )
                st.success("Completed")
            else:
                st.metric(
                    sequence,
                    f"{frames:,} Frames"
                )
                st.error("Missing files")

    st.divider()

    st.markdown("### System Information")

    st.write("**Tracking Algorithm:** BoostTrack")
    st.write("**Dataset:** MOT20 Test")
    st.write("**Camera Motion Compensation:** Enabled")
    st.write("**Re-identification:** Disabled")
    st.write("**Post-processing:** Linear Interpolation + GBI")


# =====================================
# TRACKING RESULTS PAGE
# =====================================

elif page == "Tracking Results":

    st.markdown("## Tracking Results")

    selected_sequence = st.selectbox(
        "Select MOT20 Sequence",
        list(SEQUENCES.keys())
    )

    result_file = (
        RESULTS_DIR / f"{selected_sequence}.txt"
    )

    video_file = get_video_path(selected_sequence)

    if not result_file.exists():

        st.error(
            f"Tracking result not found: {result_file}"
        )

    elif video_file is None:

        st.error(
            f"Tracking video not found for {selected_sequence}."
        )

    else:

        stats = load_sequence_statistics(
            str(result_file)
        )

        st.success(
            f"{selected_sequence} tracking results are available."
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Frames in Video",
            f"{SEQUENCES[selected_sequence]:,}"
        )

        col2.metric(
            "Tracked IDs",
            f"{stats['unique_ids']:,}"
        )

        col3.metric(
            "Total Detections",
            f"{stats['detections']:,}"
        )

        col4.metric(
            "Frames with Results",
            f"{stats['frames']:,}"
        )

        st.divider()

        st.markdown("### Tracking Video")

        if video_file.parent == H264_VIDEOS_DIR:

            st.success(
                "H.264 browser-compatible video detected."
            )

        else:

            st.warning(
                "Original video is being used because "
                "the H.264 version is unavailable."
            )

        # Read video bytes directly
        try:

            video_bytes = video_file.read_bytes()

            st.video(
                video_bytes,
                format="video/mp4"
            )

            st.caption(
                f"Video: {selected_sequence} | "
                f"Size: {video_file.stat().st_size / (1024 * 1024):.2f} MB"
            )

        except OSError as error:

            st.error(
                f"Unable to read video file: {error}"
            )

        st.caption(
            f"Frame range in results: "
            f"{stats['first_frame']} - "
            f"{stats['last_frame']}"
        )

        st.divider()

        st.markdown("### Tracking Result Preview")

        preview_df = load_tracking_table(
            str(result_file)
        )

        st.dataframe(
            preview_df.head(100),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            label="Download Tracking Results CSV",
            data=preview_df.to_csv(index=False),
            file_name=(
                f"{selected_sequence}_tracking.csv"
            ),
            mime="text/csv"
        )


# =====================================
# ABOUT PROJECT PAGE
# =====================================

elif page == "About Project":

    st.markdown("## About BoostTrack")

    st.write("""
    BoostTrack is a multi-object tracking system designed
    to detect and maintain consistent identities of objects
    across video frames.
    """)

    st.markdown("### Project Configuration")

    st.write("- Dataset: MOT20 Test")
    st.write("- Tracker: BoostTrack")
    st.write("- Camera Motion Compensation: CMC")
    st.write("- Re-identification: Disabled")
    st.write("- Linear Interpolation: Enabled")
    st.write("- Gradient Boosting Interpolation: Enabled")

    st.markdown("### Dataset Sequences")

    for sequence, frames in SEQUENCES.items():

        st.write(
            f"- {sequence}: {frames:,} frames"
        )

    st.info(
        "This dashboard currently displays the completed "
        "MOT20 Test tracking results."
    )


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "BoostTrack | Multi-Object Tracking Dashboard | MOT20"
)
