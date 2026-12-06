# BoostTrack Demo

Interactive Multi-Object Tracking Dashboard.

## Features
- MOT20 Test dataset overview
- Tracking results visualization
- H.264 video playback
- Tracking statistics
- Dataset upload interface (planned)
- Start Tracking integration (planned)

## Run
From the official_BoostTrack directory:

conda activate boosttrack
streamlit run demo/app.py

## Dataset
Current results are generated using MOT20 Test.

## Tracking Configuration
- BoostTrack
- Camera Motion Compensation (CMC)
- ReID Disabled
- Linear Interpolation
- Gradient Boosting Interpolation (GBI)
