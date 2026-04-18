# Multi-Object Detection and Persistent ID Tracking

> **Assignment:** Multi-Object Detection and Persistent ID Tracking in Public Sports/Event Footage
> **Stack:** YOLOv8m + ByteTrack (Ultralytics 8.4) | Python 3.9 | OpenCV 4.13

---

## Video Source

| Field | Details |
|-------|---------|
| **Title** | RC Car at a Bike Showroom — It Hit a Real Car |
| **URL** | https://youtube.com/shorts/jmLT5cifKsg |
| **Platform** | YouTube Shorts |
| **Resolution** | 720 x 1280 px (9:16 portrait) |
| **FPS** | 30 |
| **Total Frames** | 2,999 |
| **Duration** | ~100 seconds |
| **Unique IDs Assigned** | 81 |

> This video was selected as a publicly available multi-subject footage containing people at varying scales, dramatic indoor/outdoor lighting transitions, fisheye lens distortion, and rapid camera motion — providing a challenging real-world tracking scenario.

---

## Project Structure
mot-pipeline/
├── download_video.py       # YouTube video downloader (yt-dlp wrapper)
├── detect_and_track.py     # Main pipeline: detection + tracking + annotation
├── annotate.py             # Heatmap and count plot generation
├── analytics.py            # Summary metrics (max tracks, avg tracks, unique IDs)
├── requirements.txt        # Python dependencies
├── README.md               # This file
└── output/
├── annotated_output.mp4    # [Download annotated output video (Google Drive)](https://drive.google.com/file/d/1lDOe5rtTWr6-06WXmNRiDjROYL5uWJ-7/view?usp=sharing)
├── count_over_time.npy     # Active track count per frame
├── trails.npy              # Trail points per track ID
├── heatmap.png             # Spatial movement heatmap
└── count_plot.png          # Active tracks over time plot

---

## Setup

### 1. Prerequisites

- Python 3.9 or higher
- pip
- Git

### 2. Clone the Repository

```bash
git clone https://github.com/<your-username>/mot-pipeline
cd mot-pipeline
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note for macOS users:** If you see a `yt-dlp: command not found` error after install, add Python's bin to PATH:
> ```bash
> echo 'export PATH="/Users/$USER/Library/Python/3.9/bin:$PATH"' >> ~/.zshrc
> source ~/.zshrc
> ```

---

## How to Run

### Step 1 — Download the Video

Download a public YouTube video (best quality ≤720p):

```bash
python download_video.py https://youtube.com/shorts/jmLT5cifKsg
```

This saves the video as `input_video.mp4` in the project root.

> **If download fails** (YouTube Shorts can block automated downloads):
> 1. Download manually from [vidssave.com](https://vidssave.com) or any YouTube downloader
> 2. Rename the file to `input_video.mp4` 
> 3. Place it in the `mot-pipeline/` folder
> 4. Skip to Step 2

---

### Step 2 — Run Detection and Tracking

```bash
python detect_and_track.py
```

What this does:
- Loads YOLOv8m (auto-downloads ~50MB weights on first run)
- Reads `input_video.mp4` frame by frame
- Detects all persons (COCO class 0) with confidence ≥ 0.40
- Assigns persistent unique IDs using ByteTrack
- Draws colored bounding boxes, ID labels, and fading trajectory trails
- Writes annotated frames to `output/annotated_output.mp4` 
- Saves `output/count_over_time.npy` and `output/trails.npy` 

Expected output:
Loading YOLOv8m model...
Processing video: 720x1280 @ 30 FPS, 2999 total frames
Processed 100/2999 frames (3.3%)
Processed 200/2999 frames (6.7%)
...
Processing complete!
Output video saved to output/annotated_output.mp4
Total unique track IDs: 81

Estimated runtime:
- CPU (Apple M-series): ~15–20 minutes for 2999 frames
- CPU (Intel/AMD): ~25–40 minutes
- GPU (CUDA): ~2–3 minutes

---

### Step 3 — Generate Analytics

```bash
python annotate.py
```

Generates:
- `output/heatmap.png` — Spatial density map of all tracked subject positions
- `output/count_plot.png` — Line chart of active track count over time

```bash
python analytics.py
```

Prints summary metrics to console:
=== Tracking Summary ===
Total unique IDs  : 81
Max active tracks : 4
Avg active tracks : 1.8

---

### Step 4 — View Results

```bash
# Open annotated video
open output/annotated_output.mp4

# Open analytics images
open output/heatmap.png
open output/count_plot.png
```

---

## Output Demo

### Annotated Output Video
[![Watch the annotated output](https://img.shields.io/badge/Google%20Drive-Watch%20Annotated%20Video-blue?logo=googledrive)](https://drive.google.com/file/d/1lDOe5rtTWr6-06WXmNRiDjROYL5uWJ-7/view?usp=sharing)

> Click the badge above to watch the full annotated output video with bounding boxes, persistent IDs, and trajectory trails.

- **Total frames:** 2,999
- **Duration:** ~100 seconds
- **Unique IDs assigned:** 81
- **Tracker:** ByteTrack + YOLOv8m

---

## Configuration

All tunable parameters are at the top of `detect_and_track.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `VIDEO_IN` | `input_video.mp4` | Input video path |
| `VIDEO_OUT` | `output/annotated_output.mp4` | Output video path |
| `MODEL` | `yolov8m.pt` | YOLO model variant (n/s/m/l/x) |
| `CONF` | `0.40` | Detection confidence threshold |
| `IOU_NMS` | `0.45` | NMS IoU threshold |
| `FRAME_SKIP` | `1` | Process every N-th frame (1 = all frames) |
| `TRAIL_LEN` | `30` | Max trajectory trail length in frames |
| `MAX_AGE` | `30` | Frames a lost track survives before removal |

To use a faster/lighter model, change:
```python
MODEL = "yolov8n.pt"   # fastest, less accurate
MODEL = "yolov8m.pt"   # recommended (default)
MODEL = "yolov8x.pt"   # most accurate, slowest
```

---

## How It Works
Input Video
│
▼
Frame Extraction (OpenCV VideoCapture)
│
▼
YOLOv8m Detection
└─ Detects persons (class 0), conf ≥ 0.40
│
▼
ByteTrack Multi-Object Tracking
├─ Stage 1: High-conf detections (≥0.5) matched to tracks via IoU
├─ Stage 2: Low-conf detections (0.1–0.5) rescue lost tracks
└─ Kalman filter predicts next bounding box position per track
│
▼
Track State Management
└─ Active / Lost / Removed — max_age = 30 frames
│
▼
Frame Annotation
├─ Colored bounding box per ID
├─ ID label with confidence score
└─ Fading trajectory trail (last 30 positions)
│
▼
Output Video + Analytics

---

## Assumptions

- Input videos are ≤720p for reasonable CPU performance
- Only persons (COCO class 0) are tracked — vehicles and other objects are ignored
- `persist=True` in Ultralytics keeps Kalman filter state between frames (critical for ID stability)
- Track IDs increment globally and are never reused within a session
- A subject re-entering after more than 30 frames will receive a new ID (expected behavior)

---

## Limitations

- **ID switching on occlusion:** Heavy overlap between subjects (3+) can cause ID swaps
- **No ReID module:** Subjects who leave and re-enter after >1 second receive new IDs
- **Fisheye distortion:** Wide-angle lens warps bounding boxes near frame edges, reducing IoU accuracy
- **Single class:** Only persons tracked; add `classes=[0, 2, 3]` to also detect cars and motorcycles
- **Camera motion:** Rapid camera panning reduces IoU between predicted and actual positions

---

## Possible Improvements

- **BoT-SORT tracker:** Adds Camera Motion Compensation (CMC) via ECC alignment — better for panning cameras
- **Appearance ReID (OSNet):** Enables re-identification of subjects after long occlusion gaps
- **Fisheye undistortion:** OpenCV camera calibration preprocessing improves bounding box geometry
- **Multi-class tracking:** Add car/motorcycle classes for complete scene coverage

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `ultralytics` | ≥8.0.0 | YOLOv8 model + ByteTrack integration |
| `opencv-python` | ≥4.8.0 | Video I/O and frame annotation |
| `numpy` | ≥1.24.0 | Numerical operations and data storage |
| `yt-dlp` | latest | YouTube video downloading |
| `matplotlib` | latest | Analytics plot generation |
| `scipy` | latest | Scientific computing utilities |

---

## License

This project uses open-source libraries. See respective licenses for YOLOv8 (AGPL-3.0), ByteTrack, and OpenCV.
