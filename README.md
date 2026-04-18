# Multi-Object Detection and Persistent ID Tracking Pipeline

A complete pipeline for detecting and tracking multiple objects in sports/event footage using YOLOv8 and ByteTrack.

## Features

- **Object Detection**: YOLOv8m model for accurate person detection
- **Multi-Object Tracking**: ByteTrack algorithm for persistent ID tracking
- **Visual Annotations**: Colored bounding boxes, ID labels, and fading trails
- **Analytics**: Heatmaps, count plots, and tracking metrics
- **Easy Video Download**: Built-in YouTube video downloader

## Setup

```bash
# Clone the repository
git clone <repository-url>
cd mot-pipeline

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Step 1: Download a Video

Download a video from YouTube (best quality ≤720p):

```bash
python download_video.py <YOUTUBE_URL>
```

This will save the video as `input_video.mp4` in the project directory.

### Step 2: Run Detection and Tracking

Process the video with YOLOv8m and ByteTrack:

```bash
python detect_and_track.py
```

This will:
- Detect and track persons (class 0) in the video
- Generate `output/annotated_output.mp4` with visual annotations
- Save tracking data to `output/count_over_time.npy` and `output/trails.npy`

### Step 3: Generate Analytics

Create visualizations and compute metrics:

```bash
python annotate.py
python analytics.py
```

This will generate:
- `output/heatmap.png` - Spatial distribution heatmap
- `output/count_plot.png` - Active track count over time
- Console output with tracking metrics

## Dependencies

- `ultralytics>=8.0.0` - YOLOv8 model and tracking
- `opencv-python>=4.8.0` - Video processing and visualization
- `numpy>=1.24.0` - Numerical operations
- `yt-dlp` - YouTube video download
- `matplotlib` - Plotting and visualization
- `scipy` - Scientific computing utilities

## Assumptions

- **Input Resolution**: Videos are processed at their native resolution (recommended ≤720p for performance)
- **Detection Class**: Only detects class 0 (person) as specified in COCO dataset
- **Persistent Tracking**: Uses `persist=True` to maintain Kalman filter state across frames
- **Frame Processing**: Processes every frame by default (configurable via `FRAME_SKIP`)

## Limitations

- **ID Switching**: May experience ID switches during heavy occlusion or long-term disappearances
- **No ReID Module**: Does not include appearance-based re-identification for re-acquiring lost tracks
- **Single Class**: Currently configured to detect only persons (class 0)
- **Memory Usage**: Trail storage grows with video length and number of objects
- **Processing Speed**: Real-time performance depends on hardware and video resolution

## Model and Tracker Choices

### YOLOv8m
- **Balance**: Medium model offers good trade-off between speed and accuracy
- **Pre-trained**: Comes with COCO weights, no additional training required
- **Tracking Support**: Built-in tracking integration with Ultralytics

### ByteTrack
- **High Accuracy**: State-of-the-art performance on MOT benchmarks
- **Kalman Filter**: Uses motion prediction for robust tracking
- **Simple Integration**: Works seamlessly with YOLO detections
- **Occlusion Handling**: Better performance in crowded scenes compared to simple IoU trackers

## Configuration

Edit the config constants at the top of `detect_and_track.py`:

```python
FRAME_SKIP = 1      # Process every N frames
MAX_AGE = 30        # Maximum age for lost tracks
TRAIL_LEN = 30      # Maximum trail length
CONF_THRESHOLD = 0.40  # Detection confidence threshold
IOU_THRESHOLD = 0.45   # IoU threshold for NMS
```

## Output Files

- `input_video.mp4` - Downloaded video
- `output/annotated_output.mp4` - Video with bounding boxes, IDs, and trails
- `output/count_over_time.npy` - Active track count per frame
- `output/trails.npy` - Trail points for each track ID
- `output/heatmap.png` - Spatial distribution visualization
- `output/count_plot.png` - Temporal tracking analysis

## License

This project uses open-source libraries. Please refer to respective licenses for YOLOv8, ByteTrack, and other dependencies.
