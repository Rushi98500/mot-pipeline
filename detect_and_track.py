import cv2
import numpy as np
from collections import defaultdict
from pathlib import Path
from ultralytics import YOLO

# Config
INPUT_VIDEO = "input_video.mp4"
OUTPUT_VIDEO = "output/annotated_output.mp4"
OUTPUT_COUNTS = "output/count_over_time.npy"
FRAME_SKIP = 1
MAX_AGE = 30
TRAIL_LEN = 30
CONF_THRESHOLD = 0.40
IOU_THRESHOLD = 0.45
TARGET_CLASS = 0  # person
TRACKER = "bytetrack.yaml"

# Pre-generate a color palette once at startup
COLOR_PALETTE = [
    tuple(int(x) for x in c)
    for c in np.random.default_rng(42).integers(50, 230, (200, 3))
]


def get_track_color(track_id: int) -> tuple:
    return COLOR_PALETTE[track_id % len(COLOR_PALETTE)]


def draw_fading_trail(frame, trail, color, trail_len: int):
    """Draw a fading polyline trail with increasing thickness and opacity."""
    if len(trail) < 2:
        return
    
    for i in range(len(trail) - 1):
        # Calculate progress (0 to 1)
        progress = i / len(trail)
        
        # Increasing thickness (1 to 4)
        thickness = int(1 + progress * 3)
        
        # Increasing opacity (50 to 255)
        alpha = int(50 + progress * 205)
        
        pt1 = tuple(map(int, trail[i]))
        pt2 = tuple(map(int, trail[i + 1]))
        
        # Create overlay for alpha blending
        overlay = frame.copy()
        cv2.line(overlay, pt1, pt2, color, thickness)
        cv2.addWeighted(overlay, alpha / 255.0, frame, 1 - alpha / 255.0, 0, frame)


def main():
    # Initialize paths
    input_path = Path(INPUT_VIDEO)
    output_path = Path(OUTPUT_VIDEO)
    counts_path = Path(OUTPUT_COUNTS)
    
    if not input_path.exists():
        print(f"Error: Input video {INPUT_VIDEO} not found.")
        return
    
    # Create output directory if it doesn't exist
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Initialize YOLO model
    print("Loading YOLOv8m model...")
    model = YOLO("yolov8m.pt")
    
    # Initialize video capture
    cap = cv2.VideoCapture(str(input_path))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    # Initialize tracking data structures
    trails = defaultdict(list)
    count_over_time = []
    
    frame_count = 0
    processed_frames = 0
    
    print(f"Processing video: {width}x{height} @ {fps} FPS, {total_frames} total frames")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Skip frames if configured
        if frame_count % FRAME_SKIP != 0:
            frame_count += 1
            continue
        
        # Run tracking
        results = model.track(
            frame,
            persist=True,
            tracker=TRACKER,
            classes=[TARGET_CLASS],
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            verbose=False
        )
        
        active_tracks = set()
        
        if results[0].boxes is not None:
            boxes = results[0].boxes
            
            if boxes.id is not None:
                for i, box in enumerate(boxes):
                    track_id = int(boxes.id[i].item())
                    conf = float(boxes.conf[i].item())
                    
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    
                    # Calculate center point
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    
                    # Update trail
                    trails[track_id].append((cx, cy))
                    if len(trails[track_id]) > TRAIL_LEN:
                        trails[track_id].pop(0)
                    
                    # Get track color
                    color = get_track_color(track_id)
                    
                    # Draw fading trail
                    draw_fading_trail(frame, trails[track_id], color, TRAIL_LEN)
                    
                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Draw ID label with background
                    label_text = f"ID:{track_id}  {conf:.2f}"
                    (label_w, label_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    
                    # Draw filled background rectangle
                    cv2.rectangle(frame, (x1, y1 - label_h - 10), (x1 + label_w + 10, y1), color, -1)
                    
                    # Draw label text
                    cv2.putText(frame, label_text, (x1 + 5, y1 - 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    active_tracks.add(track_id)
        
        # Overlay frame counter and active track count
        info_text = f"Frame: {frame_count} | Active Tracks: {len(active_tracks)}"
        cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Write frame to output
        out.write(frame)
        
        # Record count over time
        count_over_time.append(len(active_tracks))
        
        processed_frames += 1
        frame_count += 1
        
        # Print progress every 100 frames
        if processed_frames % 100 == 0:
            print(f"Processed {processed_frames}/{total_frames} frames ({processed_frames/total_frames*100:.1f}%)")
    
    # Cleanup
    cap.release()
    out.release()
    
    # Save count_over_time
    np.save(counts_path, np.array(count_over_time))
    
    # Save trails for annotation
    trails_path = Path("output/trails.npy")
    np.save(trails_path, dict(trails))
    
    print(f"\nProcessing complete!")
    print(f"Output video saved to {output_path}")
    print(f"Count data saved to {counts_path}")
    print(f"Trails data saved to {trails_path}")
    print(f"Total unique track IDs: {len(trails)}")


if __name__ == "__main__":
    main()
