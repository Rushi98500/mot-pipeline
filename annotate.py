import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path


def render_heatmap(trails, frame_shape, out_path):
    """Render a heatmap from trail center points.
    
    Args:
        trails: Dictionary mapping track_id to list of (cx, cy) center points
        frame_shape: Tuple of (height, width) for the output heatmap
        out_path: Path to save the heatmap PNG
    """
    height, width = frame_shape[:2]
    
    # Create float32 canvas
    canvas = np.zeros((height, width), dtype=np.float32)
    
    # Accumulate all trail center points
    for track_id, points in trails.items():
        for cx, cy in points:
            if 0 <= cx < width and 0 <= cy < height:
                canvas[cy, cx] += 1
    
    # Apply GaussianBlur
    blurred = cv2.GaussianBlur(canvas, (51, 51), 0)
    
    # Normalize to 0-255
    if blurred.max() > 0:
        normalized = (blurred / blurred.max() * 255).astype(np.uint8)
    else:
        normalized = blurred.astype(np.uint8)
    
    # Apply COLORMAP_JET
    heatmap = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
    
    # Save as PNG
    cv2.imwrite(str(out_path), heatmap)
    print(f"Heatmap saved to {out_path}")


def render_count_plot(counts, fps, out_path):
    """Render a plot of active track count vs time.
    
    Args:
        counts: List of active track counts per frame
        fps: Frames per second of the video
        out_path: Path to save the plot PNG
    """
    # Convert frame indices to time in seconds
    time_seconds = np.arange(len(counts)) / fps
    
    # Create plot
    plt.figure(figsize=(12, 6))
    plt.plot(time_seconds, counts, linewidth=2, color='blue')
    plt.fill_between(time_seconds, counts, alpha=0.15, color='blue')
    
    plt.xlabel('Time (seconds)', fontsize=12)
    plt.ylabel('Active Track Count', fontsize=12)
    plt.title('Active Track Count Over Time', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save as PNG at 150 dpi
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Count plot saved to {out_path}")


if __name__ == "__main__":
    # Load trails and counts from output/
    output_dir = Path("output")
    
    trails_path = output_dir / "trails.npy"
    counts_path = output_dir / "count_over_time.npy"
    
    if not trails_path.exists():
        print(f"Error: {trails_path} not found. Run detect_and_track.py first.")
        exit(1)
    
    if not counts_path.exists():
        print(f"Error: {counts_path} not found. Run detect_and_track.py first.")
        exit(1)
    
    # Load data
    trails = np.load(trails_path, allow_pickle=True).item()
    counts = np.load(counts_path)
    
    # Get frame shape from the first video in output directory
    # For now, use a default shape - this should be adjusted based on actual video
    frame_shape = (720, 1280)  # Default 720p
    
    # Render heatmap
    heatmap_path = output_dir / "heatmap.png"
    render_heatmap(trails, frame_shape, heatmap_path)
    
    # Render count plot (assuming 30 FPS)
    fps = 30
    count_plot_path = output_dir / "count_plot.png"
    render_count_plot(counts, fps, count_plot_path)
    
    print("\nAnnotation complete!")
