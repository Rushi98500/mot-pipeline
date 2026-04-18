import numpy as np
from pathlib import Path


def compute_metrics(count_over_time):
    """Compute metrics from count_over_time data.
    
    Args:
        count_over_time: List or array of active track counts per frame
    
    Returns:
        Dictionary with metrics: max_tracks, avg_tracks, total_unique_ids
    """
    counts = np.array(count_over_time)
    
    metrics = {
        'max_tracks': int(np.max(counts)) if len(counts) > 0 else 0,
        'avg_tracks': float(np.mean(counts)) if len(counts) > 0 else 0.0,
        'total_unique_ids': len(count_over_time) if isinstance(count_over_time, dict) else None
    }
    
    return metrics


def print_summary(metrics):
    """Pretty-print metrics summary to console.
    
    Args:
        metrics: Dictionary with metrics from compute_metrics()
    """
    print("\n" + "="*50)
    print("TRACKING ANALYTICS SUMMARY")
    print("="*50)
    print(f"Maximum concurrent tracks: {metrics['max_tracks']}")
    print(f"Average concurrent tracks: {metrics['avg_tracks']:.2f}")
    
    if metrics['total_unique_ids'] is not None:
        print(f"Total unique track IDs: {metrics['total_unique_ids']}")
    else:
        print("Total unique track IDs: N/A (load trails data)")
    
    print("="*50 + "\n")


if __name__ == "__main__":
    # Load count_over_time from output/
    output_dir = Path("output")
    counts_path = output_dir / "count_over_time.npy"
    
    if not counts_path.exists():
        print(f"Error: {counts_path} not found. Run detect_and_track.py first.")
        exit(1)
    
    counts = np.load(counts_path)
    
    # Also try to load trails for unique ID count
    trails_path = output_dir / "trails.npy"
    if trails_path.exists():
        trails = np.load(trails_path, allow_pickle=True).item()
        count_data = {'counts': counts, 'trails': trails}
        metrics = compute_metrics(count_data)
    else:
        metrics = compute_metrics(counts)
    
    print_summary(metrics)
