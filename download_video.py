import sys
import yt_dlp
from pathlib import Path


def download_video(url: str, output_path: str = "input_video.mp4"):
    """Download a video from YouTube using yt-dlp.
    
    Args:
        url: YouTube video URL
        output_path: Output filename for the downloaded video
    """
    ydl_opts = {
        'format': 'bestvideo[height<=720]+bestaudio/best[height<=720]',
        'outtmpl': output_path,
        'merge_output_format': 'mp4',
    }
    
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        print(f"Video downloaded successfully to {output_path}")
    except Exception as e:
        print(f"Error downloading video: {e}")
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python download_video.py <YOUTUBE_URL>")
        sys.exit(1)
    
    youtube_url = sys.argv[1]
    download_video(youtube_url)
