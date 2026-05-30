# Final assembly pipeline — built in Lecture 21
# Runs all modules in sequence on a video or image folder
# Usage: python pipeline.py --input data/raw/sample_video.mp4

import argparse

def main():
    parser = argparse.ArgumentParser(description="Self-Driving Car Perception Pipeline")
    parser.add_argument("--input", required=True, help="Path to video file or image folder")
    parser.add_argument("--output", default="outputs/annotated_frames", help="Output directory")
    args = parser.parse_args()

    print(f"Pipeline placeholder — modules will be imported here as they are built (Lectures 3-21).")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")

if __name__ == "__main__":
    main()
