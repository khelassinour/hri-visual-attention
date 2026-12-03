import argparse
import csv
import math
import pathlib
import time
import cv2
import torch
from l2cs import Pipeline

def process_videos(input_path: pathlib.Path, output_csv: pathlib.Path, weights_path: pathlib.Path):
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    video_files = sorted([p for p in input_path.iterdir() if p.suffix.lower() in {".mp4", ".mov"}]) if input_path.is_dir() else [input_path]
    if not video_files:
        raise FileNotFoundError(f"No .mp4 files found in {input_path}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running L2CS-Net on: {device}")

    gaze_pipeline = Pipeline(
        weights=weights_path,
        arch="ResNet50",
        device=device
    )

    all_rows = []
    total_frames = 0
    total_detected = 0
    total_time_sec = 0.0

    for video_path in video_files:
        video_id = video_path.stem
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Warning: could not open {video_path}, skipping.")
            continue

        frame_id = 0
        detected_in_clip = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t0 = time.perf_counter()
            yaw_str = ""
            pitch_str = ""
            status = "no_face"

            try:
                results = gaze_pipeline.step(frame)
                if len(results.yaw) > 0:
                    if len(results.bboxes) > 1:
                        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in results.bboxes]
                        idx = int(areas.index(max(areas)))
                    else:
                        idx = 0

                    # Aligned convention: +yaw_deg = image-right, +pitch_deg = upward
                    yaw_deg = -math.degrees(results.yaw[idx])
                    pitch_deg = math.degrees(results.pitch[idx])

                    yaw_str = f"{yaw_deg:.4f}"
                    pitch_str = f"{pitch_deg:.4f}"
                    status = "ok"
                    detected_in_clip += 1
            except ValueError:
                status = "no_face"

            total_time_sec += (time.perf_counter() - t0)

            all_rows.append([
                video_id,
                frame_id,
                yaw_str,
                pitch_str,
                "",       # Filled later by decision_rule.py
                status
            ])
            frame_id += 1

        cap.release()
        total_frames += frame_id
        total_detected += detected_in_clip
        print(f"[{video_id}] Frames: {frame_id} | Detected: {detected_in_clip} | Missing: {frame_id - detected_in_clip}")

    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["video_id", "frame_id", "yaw_deg", "pitch_deg", "prediction", "status"])
        writer.writerows(all_rows)

    avg_fps = total_frames / total_time_sec if total_time_sec > 0 else 0.0
    coverage = (total_detected / total_frames * 100.0) if total_frames > 0 else 0.0
    print(f"\nSaved {total_frames} rows to {output_csv}")
    print(f"Overall Coverage: {coverage:.2f}% ({total_detected}/{total_frames}) | Avg Speed: {avg_fps:.1f} FPS")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch export L2CS-Net gaze angles to CSV.")
    parser.add_argument("--input", type=pathlib.Path, default=pathlib.Path("data/sample.mp4"),
                        help="Path to a single .mp4 file or a directory of .mp4 files")
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("outputs/gaze_sample.csv"),
                        help="Output CSV path")
    parser.add_argument("--weights", type=pathlib.Path, default=pathlib.Path("weights/L2CSNet_gaze360.pkl"),
                        help="Path to L2CS-Net weights")
    args = parser.parse_args()

    process_videos(args.input, args.output, args.weights)