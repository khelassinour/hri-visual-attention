import pathlib
import math
import csv
import cv2
import torch
from l2cs import Pipeline


VIDEO_PATH = pathlib.Path("data/sample.mp4")
VIDEO_ID = "sample"
OUTPUT_CSV = pathlib.Path("outputs/gaze_sample.csv")
WEIGHTS_PATH = pathlib.Path("weights/L2CSNet_gaze360.pkl")

if not VIDEO_PATH.exists():
    raise FileNotFoundError(f"Could not find {VIDEO_PATH}. Please place sample.mp4 inside data/.")

OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running L2CS-Net on: {device}")

gaze_pipeline = Pipeline(
    weights=WEIGHTS_PATH,
    arch="ResNet50",
    device=device
)

# Open video and process frame by frame
cap = cv2.VideoCapture(str(VIDEO_PATH))
if not cap.isOpened():
    raise RuntimeError(f"Failed to open video: {VIDEO_PATH}")

rows = []
frame_id = 0
detected_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    yaw_str = ""
    pitch_str = ""
    status = "no_face"

    try:
        results = gaze_pipeline.step(frame)
        if len(results.yaw) > 0:
            # If multiple faces appear, pick the largest bounding box (closest person)
            if len(results.bboxes) > 1:
                areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in results.bboxes]
                idx = int(areas.index(max(areas)))
            else:
                idx = 0

            # Align sign convention with Aya:
            # +yaw_deg = toward image-right, -yaw_deg = toward image-left
            # +pitch_deg = upward, -pitch_deg = downward
            yaw_deg = -math.degrees(results.yaw[idx])
            pitch_deg = math.degrees(results.pitch[idx])

            yaw_str = f"{yaw_deg:.4f}"
            pitch_str = f"{pitch_deg:.4f}"
            status = "ok"
            detected_count += 1
    except ValueError:
        # L2CS raises ValueError when RetinaFace finds 0 faces (e.g., last 2 seconds of sample.mp4)
        status = "no_face"

    rows.append([
        VIDEO_ID,
        frame_id,
        yaw_str,
        pitch_str,
        "",       # prediction left blank until decision rule is agreed
        status
    ])
    frame_id += 1

cap.release()

# Write CSV
with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["video_id", "frame_id", "yaw_deg", "pitch_deg", "prediction", "status"])
    writer.writerows(rows)

print(f"Done! Decoded total frames: {frame_id}")
print(f"Faces detected: {detected_count} | Missing frames: {frame_id - detected_count}")
print(f"Saved CSV to: {OUTPUT_CSV}")