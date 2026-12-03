import argparse
import math
import pathlib
import cv2
import numpy as np
import pandas as pd
import torch
from l2cs import Pipeline, render


def draw_badge(frame, title: str, yaw, pitch, pred, threshold: float, x_offset: int = 15):
    """Draws a clean HUD overlay showing model name, angles, and attention prediction."""
    cv2.rectangle(frame, (x_offset, 12), (x_offset + 350, 115), (20, 20, 20), -1)
    cv2.putText(
        frame, title, (x_offset + 10, 36),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
    )

    if pd.isna(yaw) or pd.isna(pitch) or str(yaw).strip() == "":
        cv2.putText(
            frame, "Status: NO FACE DETECTED", (x_offset + 10, 68),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2
        )
        cv2.putText(
            frame, "Decision: N/A", (x_offset + 10, 98),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2
        )
        return

    theta = math.sqrt(float(yaw) ** 2 + float(pitch) ** 2)
    has_pred = (not pd.isna(pred)) and (str(pred).strip() != "")
    is_looking = (int(float(pred)) == 1) if has_pred else (theta <= threshold)

    angle_txt = f"Yaw: {float(yaw):+.1f} | Pitch: {float(pitch):+.1f} (th={theta:.1f})"
    cv2.putText(
        frame, angle_txt, (x_offset + 10, 66),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1
    )

    label_txt = "ATTENDING (1)" if is_looking else "AWAY (0)"
    color = (0, 220, 0) if is_looking else (0, 60, 255)
    cv2.putText(
        frame, f"Decision: {label_txt}", (x_offset + 10, 98),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2
    )


def build_side_by_side_demo(
    video_path: pathlib.Path,
    gaze_csv: pathlib.Path,
    head_csv: pathlib.Path | None,
    output_mp4: pathlib.Path,
    weights_path: pathlib.Path,
    gaze_thresh: float = 15.0,
    head_thresh: float = 15.0,
):
    video_id = video_path.stem
    gaze_df = pd.read_csv(gaze_csv)
    gaze_df = gaze_df[gaze_df["video_id"] == video_id].set_index("frame_id")

    head_df = None
    if head_csv and head_csv.exists():
        head_df = pd.read_csv(head_csv)
        head_df = head_df[head_df["video_id"] == video_id].set_index("frame_id")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gaze_pipeline = Pipeline(weights=weights_path, arch="ResNet50", device=device)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_w = w * 2 if head_df is not None else w
    writer = cv2.VideoWriter(str(output_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, h))

    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Gaze panel (Nour)
        gaze_frame = frame.copy()
        try:
            results = gaze_pipeline.step(gaze_frame)
            if len(results.yaw) > 0:
                gaze_frame = render(gaze_frame, results)
        except ValueError:
            pass

        if frame_id in gaze_df.index:
            row = gaze_df.loc[frame_id]
            draw_badge(
                gaze_frame, "L2CS-NET GAZE (Nour)",
                row["yaw_deg"], row["pitch_deg"], row["prediction"], gaze_thresh
            )

        # Side-by-side split if Aya's head-pose CSV is provided, otherwise single-panel gaze demo
        if head_df is not None:
            head_frame = frame.copy()
            if frame_id in head_df.index:
                hrow = head_df.loc[frame_id]
                draw_badge(
                    head_frame, "HEAD-POSE BASELINE (Aya)",
                    hrow["yaw_deg"], hrow["pitch_deg"], hrow["prediction"], head_thresh
                )
            combined = np.hstack([head_frame, gaze_frame])
            writer.write(combined)
        else:
            writer.write(gaze_frame)

        frame_id += 1

    cap.release()
    writer.release()
    print(f"Rendered demo video ({frame_id} frames) to: {output_mp4}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render side-by-side HRI attention demo video.")
    parser.add_argument("--video", type=pathlib.Path, default=pathlib.Path("data/sample.mp4"))
    parser.add_argument("--gaze_csv", type=pathlib.Path, default=pathlib.Path("outputs/gaze_sample_pred.csv"))
    parser.add_argument("--head_csv", type=pathlib.Path, default=None, help="Optional Aya head-pose CSV for side-by-side split")
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("outputs/demo_gaze_sample.mp4"))
    parser.add_argument("--weights", type=pathlib.Path, default=pathlib.Path("weights/L2CSNet_gaze360.pkl"))
    parser.add_argument("--gaze_thresh", type=float, default=15.0)
    parser.add_argument("--head_thresh", type=float, default=15.0)
    args = parser.parse_args()

    build_side_by_side_demo(
        args.video, args.gaze_csv, args.head_csv, args.output, args.weights, args.gaze_thresh, args.head_thresh
    )