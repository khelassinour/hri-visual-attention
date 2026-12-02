import pathlib
import math
import cv2
import torch
from l2cs import Pipeline, render

# Use your RTX 4060 GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running L2CS-Net on: {device}")

gaze_pipeline = Pipeline(
    weights=pathlib.Path("weights/L2CSNet_gaze360.pkl"),
    arch="ResNet50",
    device=device
)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        results = gaze_pipeline.step(frame)
        if len(results.yaw) > 0:
            # Convert radians to degrees to match your shared CSV schema
            yaw_deg = math.degrees(results.yaw[0])
            pitch_deg = math.degrees(results.pitch[0])

            cv2.putText(
                frame,
                f"Yaw: {yaw_deg:.1f} deg | Pitch: {pitch_deg:.1f} deg",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )
        frame = render(frame, results)
    except ValueError:
        # Prevents crash when no face is detected in a frame
        cv2.putText(
            frame,
            "No face detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    cv2.imshow("L2CS-Net Gaze Verification (Press Q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()