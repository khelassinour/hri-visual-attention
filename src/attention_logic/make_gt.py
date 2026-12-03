import pandas as pd

# Exact mapping of your 4 uploaded calibration clips:
# IMG_0084: Head toward camera, Gaze away (Condition 2 -> 0)
# IMG_0085: Head toward camera, Gaze toward camera (Condition 1 -> 1)
# IMG_0086: Head turned slightly, Gaze toward camera (Condition 3 -> 1)
# IMG_0087: Head turned away, Gaze away (Condition 4 -> 0)
LABELS = {
    "IMG_0084": 0,
    "IMG_0085": 1,
    "IMG_0086": 1,
    "IMG_0087": 0,
}

df = pd.read_csv("outputs/gaze_calib.csv")
df["label"] = df["video_id"].map(LABELS)

if df["label"].isna().any():
    missing = df[df["label"].isna()]["video_id"].unique()
    raise ValueError(f"Unmapped video_id(s): {missing}")

df[["video_id", "frame_id", "label"]].to_csv("data/ground_truth_calib.csv", index=False)
print(f"Saved data/ground_truth_calib.csv ({len(df)} rows):")
print(df.groupby(["video_id", "label"]).size())