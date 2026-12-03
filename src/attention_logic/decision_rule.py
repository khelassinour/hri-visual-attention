import argparse
import pathlib
import numpy as np
import pandas as pd

def compute_angular_deviation(df: pd.DataFrame) -> pd.Series:
    """Computes angular distance theta (in degrees) from camera center (0, 0)."""
    yaw = pd.to_numeric(df["yaw_deg"], errors="coerce")
    pitch = pd.to_numeric(df["pitch_deg"], errors="coerce")
    return np.sqrt(yaw ** 2 + pitch ** 2)

def apply_decision_rule(
    df: pd.DataFrame,
    threshold_deg: float,
    smooth_window: int = 1
) -> pd.DataFrame:
    """
    Classifies attention (1 = looking at camera, 0 = away).
    Keeps prediction blank (NaN) on rows where status != 'ok' (missing detections).
    """
    out = df.copy()
    theta = compute_angular_deviation(out)
    valid_mask = (out["status"] == "ok") & theta.notna()

    raw_pred = pd.Series(np.nan, index=out.index, dtype="float")
    raw_pred[valid_mask] = (theta[valid_mask] <= threshold_deg).astype(int)

    if smooth_window > 1:
        # Majority vote rolling window per video without crossing video boundaries
        smoothed = []
        for _, group in raw_pred.groupby(out["video_id"], sort=False):
            rolled = group.rolling(window=smooth_window, min_periods=1, center=True).mean()
            pred_group = pd.Series(np.nan, index=group.index, dtype="float")
            valid_g = group.notna()
            pred_group[valid_g] = (rolled[valid_g] >= 0.5).astype(int)
            smoothed.append(pred_group)
        raw_pred = pd.concat(smoothed).sort_index()

    # Format as clean integer strings ('1' or '0') or '' for missing frames
    out["prediction"] = raw_pred.apply(lambda x: "" if pd.isna(x) else str(int(x)))
    return out

def calibrate_threshold(
    pred_csv: pathlib.Path,
    gt_csv: pathlib.Path,
    min_deg: float = 4.0,
    max_deg: float = 28.0,
    step_deg: float = 0.5
):
    preds = pd.read_csv(pred_csv)
    gt = pd.read_csv(gt_csv)

    merged = pd.merge(preds, gt, on=["video_id", "frame_id"], how="inner")
    valid = merged[(merged["status"] == "ok") & merged["label"].notna()].copy()
    valid["theta"] = compute_angular_deviation(valid)
    valid = valid[valid["theta"].notna()]

    y_true = valid["label"].astype(int).values
    thetas = valid["theta"].values

    best_f1 = -1.0
    best_thresh = None

    print(f"Calibrating on {len(valid)} valid frames across {valid['video_id'].nunique()} videos...")
    print(f"{'Thresh (deg)':>12} | {'Accuracy':>8} | {'Precision':>9} | {'Recall':>8} | {'F1-Score':>8}")
    print("-" * 57)

    for thresh in np.arange(min_deg, max_deg + step_deg, step_deg):
        y_pred = (thetas <= thresh).astype(int)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        tn = np.sum((y_pred == 0) & (y_true == 0))

        acc = (tp + tn) / len(y_true)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh

        if thresh % 2.0 == 0:
            print(f"{thresh:12.1f} | {acc:8.3f} | {prec:9.3f} | {rec:8.3f} | {f1:8.3f}")

    print("-" * 57)
    print(f"Optimal Threshold: {best_thresh:.1f} deg (Best F1 = {best_f1:.4f})")
    return best_thresh

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Shared visual attention decision rule.")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # Mode 1: Calibrate threshold on calibration set
    cal_p = subparsers.add_parser("calibrate", help="Find optimal angular threshold on calibration data")
    cal_p.add_argument("--angles", type=pathlib.Path, required=True, help="Calibration angles CSV")
    cal_p.add_argument("--gt", type=pathlib.Path, required=True, help="Calibration ground truth CSV")

    # Mode 2: Apply threshold to generate final predictions
    pred_p = subparsers.add_parser("predict", help="Apply angular threshold to export final predictions")
    pred_p.add_argument("--angles", type=pathlib.Path, required=True, help="Input angles CSV")
    pred_p.add_argument("--output", type=pathlib.Path, required=True, help="Output CSV with prediction column filled")
    pred_p.add_argument("--threshold", type=float, required=True, help="Calibrated angular threshold in degrees")
    pred_p.add_argument("--smooth", type=int, default=1, help="Rolling window size (1 = no smoothing)")

    args = parser.parse_args()

    if args.mode == "calibrate":
        calibrate_threshold(args.angles, args.gt)
    elif args.mode == "predict":
        df_in = pd.read_csv(args.angles, keep_default_na=False)
        df_out = apply_decision_rule(df_in, threshold_deg=args.threshold, smooth_window=args.smooth)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(args.output, index=False)
        print(f"Saved predictions (threshold={args.threshold} deg, smooth={args.smooth}) to {args.output}")