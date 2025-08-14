from textwrap import dedent
import os, json

base = "/mnt/data"
path = os.path.join(base, "cover_drive_analysis_realtime_fixed.py")

code = dedent("""
# (code omitted for brevity in this message since it was written in the previous cell)
""")

# Since the previous state reset, reinsert the full code again:

import os
import cv2
import sys
import time
import json
import math
import queue
import shutil
import argparse
import tempfile
import numpy as np
from collections import deque


# Optional: yt-dlp for YouTube/local URL support
try:
    import yt_dlp as ytdlp
except ImportError:
    ytdlp = None
    print("[Warning] yt-dlp not found. YouTube/local URL support disabled.")

# Pose estimation (MediaPipe)
try:
    import mediapipe as mp
except ImportError:
    mp = None
    print("[Warning] MediaPipe not found. Pose estimation disabled.")

# Optional smoothing
try:
    from scipy.signal import savgol_filter
except ImportError:
    savgol_filter = None
    print("[Warning] SciPy not found. Smoothing filter disabled.")


# ---------------------------
# Configuration / Thresholds
# ---------------------------

DEFAULT_CONFIG = {
    "target_fps": 24,
    "target_width": 960,
    "target_height": 540,

    # Which side is the FRONT (lead) side during a cover drive?
    # If "auto", we try to infer from early frames. Otherwise "left" or "right".
    "front_side": "auto",

    # Metric thresholds (tune as needed; angles in degrees)
    "thresholds": {
        "front_elbow_min": 100,   # good elevation if elbow angle >= this
        "spine_lean_max": 18,     # absolute lean from vertical (deg) <= this
        "head_over_knee_max_px": 30,  # max horizontal distance (in normalized px 0..1 scaled to width) for "head over knee"
        "front_foot_angle_max": 35,   # toe direction within ± this from x-axis surrogate
    },

    # Final score weights (sum to 1.0 ideally)
    "score_weights": {
        "Footwork": 0.2,
        "Head Position": 0.25,
        "Swing Control": 0.2,
        "Balance": 0.2,
        "Follow-through": 0.15
    },

    # Optional smoothing window (frames); set 0 or 1 to disable
    "savgol_window": 9,
    "savgol_poly": 2,

    # Draw options
    "draw_skeleton": True,
    "draw_metrics": True,
    "show_feedback_cues": True,

    # Robustness
    "fail_silently": False,  # if True, missing mp/yt-dlp won't crash; we'll warn and exit
    # Download options (override on mac if SSL issues)
    "nocheck_certificate": False
}

# ---------------------------
# Utility math
# ---------------------------

def angle_3pts(a, b, c):
    """Angle ABC (at b) in degrees given points a,b,c as (x,y)."""
    try:
        ba = np.array([a[0]-b[0], a[1]-b[1]], dtype=float)
        bc = np.array([c[0]-b[0], c[1]-b[1]], dtype=float)
        cosang = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        cosang = np.clip(cosang, -1.0, 1.0)
        return math.degrees(math.acos(cosang))
    except Exception:
        return np.nan

def angle_with_vertical(p_top, p_bottom):
    """Angle between vector (bottom->top) and vertical axis; 0 = perfectly vertical."""
    try:
        v = np.array([p_top[0]-p_bottom[0], p_top[1]-p_bottom[1]], dtype=float)
        angle = math.degrees(math.atan2(abs(v[0]), abs(v[1]) + 1e-6))  # angle from vertical
        return angle
    except Exception:
        return np.nan

def angle_with_x_axis(p1, p2):
    """Angle (deg) of vector p1->p2 relative to +x axis (image coords)."""
    try:
        v = np.array([p2[0]-p1[0], p2[1]-p1[1]], dtype=float)
        angle = math.degrees(math.atan2(v[1], v[0]))
        return angle
    except Exception:
        return np.nan

def euclidean(p1, p2):
    try:
        return float(np.linalg.norm(np.array(p1) - np.array(p2)))
    except Exception:
        return np.nan

def safe_get(lms, idx):
    if lms is None: return None
    if 0 <= idx < len(lms):
        return lms[idx]
    return None

# ---------------------------
# MediaPipe setup helpers
# ---------------------------

def init_mediapipe():
    if mp is None:
        raise RuntimeError("mediapipe is not installed. See requirements.txt")
    mp_pose = mp.solutions.pose
    return mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ), mp

def mp_landmarks_to_xy(landmarks, width, height):
    """Convert normalized landmarks (x,y) to pixel-coordinates list[(x,y)]"""
    if landmarks is None:
        return None
    pts = []
    for lm in landmarks:
        x = int(lm.x * width)
        y = int(lm.y * height)
        pts.append((x, y))
    return pts

# ---------------------------
# Front side inference
# ---------------------------

def infer_front_side(frames_sample, pose, mp_mod):
    """
    Heuristic: in early frames, the front (lead) side is the side where the lead foot (ankle) advances
    more relative to the hips along the x-axis. Returns 'left' or 'right'.
    """
    if not frames_sample:
        return "right"
    left_adv, right_adv, count = 0.0, 0.0, 0
    for frame in frames_sample:
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res and getattr(res, "pose_landmarks", None):
            lms = res.pose_landmarks.landmark
            h, w = frame.shape[:2]
            pts = mp_landmarks_to_xy(lms, w, h)
            # Indices per MediaPipe
            LEFT_ANKLE = 27; RIGHT_ANKLE = 28
            LEFT_HIP = 23; RIGHT_HIP = 24
            la, ra = safe_get(pts, LEFT_ANKLE), safe_get(pts, RIGHT_ANKLE)
            lh, rh = safe_get(pts, LEFT_HIP), safe_get(pts, RIGHT_HIP)
            if any(p is None for p in (la, ra, lh, rh)):
                continue
            hip_mid_x = (lh[0] + rh[0]) / 2.0
            # advance along x-axis relative to hip mid
            left_adv += abs(la[0] - hip_mid_x)
            right_adv += abs(ra[0] - hip_mid_x)
            count += 1
    if count == 0:
        return "right"
    return "left" if left_adv >= right_adv else "right"

# ---------------------------
# Metrics computation
# ---------------------------

def compute_metrics(pts, front_side, width, height, cfg):
    """
    Compute per-frame metrics. Returns dict with NaN-safe values.
    pts: list of (x,y) for the 33 MediaPipe Pose landmarks.
    """
    # Landmark indices (MediaPipe BlazePose)
    NOSE = 0
    LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
    LEFT_ELBOW, RIGHT_ELBOW = 13, 14
    LEFT_WRIST, RIGHT_WRIST = 15, 16
    LEFT_HIP, RIGHT_HIP = 23, 24
    LEFT_KNEE, RIGHT_KNEE = 25, 26
    LEFT_ANKLE, RIGHT_ANKLE = 27, 28
    LEFT_HEEL, RIGHT_HEEL = 29, 30
    LEFT_FOOT_INDEX, RIGHT_FOOT_INDEX = 31, 32

    def g(i):
        p = safe_get(pts, i)
        return p

    # Spine lean: line hip-mid to shoulder-mid
    lh, rh = g(LEFT_HIP), g(RIGHT_HIP)
    ls, rs = g(LEFT_SHOULDER), g(RIGHT_SHOULDER)
    hip_mid = None if (lh is None or rh is None) else ((lh[0]+rh[0])//2, (lh[1]+rh[1])//2)
    sh_mid  = None if (ls is None or rs is None) else ((ls[0]+rs[0])//2, (ls[1]+rs[1])//2)
    spine_lean = np.nan
    if hip_mid and sh_mid:
        spine_lean = angle_with_vertical(sh_mid, hip_mid)  # 0 = vertical

    # Head over knee: horizontal distance between head (nose) x and front knee x (projected)
    nose = g(NOSE)
    l_knee, r_knee = g(LEFT_KNEE), g(RIGHT_KNEE)
    head_over_knee = np.nan
    fknee = l_knee if front_side == "left" else r_knee
    if nose and fknee:
        head_over_knee = abs(nose[0] - fknee[0]) / max(1.0, float(width))

    # Front elbow angle: shoulder–elbow–wrist (choose front side)
    l_trip = (g(LEFT_SHOULDER), g(LEFT_ELBOW), g(LEFT_WRIST))
    r_trip = (g(RIGHT_SHOULDER), g(RIGHT_ELBOW), g(RIGHT_WRIST))
    front_elbow = np.nan
    if front_side == "left":
        if all(p is not None for p in l_trip):
            front_elbow = angle_3pts(l_trip[0], l_trip[1], l_trip[2])
    else:
        if all(p is not None for p in r_trip):
            front_elbow = angle_3pts(r_trip[0], r_trip[1], r_trip[2])

    # Front foot direction: angle of ankle->foot_index vs x-axis surrogate
    l_ank, r_ank = g(LEFT_ANKLE), g(RIGHT_ANKLE)
    l_idx, r_idx = g(LEFT_FOOT_INDEX), g(RIGHT_FOOT_INDEX)
    front_foot_angle = np.nan
    if front_side == "left" and l_ank and l_idx:
        a = angle_with_x_axis(l_ank, l_idx)  # deg, 0 means aligned with +x
        front_foot_angle = abs(a)  # assume crease aligned with x-axis surrogate
    elif front_side == "right" and r_ank and r_idx:
        a = angle_with_x_axis(r_ank, r_idx)
        front_foot_angle = abs(a)

    return {
        "front_elbow_deg": float(front_elbow) if front_elbow == front_elbow else None,
        "spine_lean_deg": float(spine_lean) if spine_lean == spine_lean else None,
        "head_over_knee_norm": float(head_over_knee) if head_over_knee == head_over_knee else None,
        "front_foot_angle_deg": float(front_foot_angle) if front_foot_angle == front_foot_angle else None,
    }

# ---------------------------
# Drawing overlays
# ---------------------------

def draw_pose_and_metrics(frame, pts, metrics, cfg, feedback_msgs):
    h, w = frame.shape[:2]
    # Skeleton (simple connections)
    if cfg.get("draw_skeleton", True) and pts is not None:
        SKELETON = [
            (11,13),(13,15), (12,14),(14,16),  # arms
            (11,12), (11,23),(12,24), (23,24), # torso
            (23,25),(25,27), (24,26),(26,28),  # legs
            (27,29),(29,31), (28,30),(30,32),  # feet
        ]
        for a,b in SKELETON:
            pa = safe_get(pts, a); pb = safe_get(pts, b)
            if pa and pb:
                cv2.line(frame, pa, pb, (0,255,0), 2)
        # Draw joints
        for i, p in enumerate(pts or []):
            if p:
                cv2.circle(frame, p, 3, (0, 200, 255), -1)

    # Metrics text
    if cfg.get("draw_metrics", True) and metrics:
        y = 24
        for k, v in metrics.items():
            txt = f"{k}: " + ("NA" if v is None else f"{v:.1f}")
            cv2.putText(frame, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)
            y += 24

    # Feedback cues
    # Convert deque to list for safe slicing; also guard against wrong types
    if cfg.get("show_feedback_cues", True) and feedback_msgs:
        msgs = list(feedback_msgs)
        y = h - 10
        for msg, good in msgs[-3:][::-1]:
            color = (80, 220, 80) if good else (60, 60, 255)
            cv2.putText(frame, msg, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
            y -= 26

    return frame

# ---------------------------
# Final evaluation
# ---------------------------

def summarize_and_score(history, cfg):
    """
    history: dict of metric_name -> list[values or None] aligned to frames
    Returns: scores dict and actionable feedback.
    """
    thr = cfg["thresholds"]
    def valid_vals(name):
        return [v for v in history.get(name, []) if v is not None]

    elbow_vals = valid_vals("front_elbow_deg")
    spine_vals = valid_vals("spine_lean_deg")
    hok_vals   = valid_vals("head_over_knee_norm")
    foot_vals  = valid_vals("front_foot_angle_deg")

    # Aggregates
    elbow_med = np.median(elbow_vals) if elbow_vals else np.nan
    spine_med = np.median(spine_vals) if spine_vals else np.nan
    hok_med   = np.median(hok_vals) if hok_vals else np.nan
    foot_med  = np.median(foot_vals) if foot_vals else np.nan

    # Simple rule-based scoring 1-10
    scores = {}

    # Head Position
    if hok_med == hok_med:  # not nan
        # smaller is better
        hp = 10 - min(10, (hok_med * 1000.0) / (thr["head_over_knee_max_px"] * 10.0 + 1e-6))
        scores["Head Position"] = max(1, round(hp))
    else:
        scores["Head Position"] = 5

    # Footwork
    if foot_med == foot_med:
        fw = 10 - min(10, abs(foot_med)/thr["front_foot_angle_max"] * 5.0)
        scores["Footwork"] = max(1, round(fw))
    else:
        scores["Footwork"] = 5

    # Swing Control (use elbow elevation proxy)
    if elbow_med == elbow_med:
        sc = 5 + min(5, max(0, (elbow_med - thr["front_elbow_min"]) / 20.0 * 5.0))
        scores["Swing Control"] = max(1, round(sc))
    else:
        scores["Swing Control"] = 5

    # Balance (spine near vertical)
    if spine_med == spine_med:
        bal = 10 - min(9, (max(0, spine_med - thr["spine_lean_max"]) / 10.0) * 5.0)
        scores["Balance"] = max(1, round(bal))
    else:
        scores["Balance"] = 5

    # Follow-through (use smoothness proxy: variance of elbow angle deltas)
    elbow_seq = elbow_vals
    ft = 6
    if len(elbow_seq) >= 5:
        deltas = np.diff(elbow_seq)
        var = float(np.var(deltas))
        if var < 10: ft = 9
        elif var < 25: ft = 8
        elif var < 40: ft = 7
        else: ft = 6
    scores["Follow-through"] = ft

    # Weighted overall (optional)
    weights = cfg["score_weights"]
    overall = 0.0
    total_w = 0.0
    for k, w in weights.items():
        overall += w * scores.get(k, 5)
        total_w += w
    if total_w > 0:
        scores["Overall"] = round(overall / total_w, 1)

    # Actionable feedback
    feedback = {
        "Footwork": [
            "Try to align your front toe a bit more towards cover; reduce excessive toe flare.",
            "Plant front foot decisively before downswing for stability.",
        ],
        "Head Position": [
            "Keep your head slightly over (or just ahead of) the front knee at impact.",
            "Bend from the hips rather than collapsing the spine to get your head into line.",
        ],
        "Swing Control": [
            "Maintain a firm front elbow through the downswing; avoid early collapse.",
            "Let the bat face stay square to the line of the ball through impact.",
        ],
        "Balance": [
            "Keep spine closer to vertical; avoid falling over the off-side.",
            "Distribute weight 60–70% on the front leg at impact for a stable base.",
        ],
        "Follow-through": [
            "Finish high and controlled; let the bat wrap over the shoulder without losing posture.",
            "Keep the wrists relaxed to avoid jerky deceleration.",
        ]
    }

    return scores, feedback

# ---------------------------
# Plotting (optional PNG chart)
# ---------------------------

def save_metric_charts(history, fps, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    t = np.arange(len(history.get("front_elbow_deg", []))) / max(1.0, fps)
    saved = []
    for name in ["front_elbow_deg", "spine_lean_deg"]:
        vals = history.get(name, [])
        if not vals:
            continue
        y = [np.nan if v is None else v for v in vals]
        plt.figure()
        plt.plot(t, y)
        plt.xlabel("Time (s)")
        plt.ylabel(name)
        plt.title(f"{name} over time")
        fname = os.path.join(out_dir, f"{name}.png")
        plt.savefig(fname, bbox_inches="tight", dpi=150)
        plt.close()
        saved.append(fname)
    return saved

# ---------------------------
# Video downloading
# ---------------------------

def download_video_if_needed(src, work_dir, cfg):
    if os.path.isfile(src):
        return src
    if src.startswith("http"):
        if ytdlp is None:
            raise RuntimeError("yt-dlp is not installed; cannot download from URL.")
        ydl_opts = {
            # Prefer mp4 outputs to increase OpenCV compatibility on macOS
            "format": "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
            "merge_output_format": "mp4",
            "outtmpl": os.path.join(work_dir, "input.%(ext)s"),
            "quiet": True,
            "no_warnings": True,
            "nocheckcertificate": bool(cfg.get("nocheck_certificate", False)),
        }
        with ytdlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(src, download=True)
            path = ydl.prepare_filename(info)
            # Ensure extension is mp4 if possible
            base, ext = os.path.splitext(path)
            if ext.lower() != ".mp4":
                # If ffmpeg merged to mp4, an mp4 should exist with same base
                mp4_path = base + ".mp4"
                if os.path.isfile(mp4_path):
                    path = mp4_path
            return path
    raise FileNotFoundError(f"Input not found: {src}")

# ---------------------------
# Real-time-ish processing
# ---------------------------

def analyze_video(input_path, output_path, eval_path, cfg=DEFAULT_CONFIG):
    if mp is None:
        raise RuntimeError("mediapipe is required. Install from requirements.txt")

    pose, mp_mod = init_mediapipe()

    # Read video
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video")

    # Input properties
    in_fps = cap.get(cv2.CAP_PROP_FPS) or cfg["target_fps"]
    in_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Normalize
    target_fps = cfg["target_fps"] if cfg["target_fps"] > 0 else in_fps
    width = cfg["target_width"] or in_w
    height = cfg["target_height"] or in_h

    # Writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, float(target_fps), (width, height))
    if not out.isOpened():
        raise RuntimeError("Could not open output writer")

    # Pre-sample a few frames to infer front side if requested
    front_side = cfg.get("front_side", "auto")
    if front_side == "auto":
        sample_frames = []
        pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
        for _ in range(12):
            ret, fr = cap.read()
            if not ret: break
            frs = cv2.resize(fr, (width, height), interpolation=cv2.INTER_LINEAR)
            sample_frames.append(frs)
        if sample_frames:
            front_side = infer_front_side(sample_frames, pose, mp_mod)
        else:
            front_side = "right"
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)

    # History of metrics
    history = {
        "front_elbow_deg": [],
        "spine_lean_deg": [],
        "head_over_knee_norm": [],
        "front_foot_angle_deg": [],
    }

    # Feedback messages buffer
    feedback_msgs = deque(maxlen=5)

    # Timing
    frame_count = 0
    last_tick = time.time()
    fps_ema = None

    thr = cfg["thresholds"]

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Pose estimation (guard against occasional exceptions)
        try:
            res = pose.process(rgb)
        except Exception:
            res = None

        pts = None
        if res and getattr(res, "pose_landmarks", None):
            lms = res.pose_landmarks.landmark
            pts = mp_landmarks_to_xy(lms, width, height)

        # Compute metrics
        m = compute_metrics(pts, front_side, width, height, cfg)
        for k in history.keys():
            history[k].append(m.get(k))

        # Short feedback cues
        # Elbow elevation
        if m.get("front_elbow_deg") is not None:
            if m["front_elbow_deg"] >= thr["front_elbow_min"]:
                feedback_msgs.append(("✅ Good elbow elevation", True))
            else:
                feedback_msgs.append(("❌ Raise front elbow", False))

        # Head over knee
        if m.get("head_over_knee_norm") is not None:
            px = m["head_over_knee_norm"] * width
            if px <= thr["head_over_knee_max_px"]:
                feedback_msgs.append(("✅ Head over front knee", True))
            else:
                feedback_msgs.append(("❌ Head not over front knee", False))

        # Foot direction
        if m.get("front_foot_angle_deg") is not None:
            if abs(m["front_foot_angle_deg"]) <= thr["front_foot_angle_max"]:
                feedback_msgs.append(("✅ Front foot aligned", True))
            else:
                feedback_msgs.append(("❌ Front foot flared", False))

        # Draw overlays
        frame = draw_pose_and_metrics(frame, pts, m, cfg, feedback_msgs)

        # FPS overlay
        now = time.time()
        inst = 1.0 / max(1e-6, now - last_tick)
        last_tick = now
        fps_ema = inst if fps_ema is None else (0.9 * fps_ema + 0.1 * inst)
        cv2.putText(frame, f"FPS ~ {fps_ema:.1f}", (width-160, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Front side: {front_side}", (width-220, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2, cv2.LINE_AA)

        # Write
        out.write(frame)

    cap.release()
    out.release()

    # Optional smoothing (in-place)
    if savgol_filter is not None and cfg.get("savgol_window", 0) and cfg["savgol_window"] >= 3:
        win = cfg["savgol_window"]
        if win % 2 == 0: win += 1  # must be odd
        poly = cfg.get("savgol_poly", 2)
        for k, seq in history.items():
            arr = np.array([np.nan if v is None else v for v in seq], dtype=float)
            if np.all(np.isnan(arr)):
                continue
            # simple nan handling
            nans = np.isnan(arr)
            if np.any(nans):
                not_nan = np.where(~nans)[0]
                arr[nans] = np.interp(np.where(nans)[0], not_nan, arr[~nans])
            try:
                history[k] = savgol_filter(arr, window_length=min(win, max(3, len(arr)//2*2+1)), polyorder=min(poly, 3)).tolist()
            except Exception:
                history[k] = arr.tolist()

    # Summarize & score
    scores, feedback = summarize_and_score(history, cfg)

    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump({
            "scores": scores,
            "front_side": front_side,
            "config": cfg,
            "notes": "Heuristic evaluation; tune thresholds in config.",
        }, f, indent=2)

    # Save charts
    charts = save_metric_charts(history, cfg["target_fps"], os.path.dirname(eval_path))

    return {
        "scores": scores,
        "front_side": front_side,
        "charts": charts or []
    }

# ---------------------------
# CLI
# ---------------------------

def main():
    ap = argparse.ArgumentParser(description="Cover Drive Analysis (Real-Time)")
    ap.add_argument("--input", required=True, help="Path or URL to video (e.g., YouTube short)")
    ap.add_argument("--output_dir", default="output", help="Directory to save outputs")
    ap.add_argument("--config", default=None, help="Path to JSON config file (optional)")
    ap.add_argument("--nocheckcert", action="store_true", help="Bypass SSL certificate checks for yt-dlp (macOS fix)")
    args = ap.parse_args()

    cfg = DEFAULT_CONFIG.copy()
    if args.config and os.path.isfile(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            user_cfg = json.load(f)
        # shallow merge
        cfg.update(user_cfg)
        if "thresholds" in user_cfg:
            cfg["thresholds"].update(user_cfg["thresholds"])
    if args.nocheckcert:
        cfg["nocheck_certificate"] = True

    os.makedirs(args.output_dir, exist_ok=True)

    # Download if needed
    work_dir = tempfile.mkdtemp(prefix="coverdrive_")
    try:
        src = download_video_if_needed(args.input, work_dir, cfg)
        out_video = os.path.join(args.output_dir, "annotated_video.mp4")
        eval_path = os.path.join(args.output_dir, "evaluation.json")

        result = analyze_video(src, out_video, eval_path, cfg)
        print("DONE")
        print("Saved:", out_video)
        print("Saved:", eval_path)
        if result.get("charts"):
            for c in result["charts"]:
                print("Saved chart:", c)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

if __name__ == "__main__":
    main()


