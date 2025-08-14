This repo contains a single Python script that processes a *full* cricket video in near real-time, performs per-frame pose estimation using **MediaPipe**, overlays live biomechanical metrics, and writes an **annotated video** plus a final **evaluation.json**.

## Features (Base)
- Full video processing (no keyframe export) via OpenCV.
- Per-frame pose estimation (MediaPipe BlazePose).
- Metrics: **front elbow angle**, **spine lean (vs vertical)**, **head-over-knee alignment (x distance)**, **front foot direction**.
- Live overlays: skeleton, metric readouts, ✅/❌ cues when thresholds are breached.
- Final multi-category scoring with actionable feedback; saved to `output/evaluation.json`.

## Bonus implemented (lightweight)
- Front side auto-inference (heuristic) to decide left/right lead.
- Temporal smoothing (Savitzky–Golay) when available.
- Export simple PNG charts for elbow & spine lean over time.
- FPS overlay (average EMA) for performance visibility.

## Requirements
See `requirements.txt`:
```
opencv-python
mediapipe
numpy
yt-dlp
tqdm
scipy
matplotlib
```

> If you cannot install system-wide, use a virtualenv or conda.

## Quickstart

1. **Install deps**
```bash
pip install -r requirements.txt
```

2. **Run on the provided YouTube Short**
```bash
python cover_drive_analysis_realtime.py --input "https://youtube.com/shorts/vSX3IRxGnNY" --output_dir output
```

3. **Outputs**
- `output/annotated_video.mp4` — full-length annotated video with overlays.
- `output/evaluation.json` — final category scores & notes.
- Optional charts: `output/front_elbow_deg.png`, `output/spine_lean_deg.png`.

## Configuration
You can override defaults via a JSON file:
```json
{
  "front_side": "auto",
  "target_fps": 24,
  "target_width": 960,
  "target_height": 540,
  "thresholds": {
    "front_elbow_min": 100,
    "spine_lean_max": 18,
    "head_over_knee_max_px": 30,
    "front_foot_angle_max": 35
  },
  "score_weights": {
    "Footwork": 0.2,
    "Head Position": 0.25,
    "Swing Control": 0.2,
    "Balance": 0.2,
    "Follow-through": 0.15
  },
  "savgol_window": 9,
  "savgol_poly": 2
}
```
Run with:
```bash
python cover_drive_analysis_realtime.py --input path_or_url --config config.json
```

## Notes & Assumptions
- **Front side**: auto-inferred from early frames by comparing ankle advance vs hip mid. If wrong, set `"front_side": "left"` or `"right"` in your config.
- **Spine lean** is measured as angle from vertical of the vector from hip-mid to shoulder-mid (0° = vertical). Positive values indicate deviation magnitude.
- **Head-over-knee** uses the *normalized* horizontal distance (head x minus front knee x). Threshold is converted to pixels by multiplying with frame width.
- **Front foot direction** uses ankle → foot-index line relative to the x-axis (assuming the crease is roughly horizontal).
- **Smoothing**: If `scipy` is available, metrics are smoothed post-process to improve chart readability and consistency.
- **Performance**: On CPU, expect ~10–25 FPS depending on hardware and resolution. You can reduce `target_width/height` to speed up.
- **Robustness**: Missing joints are handled gracefully; metrics become `NA` for that frame, overlays and processing continue.

## Limitations / Future Work
- No explicit phase segmentation or contact-moment detection (can be added via joint velocity heuristics).
- Bat tracking not included in base scope.
- Camera calibration is not performed; angles are in image-plane and may vary with camera angle.
- You may want to add a config file for ideal ranges and a benchmarking comparison for a pro reference.

## License
For academic/assignment use.
