# Night Road Visibility Screener

**Road Safety Innovation Challenge 2027**

An offline Python screening tool that takes a **night drive video** plus a **GPS track**, scores the **relative headlight visibility** of lane markings and road studs/reflectors, groups frames into **100 m road segments**, and ranks segments by repair priority.

> **Important scope boundary:** This is a **relative screening tool**, not a calibrated photometric instrument. It does **not** output retroreflectivity values (`mcd/lx/m²`), IRC compliance verdicts, or repair cost estimates.

- **Demo video:** `[link placeholder — add recorded demo video URL]`
- **Pitch deck:** `[link placeholder — add pitch deck URL]`

---

## 1. Theme
**Safer Speeds on Rural Roads and Highways.**

---

## 2. Problem Definition
Faded lane markings and missing road studs reduce the distance ahead that drivers can read road geometry at night under low-beam or high-beam headlights. When markings disappear into dark asphalt, drivers misjudge curves, lane edges, and safe operating speeds — especially on unlit rural corridors.

Dedicated retroreflectometer surveys are accurate but slow, expensive, and disruptive to run continuously across thousands of kilometres. Road agencies need a low-cost, repeatable **screening step** to decide *which* 100 m stretches should be inspected first with certified instruments.

---

## 3. Road Users and Place
- **Primary users:** Rural and highway road-safety engineers, district PWD/NHAI maintenance teams, and audit volunteers prioritizing night inspections.
- **Affected road users:** Nighttime drivers, two-wheeler riders, pedestrians near unlit shoulders, and commercial/freight vehicles operating on rural roads and two-lane/four-lane highways.
- **Target setting:** Unlit or partially lit rural roads and highways (with the current prototype tested on a portrait night drive clip and a clearly labelled synthetic GPS track in the Villupuram / Tindivanam region of Tamil Nadu).

---

## 4. Proposed Solution
A fully offline, stage-by-stage CLI pipeline (`python -m screener`) requiring **no paid API keys**:

1. **Video + GPS Sync (`screener/video.py`, `screener/gps.py`):** Samples every Nth frame, parses GPX or CSV tracks, aligns timestamps with a configurable `time_offset_seconds` (with optional linear interpolation and `max_sync_gap_seconds` rejection), and groups matched frames into cumulative **100 m segments**.
2. **Detection (`screener/detection.py`, `train.py`):**
   - *Lane markings:* Supports a fine-tuned **Ultralytics YOLOv8-seg** model (`mode: yolo`) and a documented **OpenCV local-contrast + colour fallback** (`mode: fallback`) that subtracts a `31×31` Gaussian background (`L - GaussianBlur(L)`) to suppress smooth headlight glare pools.
   - *Studs / reflectors:* Explicitly labelled **heuristic** bright compact blob detector (`heuristic_bright_blob`) restricted to left/right road-edge bands of the ROI.
3. **Relative Visibility Scoring (`screener/scoring.py`):** Computes a unitless score in `[0, 1]` from local marking-vs-road contrast and row-wise line continuity. Aggregates median score and missing-marking fraction per 100 m segment, logging camera exposure assumptions verbatim.
4. **Repeat-Pass Stability (`screener/repeat_pass.py`):** Accepts 2–3 drives of the same route, aligns segments within `match_tolerance_m` (`50 m` default), and reports pairwise Spearman rank correlation (`ρ`) and overlap of the worst 10 segments.
5. **Outputs (`screener/outputs.py`):** Exports a ranked CSV (`ranked_segments.csv`), an interactive Folium map (`priority_map.html`), and one annotated snapshot per flagged segment (`flagged_samples/`).
6. **Human Ranking Evaluation (`screener/evaluate.py`):** Compares `priority_rank` against a user-supplied `human_rank.csv` using Spearman rank correlation and writes `results.md` from real runs only.

### Scoring Formulas
All scores are **unitless relative indices in `[0, 1]`** inside the configured road region of interest (`roi_y_range`):

- **Luminance contrast** (Michelson-style, positive polarity):
  $$\text{contrast} = \operatorname{clip}\!\left(\frac{L_{\text{mark}} - L_{\text{road}}}{L_{\text{mark}} + L_{\text{road}} + 10^{-6}},\, 0,\, 1\right)$$
  where $L_{\text{mark}}$ is the median grayscale intensity of detected marking pixels and $L_{\text{road}}$ is the median grayscale intensity of neighboring road pixels in an `11 px` dilated ring around the marking mask.
- **Line continuity:**
  $$\text{continuity} = \frac{\text{ROI rows containing } \ge 1 \text{ marking pixel}}{\text{ROI height in pixels}}$$
- **Per-frame relative visibility score** (weights normalized to sum to 1; default $w_c = 0.6$, $w_l = 0.4$):
  $$\text{score} = w_c \cdot \text{contrast} + w_l \cdot \text{continuity}$$
  If no marking pixels are detected in the frame, `marking_found = False` and $\text{score} = 0.0$.
- **Per-segment aggregation (100 m):** `visibility_score` = median of per-frame scores; `missing_marking_frac` = fraction of frames with `marking_found == False`. Priority rank `1` corresponds to the lowest median score.

---

## 5. Novelty (How It Differs from ReflectAI)
Unlike [ReflectAI](https://github.com/siddharth277/AI-Powered-Retroreflectivity-Measurement-System) (6th NHAI Innovation Hackathon, Team CUTIEFR — see [NOTES.md](NOTES.md) for a factual inspection summary):

- **Continuous night video** instead of single uploaded images.
- **No manual condition multipliers** (no sidebar dropdown scaling pixel brightness into synthetic `mcd/lx/m²` values).
- **Real GPS-joined 100 m segments** via GPX/CSV timestamp sync and haversine cumulative distance.
- **Repeat-pass consistency testing** (Spearman `ρ` and worst-10 segment overlap across 2–3 drives).
- **Honest reporting of failure cases**, including uncalibrated exposure assumptions, heuristic stud detection, and dataset/domain mismatches.
- **Offline, no paid APIs** — no LLM work-order wrappers, cost estimators, or compliance claims.

---

## 6. Road Safety Impact
- Helps small maintenance teams **triage night inspection effort** toward the worst-lit 100 m segments first rather than surveying blindly or relying only on daytime complaints.
- Reduces technician exposure on live high-speed highways during initial screening.
- Supports safer nighttime speed perception by highlighting stretches where visual guidance (markings/studs) is weakest under vehicle headlights.
- **Measured field accident or speed reduction:** *not yet measured*.

---

## 7. Evidence
Every number below comes directly from reproducible runs in this repository. Where real paired field data does not yet exist, it is marked **not yet measured**.

### Automated Unit Tests
- Command: `python -m pytest -v`
- Result: **18 passed** (`tests/test_gps_and_segments.py`, `tests/test_detection.py`, `tests/test_scoring.py`, `tests/test_repeat_pass.py`, `tests/test_outputs.py`, `tests/test_eval.py`).
- Any video or frame created inside `tests/` is **synthetic** and used solely to verify logic.

### Fine-Tuned Segmentation Model (Dataset Validation)
- **Dataset:** Roboflow `road-marking-detection-hkcks` v1 (`CC BY 4.0`, `2,021` train / `575` valid / `289` test, `11` classes: `BL, CL, DM, JB, LA, PC, RA, SA, SL, SLA, SRA`).
- **Model:** `yolov8n-seg.pt`, trained `20` epochs at `640×640`, `batch=8`, `workers=0` on NVIDIA GeForce RTX 3050 A Laptop GPU (`4 GB` VRAM).
- **Weights:** `models/ceymo_yolo.pt` (copied from `runs/segment/outputs/train/road_markings/weights/best.pt`).
- **Held-out validation (`575` images, `931` instances):**
  - Box: `P = 0.922`, `R = 0.908`, **`mAP@50 = 0.958`**, `mAP@50–95 = 0.748`
  - Mask: `P = 0.904`, `R = 0.898`, **`mAP@50 = 0.947`**, `mAP@50–95 = 0.655`
  - Speed (RTX 3050): `3.2 ms/image` inference (`0.3 ms` preprocess, `2.7 ms` postprocess).

### Honest Real-Video Comparison (Synthetic Demo GPS Track)
Run on user-supplied night video (`data/raw/WhatsApp Video 2026-12-23 at 1.12.06 PM.mp4`, `720×1280` portrait, `29.97 fps`, `202.3 s`, `1,213` sampled frames, `roi_y_range: [0.36, 0.56]`) paired with a **clearly labelled synthetic demo GPS track** (`synthetic_demo_track_DO_NOT_USE_AS_EVIDENCE.csv` — Villupuram / TN-32 region):

| Method | Output folder | Missing marking frac | Median score range | Observation |
|---|---|---:|---:|---|
| Fallback v1 (global `L >= 185`) | `outputs/demo_synthetic_gps/` | `0.0000` | `0.2379 – 0.3679` | Caught lane lines, but flooded bright headlight pool on asphalt. |
| Fallback v2 (local contrast `L - blur(L)`) | `outputs/demo_fallback_v2/` | `0.0000` | `0.2174 – 0.3718` | Removed central headlight pool (`contrast` up to `0.27`), but still caught some lit roadside vegetation. |
| Trained `yolov8n-seg` (`ceymo_yolo.pt`) | `outputs/demo_yolo/` | `0.9636 – 1.0000` | `0.0000` | **Failure case (class/domain mismatch):** `road-marking-detection-hkcks` annotates symbols & transverse markings (`PC`, arrows, `JB`, `DM`, `BL`, `CL`, `SL`), **not** longitudinal continuous white/yellow lane edge lines or unlit night roads (`0` hits at `conf >= 0.05` on every 30th frame). |

### Pending Real-World Measurements
- **Real GPS-synced drive outputs:** *not yet measured* (demo runs above used a synthetic GPS track).
- **Repeat-pass stability (Spearman `ρ`, worst-10 overlap across 2–3 real drives):** *not yet measured*.
- **Human ranking evaluation (`human_rank.csv` vs `priority_rank`):** *not yet measured*.
- **Physical retroreflectivity correlation (`mcd/lx/m²`):** *not yet measured* (out of scope for this screening tool).

---

## 8. Feasibility
- **Hardware:** Runs offline on a standard laptop CPU (or faster with an entry-level `4 GB` laptop GPU). Data acquisition uses a consumer smartphone/dashcam and any free GPX logger app.
- **Cost:** Zero API costs; open Python stack only.
- **Operational fit:** Produces lightweight outputs (CSV, single HTML map, small JPEG snapshots) that require no cloud server or web app to inspect.
- **Path to deployment:** Collect paired real night drives with GPX tracks, train a dedicated longitudinal lane-line segmentation model (e.g. CULane/TuSimple-style or locally labelled Indian night frames), lock phone camera exposure where supported, and validate rankings against human reviewers (`python -m screener eval`).

---

## Setup and Run
```bat
cd /d D:\nhai
python -m pip install -r requirements.txt

python -m pytest -v
python -m screener info

python -m screener sync --video path\to\night_drive.mp4 --gps path\to\track.gpx --gps-offset 0.0 --out outputs\synced_frames.csv

python -m screener run --video path\to\night_drive.mp4 --gps path\to\track.gpx --mode fallback --output-dir outputs

python -m screener compare --inputs outputs\pass1\ranked_segments.csv outputs\pass2\ranked_segments.csv

python -m screener eval --ranked outputs\ranked_segments.csv --human path\to\human_rank.csv --out outputs\results.md
```

To train your own Ultralytics model offline from a local YOLO-format `data.yaml`:
```bat
python train.py --data data\raw\data.yaml --base-model yolov8n-seg.pt --epochs 20 --imgsz 640 --batch 8 --workers 0 --device 0 --out models\ceymo_yolo.pt
```
*(Use `--workers 0` on Windows to avoid CUDA DataLoader paging errors. Adjust `detection.roi_y_range` in `config.yaml` for portrait vs. landscape dashcam framing.)*

---

## Limitations
- **Rain and wet asphalt:** Water creates mirror-like specular reflections that can trigger false detections and inflate apparent contrast.
- **Fog and haze:** Atmospheric scattering reduces contrast uniformly regardless of paint condition.
- **Glare:** Oncoming headlights, streetlights, and wet reflections saturate local pixels and confuse both thresholding and heuristic stud detection.
- **Curves and crests:** Sharp horizontal curves or hills move lane markings out of the fixed rectangular ROI.
- **Phone/dashcam auto-exposure:** Uncalibrated auto-exposure and tone mapping shift pixel luminance across frames, so scores cannot be compared as absolute photometric measurements.
- **Speed blur:** Higher speeds or low shutter speeds smear thin lines and small road studs across frames.
- **GPS error and sync offset:** Consumer phone GPS drift (~3–10 m) and clock skew can shift segment boundaries across repeat passes.
- **Heuristic stud detector:** Bright compact blobs near road edges (`heuristic_bright_blob`) can confuse small reflections, litter, or distant lights with road studs.
- **Fallback vegetation false positives:** Local-contrast thresholding (`L - blur(L)`) suppresses smooth headlight pools but can still pick up brightly lit roadside grass or curbs.
- **Dataset/class mismatch:** Public symbol-focused datasets like `road-marking-detection-hkcks` do not label continuous longitudinal lane lines, explaining the zero-recall failure on unlit highway lane lines above.

---

## Data and Credits
- **CeyMo** (Sri Lankan road-marking dataset): [github.com/oshadajay/CeyMo](https://github.com/oshadajay/CeyMo)
- **Roboflow Universe `road-marking-detection-hkcks` v1** (`CC BY 4.0`): [universe.roboflow.com/yolo-tpjvt/road-marking-detection-hkcks](https://universe.roboflow.com/yolo-tpjvt/road-marking-detection-hkcks)
- **Ultralytics YOLO**: [ultralytics.com](https://ultralytics.com)
- **ReflectAI** (6th NHAI Innovation Hackathon, Team CUTIEFR — credited for problem inspiration and factual comparison in [NOTES.md](NOTES.md); no code reused): [github.com/siddharth277/AI-Powered-Retroreflectivity-Measurement-System](https://github.com/siddharth277/AI-Powered-Retroreflectivity-Measurement-System)
- **RetroScan** (acknowledged reference project in the road-marking retroreflectivity screening domain).
- **Python libraries:** `opencv-python-headless`, `ultralytics`, `torch`, `torchvision`, `pandas`, `numpy`, `scipy`, `folium`, `PyYAML`, `pytest`.
