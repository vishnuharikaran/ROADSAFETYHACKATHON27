# Notes on ReflectAI and Design Choices

Summary written from inspecting `github.com/siddharth277/AI-Powered-Retroreflectivity-Measurement-System` (6th NHAI Innovation Hackathon, Team CUTIEFR). No code from ReflectAI is reused in this repository.

## ReflectAI Pipeline (as implemented)
1. **Preprocessing (`src/preprocessing/enhance.py`):** Applies CLAHE on the LAB lightness channel, conditional gamma lookup (night), a Dark Channel Prior dehaze approximation (fog), highlight inpainting (wet), and Gaussian smoothing.
2. **Detection (`reflectai_demo_groq.py`):** Runs stock COCO `yolov8n.pt` and remaps six unrelated COCO classes (e.g. person, car, bus, truck, traffic light, stop sign) onto road-element names. When no remapped class appears, it falls back to four fixed bounding-box regions with random confidence values.
3. **RA Prediction (`reflectai_demo_groq.py`):** Estimates retroreflectivity from ROI mean pixel brightness scaled by a manual environment multiplier plus Gaussian noise. A separate EfficientNet-B4 + Gradient Boosting + Isotonic Regression module exists in `src/models/feature_extractor.py`, but the Streamlit app never imports it and no trained weights are included.
4. **Maintenance Report (`src/agents/maintenance_agent_groq.py`):** Runs four fixed local template functions (analysis, hardcoded tier priorities, default quantity-1 costs, and a text work order) and sends the combined text to Groq (`llama-3.1-8b-instant`) for a single plain-language rewrite. No LLM tool-calling loop is executed.

## Key Limitations Observed
- **Not real retroreflectivity:** Pixel brightness from an uncalibrated camera cannot yield physical `mcd/lx/m²` values or IRC 67/35 compliance verdicts.
- **Single-image input & manual multipliers:** Conditions are selected by hand in a UI sidebar rather than measured from continuous night video under headlights.
- **Proxy detections:** Stock COCO weights do not detect Indian lane markings or road studs; fallback boxes sit at fixed frame coordinates.
- **Static GPS and cost templates:** No real GPS track ingestion, no repeat-drive stability testing, and cost/work-order templates do not adapt cleanly to actual detections (e.g. Tier 2 due dates match Tier 1).
- **External API dependency:** Requires a Groq API key for the summary rewrite step.

## What Night Road Visibility Screener Does Differently
- **Relative screening only:** Outputs unitless relative visibility scores and repair priority ranks — never `mcd/lx/m²` values, IRC compliance verdicts, or repair costs.
- **Continuous night video + real GPS sync:** Samples frames from headlight-illuminated night drive videos, aligns them to GPX/CSV tracks with a configurable time offset, and aggregates scores per 100 m road segment.
- **No manual condition multipliers:** Evaluates each frame directly from the local contrast between detected markings and neighboring asphalt plus line continuity, and logs camera exposure assumptions explicitly.
- **Purpose-built detection path:** Uses an Ultralytics model fine-tuned on CeyMo lane markings (`train.py`) with a transparent OpenCV thresholding fallback, plus a clearly labelled heuristic detector for bright compact studs/reflectors near road edges.
- **Repeat-pass stability:** Compares 2–3 drives of the same route by segment using Spearman rank correlation and overlap of the worst 10 segments.
- **Fully offline, no paid APIs:** Runs locally with open Python libraries and reports limitations and failure cases honestly.
