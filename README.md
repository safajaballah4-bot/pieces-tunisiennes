# pieces-tunisiennes

Tunisian Coins Automatic Detection, Recognition, Sorting and Counting Using Computer Vision (YOLO11n + Classical OpenCV Baseline + Streamlit GUI).

## Scope (9 classes, integer millimes)
`10_millimes`, `20_millimes`, `50_millimes`, `100_millimes`, `200_millimes`, `500_millimes`, `1_dinar`, `2_dinars`, `5_dinars` (see [docs/classes.csv](docs/classes.csv)). Out of scope: 1, 2, 5 millimes coins, banknotes, video.

## Repository Structure
- `app/`: Streamlit app (`app.py`), integer-millimes counting (`counting.py`, `test_counting.py`), single-image CLI (`predict_one.py`), and YOLO evaluation scripts (`evaluate_final.py`, `evaluate_phase6.py`).
- `classical_cv/`: Classical OpenCV baseline (`opencv_baseline.py`, `evaluate_opencv.py`) calibrated strictly on `train`.
- `results/`: Frozen test-set CSV tables and PNG charts (no photos or model weights).
- `docs/`: Project brief, progress, state, class definitions, Cnumis reference, ground truth, and evaluation summaries.
- `data/`, `runs/`, `*.pt`: Excluded from Git via `.gitignore`.

## Quick Start (Windows PowerShell)
```powershell
.\.venv\Scripts\python.exe app\test_counting.py
.\.venv\Scripts\streamlit.exe run app\app.py
```

## Main Test Results (5 frozen test images, 35 coins)
- **OpenCV baseline (Approach A):** 12/35 localized (`IoU >= 0.5`), 1/35 correct class (`2.86%`), micro F1 `0.0312`.
- **YOLO11n v1 (baseline):** 27/35 localized, 6/35 correct class (`17.14%`), `mAP50 = 0.2931`, micro F1 `0.1600`.
- **YOLO11n v2 (main model, `conf=0.05`, `agnostic_nms=True`):** 28/35 localized (`80.0%`), 12/35 correct class (`34.29%`), `mAP50 = 0.5085`, micro F1 `0.3333`, model size `5.61 MB`.
