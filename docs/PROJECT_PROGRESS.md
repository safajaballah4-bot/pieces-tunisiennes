# Project Progress — Phases & Milestones

Last updated: 2026-12-10

| Phase | Description | Status | Key Outputs / Evidence |
|---|---|---|---|
| **1. Project definition** | Problem scope, 9 classes, integer-millimes spec, GitHub repo setup | **Done** | `docs/PROJECT_BRIEF.md`, `.gitignore` |
| **2. Data analysis** | Reference diameters/metals from Cnumis; audit of 4 public Roboflow datasets | **Done** *(BCT check pending)* | `docs/coins_reference.csv`, `docs/classes.csv`, `docs/dataset_roboflow.md` |
| **3. Collection & preparation** | Phone photos + permitted former-teammate photos; manual Roboflow annotation (`pieces-tunisiennes` v1, CC BY 4.0, 1024x1024 fit); frozen scene split | **Done** | `data/roboflow_v1/` (39 images, 263 boxes: 27 train / 7 valid / 5 test) |
| **4. OpenCV baseline (Approach A)** | Grayscale, Gaussian blur, `HoughCircles`, Otsu circularity, HSV + diameter rules calibrated on `train` only | **Done** | `classical_cv/opencv_baseline.py`, `classical_cv/evaluate_opencv.py` |
| **5. YOLO11n training (Approach B)** | Transfer learning on Colab T4 (`yolo11n_v1` 100 ep / stop 80 / best 50; `yolo11n_v2` 200 ep / stop 174 / best 74) | **Done** | `runs/yolo11n_v1/weights/best.pt`, `runs/yolo11n_v2/weights/best.pt` (5.6 MB each, gitignored) |
| **6. Evaluation & comparison** | Full metrics on frozen test set: overall & per-class P/R/F1/mAP, confusion matrices, counting & financial metrics, 3-way comparison | **Done** | `app/evaluate_final.py`, `app/evaluate_phase6.py`, `docs/final_results.md`, `results/*.csv`, `results/*.png` |
| **7. Counting module & thresholds** | Integer-millimes module + unit tests; threshold fix on validation (`conf=0.05, agnostic_nms=True`, replacing flawed `conf=0.03`) | **Done** | `app/counting.py`, `app/test_counting.py` (5/5 tests pass), `docs/test_ground_truth.md`, `docs/results_test_v2.md` |
| **8. Streamlit app** | Local GUI with EXIF fix, confidence slider (default `0.05`), `agnostic_nms=True`, counts table, `Total (TND)` | **Done** | `app/app.py`, `app/predict_one.py` |
| **9. Testing & docs sync** | Live browser smoke test on validation photo; sync `PROJECT_*` docs, `README.md`, `requirements.txt` | **Done** | Verified at `http://localhost:8501` (`9` coins, `1.670` TND); `docs/PROJECT_*.md` |
| **10. Deliverables** | French Word report, 14-slide French PowerPoint, oral defense Q&A, professor message, final number audit | **In progress** | Remaining priority for 11/12/2026 |
| **Optional Approach C** | YOLO + CNN two-stage classifier | **Cut** | Out of scope due to deadline; listed in future work |

---

## Chronological Notes & Fixes Recorded
- **Threshold rule correction (Phase 7):** Initial validation rule minimizing mean total error selected `conf=0.03` without agnostic NMS (~19 boxes for 9 coins, where false boxes masked missed value). Replaced **on validation before any test run** with `agnostic_nms=True, conf=0.05, imgsz=1024` (validation Count MAE `0.00`, 3 false boxes across 7 images).
- **App fix:** Fixed paste `IndentationError` in `app/app.py` and updated final metric label to `"Total (TND)"` (commit `cdbea35`).
- **Colab issues resolved:** Direct zip upload after `drive.mount` failure; `unzip -o -q` to avoid overwrite hang; `pip install pyyaml`.
