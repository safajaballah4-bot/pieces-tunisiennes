# Project State — Current Snapshot

Last updated: 2026-12-10  
Main branch: `main` (clean working tree after this docs update)

---

## 1. Frozen Dataset Split (`data/roboflow_v1/`, 39 images, 263 boxes)

| Split | Images | Boxes | Composition & Notes |
|---|---:|---:|---|
| **Train** | 27 | 165 | 17 `scene03` jpgs, 3 `scene03` PNGs, 1 `tunisian-dinar-coins-1-1024x538` PNG, 6 `5_dinars` close-up/pile images. Contains all 9 classes (`10_millimes`: 17, `20_millimes`: 16, `50_millimes`: 19, `100_millimes`: 17, `200_millimes`: 18, `500_millimes`: 19, `1_dinar`: 30, `2_dinars`: 18, `5_dinars`: 11). |
| **Valid** | 7 | 63 | 7 `scene01` phone photos (`IMG20261203202048`–`202141`). **0 `5_dinars` instances** (`10`: 7, `20`: 7, `50`: 7, `100`: 7, `200`: 7, `500`: 14, `1_dinar`: 8, `2_dinars`: 6). |
| **Test** | 5 | 35 | 4 `scene02` phone photos (`IMG20261203230202, 230216, 230226, 230234`, 8 coins = `3880` millimes each) + `Tunisia.jpg` (3 labeled coins = `6500` millimes; 3 out-of-scope coins unlabeled). Total: 35 coins (`5_dinars`: 1 instance only). |

---

## 2. Frozen Inference & Evaluation Configuration

- **Main model:** `runs/yolo11n_v2/weights/best.pt` (5.61 MB; selected over `v1` on validation `mAP50`: `0.625` vs `0.589` before looking at test).
- **YOLO frozen parameters:** `conf=0.05`, `agnostic_nms=True`, `imgsz=1024`, IoU matching threshold `0.50`.
- **OpenCV baseline parameters (calibrated on `train` only):** `HoughCircles(dp=1.2, minDist=100, param1=100, param2=65, minRadius=38, maxRadius=160)`, `S_center >= 185` (gold vs silver), `S_ring - S_center > 30` & `S_center < 100` (`5_dinars`), nearest `train` median pixel diameter within color group.

---

## 3. Verified Results Summary

### 3.1 Validation Set (7 images, 63 coins)
- **`yolo11n_v1`:** `val()` `P=0.468`, `R=0.616`, `mAP50=0.589`, `mAP50-95=0.335`. At `conf=0.05, agnostic_nms=True`: found `60/63`, correct class `30/63`, false boxes `6`, Count MAE `0.71`, mean total error `3149` millimes, exact totals `0/7`, `190 ms/img` (`docs/final_results.md`).
- **`yolo11n_v2`:** `val()` `P=0.777`, `R=0.466`, `mAP50=0.625`, `mAP50-95=0.336`. At `conf=0.05, agnostic_nms=True`: found `60/63`, correct class `30/63` (48%), false boxes `3`, Count MAE `0.00`, mean total error `3001` millimes, exact totals `0/7`, `151 ms/img` (`docs/final_results.md`).
- **`opencv_baseline`:** found `49/63` (77.78%), correct class `15/63` (23.81%), false boxes `8`, Count MAE `0.86`, exact counts `4/7` (57.14%), mean total error `1975.71` millimes, exact totals `0/7`, `104.8 ms/img` (`results/valid_per_image_opencv.csv`).

### 3.2 Frozen Test Set (5 images, 35 coins — `results/test_comparison_all_methods.csv`)

| Method | Size (MB) | `ms/img` (CPU) | `mAP50` | `mAP50-95` | Found (`IoU>=0.5`) | Correct Class (GT) | False Boxes | Micro P / R / F1 | Count MAE | Exact Count | Financial MAE (millimes) | Exact Total |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **OpenCV (Approach A)** | 0.00 | 156.67 | — | — | 12 / 35 (34.3%) | 1 / 35 (2.9%) | 17 | 0.0345 / 0.0286 / 0.0312 | 2.40 | 0/5 (0%) | 3158.0 | 0/5 (0%) |
| **YOLO11n v1 (baseline)** | 5.60 | 214.92* | 0.2931 | 0.1114 | 27 / 35 (77.1%) | 6 / 35 (17.1%) | 13 | 0.1500 / 0.1714 / 0.1600 | 1.00 | 2/5 (40%) | 5876.0 | 0/5 (0%) |
| **YOLO11n v2 (main)** | 5.61 | 200.57* | **0.5085** | **0.2529** | **28 / 35 (80.0%)** | **12 / 35 (34.3%)** | **9** | **0.3243 / 0.3429 / 0.3333** | 1.20 | 2/5 (40%) | 4696.0 | 0/5 (0%) |

*\*Note: `docs/final_results.md` measured `168 ms/img` (v1) and `153 ms/img` (v2) after warmup; `results/test_comparison_all_methods.csv` includes cold first-image CPU inference (`214.92` and `200.57 ms/img`).*

### 3.3 Key Per-Class Observations (`yolo11n_v2` on test, `results/test_per_class_v2.csv`)
- Best recognized: `100_millimes` (`3/4`, `op_F1=0.7500`, `mAP50=0.7525`), `500_millimes` (`3/5`, `op_F1=0.4615`), `10_millimes` (`2/4`, `op_F1=0.4000`), `50_millimes` (`2/4`, `op_F1=0.3333`).
- `5_dinars`: `1/1` (`Tunisia.jpg`, anecdotal single test instance; 2 false positives including 1 on `1_dinar` and 1 on background/unlabeled coin).
- Main failure confusions at `conf=0.05`: `1_dinar` (`5/5` localized, `0/5` correct — 4 predicted as `500_millimes`, 1 as `5_dinars`); `2_dinars` (`4/4` localized, `0/4` correct — 3 predicted as `20_millimes`, 1 as `500_millimes`); `200_millimes` (`3/4` localized, `0/4` correct — 2 predicted as `50_millimes`, 1 as `100_millimes`).

---

## 4. Known Limitations (Must Be Stated Honestly)
1. Tiny dataset (`39` images, `263` boxes total) with `17` near-duplicate `scene03` training images on one dark-blue background.
2. Only `5` test images (`4` near-identical `scene02` images + `Tunisia.jpg` with `3` unlabeled out-of-scope coins and only `1` `5_dinars` instance): test metrics are indicative only.
3. Same physical coins appear across splits (generalization to unseen coin wear/designs is unproven).
4. `0` `5_dinars` instances in validation; `5_dinars` training photos are mainly close-ups/piles.
5. `1_dinar` labels in `scene03` were not individually re-audited; some photos were shared with permission by a former team member.
6. Validation metrics are optimistic because `best.pt` and `conf=0.05` were chosen on validation.
7. BCT official circulation confirmation (`bct.gov.tn`) remains pending.
8. Approach C (second-stage CNN classifier) was cut for time.

---

## 5. Open Items (Remaining for Defense on 11/12/2026)
- [ ] Populate French Word report (`Rapport_Pieces_Tunisiennes.docx`) with traceable metrics and honest limitations.
- [ ] Update 14-slide French PowerPoint (`Presentation_Pieces_Tunisiennes.pptx`) with real app screenshots and result figures.
- [ ] Prepare oral defense Q&A and rehearse live Streamlit demo on 2–3 **validation** images only.
- [ ] Send professor message clarifying solo execution + permitted shared photos.
- [ ] Final traceability audit across report and slides.
