# Project Brief — Tunisian Coins Detection, Recognition, Sorting and Counting

**Student:** Safa Jaballah (working alone)  
**Deadline:** 11/12/2026  
**Repository:** `https://github.com/safajaballah4-bot/pieces-tunisiennes` (Public)  
**Environment:** Windows (French locale), PowerShell, VS Code, Python 3.11 (`.venv`), Google Colab (free T4 GPU for training)

---

## 1. Problem Statement

Counting a pile of Tunisian coins by hand is slow and error-prone. Automated recognition is challenging because several denominations share similar colors, diameters, and edge profiles:
- `50_millimes` vs `100_millimes` (both gold, ~24.5–25.0 mm vs ~26.0–27.0 mm)
- `100_millimes` vs `200_millimes` (both gold, ~26.0–27.0 mm vs 29.2 mm)
- `10_millimes` vs `20_millimes` (both gold, 18.5 mm vs 22.0 mm)
- `1_dinar` vs `2_dinars` (both silver, 27.5 mm vs 29.4 mm)
- `500_millimes` vs `1_dinar` (both silver, three commemorative/regular designs)

**System goal:** Given one photo containing several Tunisian coins:
1. Localize every coin with a bounding box,
2. Classify its denomination,
3. Count coins per denomination,
4. Compute the total value in integer millimes and format it in TND (`1 TND = 1000 millimes`),
5. Display the annotated image, counts table, coin count, and total in a local Streamlit GUI.

---

## 2. Scope & Classes

**9 target classes** (defined in `docs/classes.csv`, matched by name in `data.yaml` and `app/counting.py`):

| Denomination | Label | Value (millimes) | Physical Reference (Cnumis) |
|---|---|---:|---|
| 10 millimes | `10_millimes` | 10 | 18.50 mm, gold (brass / plated steel) |
| 20 millimes | `20_millimes` | 20 | 22.00 mm, gold (brass / plated steel) |
| 50 millimes | `50_millimes` | 50 | 24.50–25.00 mm, gold |
| 100 millimes | `100_millimes` | 100 | 26.00–27.00 mm, gold |
| 200 millimes | `200_millimes` | 200 | 29.20 mm, gold, 13-sided |
| 500 millimes | `500_millimes` | 500 | 24.00 mm, silver, 3 designs |
| 1 dinar | `1_dinar` | 1000 | 27.50 mm, silver, 3 designs |
| 2 dinars | `2_dinars` | 2000 | 29.40 mm, silver, 13-sided |
| 5 dinars | `5_dinars` | 5000 | 29.00 mm, bimetallic (gold ring, silver center) |

*Note on ordering:* `docs/classes.csv` uses denomination order; Roboflow `data.yaml` uses alphabetical order (`100_millimes, 10_millimes, 1_dinar, 200_millimes, 20_millimes, 2_dinars, 500_millimes, 50_millimes, 5_dinars`). All code maps predictions by **class name** (`model.names[int(cls)]`), so ordering differences do not affect counting.

**Out of scope:** `1`, `2`, `5` millimes coins, banknotes, live video, public web hosting.

---

## 3. Planned Approaches

| Approach | Description | Status |
|---|---|---|
| **A — Classical OpenCV** | Grayscale + Gaussian blur + `HoughCircles` + Otsu contour circularity + HSV saturation & pixel diameter rules calibrated on `train` only | **Implemented & evaluated** (`classical_cv/`) |
| **B — YOLO11n Transfer Learning** | Fine-tuned `yolo11n.pt` (`v1` baseline 100 ep, `v2` main 200 ep, `imgsz=1024, batch=8`) | **Done — delivered system** (`app/app.py`) |
| **C — YOLO + CNN Crop Classifier** | Two-stage detector + crop classifier for look-alike coins | **Cut for lack of time** (future work) |

---

## 4. Strict Project Rules

1. **No invented numbers:** Every reported metric must come directly from a script output or saved file in `docs/` or `results/`.
2. **No test-set leakage:** Splits are frozen by scene (`train` / `valid` / `test`). Thresholds and OpenCV rules are calibrated strictly on `train` or `valid`, never on `test`. Never use `test` images for demos or tuning.
3. **Public repository hygiene:** Never commit `data/`, raw or annotated photos, `runs/`, or `*.pt` weights (`.gitignore` excludes `data/`, `runs/`, `*.pt`, `*.zip`, `.venv`). Always check `git status` before committing.
4. **Honest reporting:** Explicitly state all dataset, baseline, and evaluation limitations.
5. **Photo integrity:** Never alter or delete original student photos; keep EXIF handling non-destructive (`ImageOps.exif_transpose`).
6. **Credit:** Explicitly note photos shared with permission by a former team member (`6` single/pile `5_dinars` photos and `4` PNGs).
