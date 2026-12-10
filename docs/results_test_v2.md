# Test results - YOLO11n v2 (first and only test evaluation so far)

Date: 10/12/2026. Model: yolo11n_v2 best.pt (174 epochs, imgsz 1024, batch 8).
Settings chosen on the validation images only, before any test result.

| Configuration | Mean total error (millimes) | Count MAE | Exact totals |
|---|---|---|---|
| PRIMARY: agnostic_nms=True, conf=0.05 | 4696 | 1.2 | 0/5 |
| SECONDARY: agnostic_nms=False, conf=0.03 | 6964 | 7.0 | 0/5 |

Detection on test (default thresholds): P=0.287, R=0.511,
mAP50=0.508, mAP50-95=0.253 (35 instances, 5 images).

Primary predicted totals vs true totals:
- IMG20261203230202: 1190 vs 3880
- IMG20261203230216: 1760 vs 3880
- IMG20261203230226: 750 vs 3880
- IMG20261203230234: 1240 vs 3880
- Tunisia.jpg: 19400 vs 6500

Observations:
- Phone photos: total underestimated by about 2650 millimes on average.
- Tunisia.jpg: strong overestimate (3 unlabeled coins, possibly wrong boxes).
- Validation: mAP50 0.625, mAP50-95 0.336 (v1: 0.589 / 0.335).
- The original threshold rule (smallest total error) was flawed: it chose
  conf 0.03 with about 19 boxes per image. It was replaced by agnostic_nms
  with conf 0.05 on validation, before any test result.
- Probable cause: very little background variety in training (hypothesis).