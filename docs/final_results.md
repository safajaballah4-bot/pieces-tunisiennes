# Final results (computed by app/evaluate_final.py)

Frozen settings: agnostic_nms=True, conf=0.05, imgsz=1024.
Speed measured on the student's PC (CPU).

## yolo11n_v1 on valid (7 images, 63 coins), size 5.6 MB
- Default thresholds: P=0.468 R=0.616 mAP50=0.589 mAP50-95=0.335
- conf 0.05: coins found 60/63, correct name 30/63, false boxes 6
- Count MAE 0.71, mean total error 3149 millimes, exact totals 0/7, 190 ms/image
- Per coin (correct/total): 10_millimes 0/7, 20_millimes 4/7, 50_millimes 7/7, 100_millimes 0/7, 200_millimes 7/7, 500_millimes 9/14, 1_dinar 3/8, 2_dinars 0/6

## yolo11n_v1 on test (5 images, 35 coins), size 5.6 MB
- Default thresholds: P=0.174 R=0.406 mAP50=0.293 mAP50-95=0.111
- conf 0.05: coins found 27/35, correct name 6/35, false boxes 13
- Count MAE 1.00, mean total error 5876 millimes, exact totals 0/5, 168 ms/image
- Per coin (correct/total): 10_millimes 0/4, 20_millimes 1/4, 50_millimes 1/4, 100_millimes 0/4, 200_millimes 0/4, 500_millimes 3/5, 1_dinar 0/5, 2_dinars 0/4, 5_dinars 1/1

## yolo11n_v2 on valid (7 images, 63 coins), size 5.6 MB
- Default thresholds: P=0.777 R=0.466 mAP50=0.625 mAP50-95=0.336
- conf 0.05: coins found 60/63, correct name 30/63, false boxes 3
- Count MAE 0.00, mean total error 3001 millimes, exact totals 0/7, 151 ms/image
- Per coin (correct/total): 10_millimes 3/7, 20_millimes 4/7, 50_millimes 5/7, 100_millimes 6/7, 200_millimes 7/7, 500_millimes 4/14, 1_dinar 1/8, 2_dinars 0/6

## yolo11n_v2 on test (5 images, 35 coins), size 5.6 MB
- Default thresholds: P=0.287 R=0.511 mAP50=0.508 mAP50-95=0.253
- conf 0.05: coins found 28/35, correct name 12/35, false boxes 9
- Count MAE 1.20, mean total error 4696 millimes, exact totals 0/5, 153 ms/image
- Per coin (correct/total): 10_millimes 2/4, 20_millimes 1/4, 50_millimes 2/4, 100_millimes 3/4, 200_millimes 0/4, 500_millimes 3/5, 1_dinar 0/5, 2_dinars 0/4, 5_dinars 1/1
