"""Classical OpenCV coin detection and classification baseline (Approach A).

Pipeline:
1. Preprocessing: grayscale, HSV conversion, Gaussian blur (9x9, sigma=2).
2. Detection: Hough Circle Transform (cv2.HoughCircles) + padding-border rejection.
3. Contour & Otsu check: local Otsu thresholding to compute contour circularity
   C = 4 * pi * A / P^2 (diagnostic and artifact filtering).
4. Feature extraction: pixel diameter (2*r), inner-disk HSV saturation (S_center),
   outer-ring HSV saturation (S_ring), and bimetallic contrast (S_ring - S_center).
5. Classification rules: calibrated strictly on data/roboflow_v1/train (never on
   valid or test).

Returns detections in the standard project format:
    {"label": str, "confidence": float, "box": [x1, y1, x2, y2], ...}
compatible with app/counting.py.
"""

from pathlib import Path

import cv2
import numpy as np

# Parameters calibrated ONLY on data/roboflow_v1/train (27 images, 165 boxes)
HOUGH_PARAMS = {
    "dp": 1.2,
    "minDist": 100,
    "param1": 100,
    "param2": 65,
    "minRadius": 38,
    "maxRadius": 160,
}

# HSV saturation thresholds calibrated on train medians:
#   Gold coins (10..200 millimes): S_center medians 234.5 .. 246.0
#   Silver coins (500 millimes, 1 dinar, 2 dinars): S_center medians 131.0 .. 148.0
#   Bimetallic (5 dinars): S_center median 23.0, S_ring median 95.0 (diff +72.0)
GOLD_SAT_THRESHOLD = 185.0
BIMETALLIC_DIFF_THRESHOLD = 30.0
BIMETALLIC_MAX_CENTER_SAT = 100.0
MIN_CENTER_BRIGHTNESS = 15.0  # Reject black padding edges (Fit 1024x1024)
MIN_CIRCULARITY = 0.20

# Median diameters (pixels in 1024x1024 space) measured on train ground truth
GOLD_DIAMETERS_PX = {
    "10_millimes": 114.0,
    "20_millimes": 124.8,
    "50_millimes": 158.5,
    "100_millimes": 161.0,
    "200_millimes": 170.2,
}

SILVER_DIAMETERS_PX = {
    "500_millimes": 139.0,
    "1_dinar": 149.5,
    "2_dinars": 163.0,
}


def fit_to_1024(img_bgr: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """Fit any input image into 1024x1024 with black padding (matching Roboflow export)."""
    h, w = img_bgr.shape[:2]
    if h == 1024 and w == 1024:
        return img_bgr, 1.0, 0, 0
    scale = min(1024.0 / w, 1024.0 / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((1024, 1024, 3), dtype=np.uint8)
    dx, dy = (1024 - nw) // 2, (1024 - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = resized
    return canvas, scale, dx, dy


def compute_roi_circularity(gray: np.ndarray, x: float, y: float, r: float) -> float:
    """Estimate contour circularity 4*pi*A/P^2 inside a candidate coin ROI using Otsu."""
    h, w = gray.shape[:2]
    x1, y1 = max(0, int(x - r)), max(0, int(y - r))
    x2, y2 = min(w, int(x + r)), min(h, int(y + r))
    roi = gray[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0

    best_circ = 0.0
    for thresh_flag in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        _, mask = cv2.threshold(roi, 0, 255, thresh_flag + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        perim = cv2.arcLength(largest, True)
        if perim > 0:
            circ = float(4.0 * np.pi * area / (perim * perim))
            best_circ = max(best_circ, min(circ, 1.0))
    return best_circ


def classify_coin(diameter_px: float, s_center: float, s_ring: float) -> str:
    """Classify one detected coin using train-calibrated HSV and diameter rules."""
    if (s_ring - s_center) > BIMETALLIC_DIFF_THRESHOLD and s_center < BIMETALLIC_MAX_CENTER_SAT:
        return "5_dinars"

    if s_center >= GOLD_SAT_THRESHOLD:
        return min(GOLD_DIAMETERS_PX, key=lambda lbl: abs(GOLD_DIAMETERS_PX[lbl] - diameter_px))

    return min(SILVER_DIAMETERS_PX, key=lambda lbl: abs(SILVER_DIAMETERS_PX[lbl] - diameter_px))


def detect_coins_opencv(img_bgr: np.ndarray) -> list[dict]:
    """Detect and classify coins in a BGR image using classical OpenCV."""
    canvas, scale, dx, dy = fit_to_1024(img_bgr)
    h, w = canvas.shape[:2]

    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (9, 9), 2)
    hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV)

    circles = cv2.HoughCircles(
        gray_blur,
        cv2.HOUGH_GRADIENT,
        dp=HOUGH_PARAMS["dp"],
        minDist=HOUGH_PARAMS["minDist"],
        param1=HOUGH_PARAMS["param1"],
        param2=HOUGH_PARAMS["param2"],
        minRadius=HOUGH_PARAMS["minRadius"],
        maxRadius=HOUGH_PARAMS["maxRadius"],
    )

    if circles is None:
        return []

    yy, xx = np.ogrid[:h, :w]
    detections = []

    for x, y, r in circles[0]:
        cx = int(np.clip(round(x), 0, w - 1))
        cy = int(np.clip(round(y), 0, h - 1))
        if float(canvas[cy, cx].mean()) < MIN_CENTER_BRIGHTNESS:
            continue

        circularity = compute_roi_circularity(gray_blur, x, y, r)
        if circularity < MIN_CIRCULARITY:
            continue

        dist = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
        mask_center = dist <= 0.50 * r
        mask_ring = (dist >= 0.62 * r) & (dist <= 0.88 * r)
        s_center = float(np.median(hsv[:, :, 1][mask_center])) if mask_center.any() else 0.0
        s_ring = float(np.median(hsv[:, :, 1][mask_ring])) if mask_ring.any() else s_center

        diameter_px = 2.0 * float(r)
        label = classify_coin(diameter_px, s_center, s_ring)

        # Map box back to original image coordinates
        x1 = (float(x - r) - dx) / scale
        y1 = (float(y - r) - dy) / scale
        x2 = (float(x + r) - dx) / scale
        y2 = (float(y + r) - dy) / scale

        detections.append({
            "label": label,
            "confidence": round(min(circularity, 1.0), 4),
            "box": [x1, y1, x2, y2],
            "diameter_px": round(diameter_px, 1),
            "s_center": round(s_center, 1),
            "s_ring": round(s_ring, 1),
            "circularity": round(circularity, 3),
        })

    return detections


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
    from counting import count_coins, format_tnd

    sample = sorted((Path(__file__).resolve().parent.parent / "data" / "roboflow_v1" / "valid" / "images").glob("*"))[0]
    img = cv2.imread(str(sample))
    dets = detect_coins_opencv(img)
    res = count_coins(dets)
    print("Image:", sample.name)
    for d in dets:
        print(f"  {d['label']:14s} d={d['diameter_px']} S_c={d['s_center']} S_r={d['s_ring']} circ={d['circularity']}")
    print("Total:", format_tnd(res["total_millimes"]), "TND | Coins:", res["n_coins"])
