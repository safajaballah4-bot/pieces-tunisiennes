from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

from counting import count_coins, format_tnd

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "runs" / "yolo11n_v2" / "weights" / "best.pt"
IMGSZ = 1024


@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


st.title("Tunisian coins: detection and counting")
st.warning(
    "Prototype trained on a very small dataset (27 training images). "
    "It finds coins well but often confuses similar denominations."
)

conf = st.slider("Confidence threshold", 0.01, 0.90, 0.05, 0.01)
file = st.file_uploader("Upload a photo of coins", type=["jpg", "jpeg", "png"])

if file is not None:
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    model = load_model()
    r = model.predict(bgr, imgsz=IMGSZ, conf=conf,
                      agnostic_nms=True, verbose=False)[0]

    detections = []
    for cls, c, box in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy.tolist()):
        detections.append({
            "label": model.names[int(cls)],
            "confidence": float(c),
            "box": [float(v) for v in box],
        })
    result = count_coins(detections)

    st.image(cv2.cvtColor(r.plot(), cv2.COLOR_BGR2RGB),
             caption="Detected coins", use_container_width=True)

    rows = []
    for label, n in result["counts"].items():
        if n > 0:
            rows.append({
                "Coin": label,
                "Count": n,
                "Subtotal (millimes)": result["subtotals_millimes"].get(label, 0),
            })
    st.subheader("Counts")
    st.table(rows)
    st.metric("Number of coins", result["n_coins"])
    st.metric("Total (TND)", format_tnd(result["total_millimes"]))