import sys
import glob
import cv2
from ultralytics import YOLO
from counting import count_coins, format_tnd

MODEL_PATH = r"runs\yolo11n_v2\weights\best.pt"
CONF = 0.05
AGNOSTIC_NMS = True
IMGSZ = 1024

if len(sys.argv) > 1:
    path = sys.argv[1]
else:
    path = sorted(glob.glob(r"data\roboflow_v1\valid\images\*"))[0]

model = YOLO(MODEL_PATH)
r = model.predict(path, imgsz=IMGSZ, conf=CONF,
                  agnostic_nms=AGNOSTIC_NMS, verbose=False)[0]

detections = []
for cls, conf, box in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy.tolist()):
    detections.append({
        "label": model.names[int(cls)],
        "confidence": float(conf),
        "box": [float(v) for v in box],
    })

result = count_coins(detections)

print("Image:", path)
for d in detections:
    print("  ", d["label"], round(d["confidence"], 2))
print("Result from counting.py:", result)
print("Total:", format_tnd(result["total_millimes"]))

cv2.imwrite(r"runs\demo_predict_one.jpg", r.plot())
print("Annotated image saved to runs\\demo_predict_one.jpg")