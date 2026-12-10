from collections import Counter
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "roboflow_v1"
VALUES = {"10_millimes": 10, "20_millimes": 20, "50_millimes": 50,
          "100_millimes": 100, "200_millimes": 200, "500_millimes": 500,
          "1_dinar": 1000, "2_dinars": 2000, "5_dinars": 5000}
CONF, AGNOSTIC, IMGSZ = 0.05, True, 1024

d = yaml.safe_load(open(DATA / "data.yaml", encoding="utf-8"))
names = d["names"]
d["path"] = str(DATA)
d["train"], d["val"], d["test"] = "train/images", "valid/images", "test/images"
yaml_path = ROOT / "data" / "data_local.yaml"
with open(yaml_path, "w", encoding="utf-8") as f:
    yaml.safe_dump(d, f, sort_keys=False)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0


def read_gt(img_path):
    h, w = cv2.imread(str(img_path)).shape[:2]
    lab = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
    out = []
    for line in open(lab):
        if line.strip():
            c, x, y, bw, bh = line.split()
            x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
            out.append((names[int(c)], [x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2]))
    return out


lines = ["# Final results (computed by app/evaluate_final.py)", "",
         f"Frozen settings: agnostic_nms={AGNOSTIC}, conf={CONF}, imgsz={IMGSZ}.",
         "Speed measured on the student's PC (CPU).", ""]

for model_name in ["yolo11n_v1", "yolo11n_v2"]:
    weights = ROOT / "runs" / model_name / "weights" / "best.pt"
    model = YOLO(str(weights))
    size_mb = weights.stat().st_size / 1e6
    for split, folder in [("val", "valid"), ("test", "test")]:
        r = model.val(data=str(yaml_path), split=split, imgsz=IMGSZ, plots=False,
                      verbose=False, project=str(ROOT / "runs" / "eval_tmp"),
                      name="tmp", exist_ok=True)
        imgs = sorted((DATA / folder / "images").glob("*"))
        n_gt = n_found = n_ok = n_false = 0
        count_err, total_err, exact, ms = [], [], 0, []
        per_tot, per_ok = Counter(), Counter()
        for p in imgs:
            res = model.predict(str(p), imgsz=IMGSZ, conf=CONF,
                                agnostic_nms=AGNOSTIC, verbose=False)[0]
            ms.append(res.speed["inference"])
            preds = [(model.names[int(c)], b) for c, b in zip(res.boxes.cls, res.boxes.xyxy.tolist())]
            gts = read_gt(p)
            used = set()
            for label, box in gts:
                per_tot[label] += 1
                best, bi = 0.0, None
                for i, (pl, pb) in enumerate(preds):
                    if i not in used and iou(box, pb) > best:
                        best, bi = iou(box, pb), i
                if bi is not None and best >= 0.5:
                    used.add(bi)
                    n_found += 1
                    if preds[bi][0] == label:
                        n_ok += 1
                        per_ok[label] += 1
            n_gt += len(gts)
            n_false += len(preds) - len(used)
            pt = sum(VALUES[l] for l, _ in preds)
            gt_t = sum(VALUES[l] for l, _ in gts)
            count_err.append(abs(len(preds) - len(gts)))
            total_err.append(abs(pt - gt_t))
            exact += (pt == gt_t)
        k = len(imgs)
        lines.append(f"## {model_name} on {folder} ({k} images, {n_gt} coins), size {size_mb:.1f} MB")
        lines.append(f"- Default thresholds: P={r.box.mp:.3f} R={r.box.mr:.3f} "
                     f"mAP50={r.box.map50:.3f} mAP50-95={r.box.map:.3f}")
        lines.append(f"- conf {CONF}: coins found {n_found}/{n_gt}, correct name {n_ok}/{n_gt}, "
                     f"false boxes {n_false}")
        lines.append(f"- Count MAE {sum(count_err)/k:.2f}, mean total error "
                     f"{sum(total_err)/k:.0f} millimes, exact totals {exact}/{k}, "
                     f"{sum(ms)/k:.0f} ms/image")
        lines.append("- Per coin (correct/total): " +
                     ", ".join(f"{l} {per_ok[l]}/{per_tot[l]}" for l in sorted(per_tot, key=lambda x: VALUES[x])))
        lines.append("")

text = "\n".join(lines)
print(text)
(ROOT / "docs" / "final_results.md").write_text(text, encoding="utf-8")
print("Saved to docs\\final_results.md")