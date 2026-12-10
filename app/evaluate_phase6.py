"""Phase 6 complete evaluation on the frozen test set (yolo11n_v1 vs yolo11n_v2).

Uses the frozen operating parameters chosen on validation in Phase 7:
    conf=0.05, agnostic_nms=True, imgsz=1024, IoU matching threshold=0.5.
Also runs Ultralytics val() on the test split for mAP50 and mAP50-95 (overall and per class).
Saves CSV tables and PNG charts (no coin photos) to results/, and annotated test images
to runs/test_annotated_v2/ (gitignored) for local error analysis.
"""

from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO

from counting import COIN_VALUES, count_coins

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "roboflow_v1"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CLASSES = list(COIN_VALUES.keys())  # Ordered from docs/classes.csv
CONF = 0.05
AGNOSTIC_NMS = True
IMGSZ = 1024
IOU_MATCH = 0.50


def ensure_local_yaml() -> Path:
    d = yaml.safe_load((DATA / "data.yaml").read_text(encoding="utf-8"))
    d["path"] = str(DATA)
    d["train"] = "train/images"
    d["val"] = "valid/images"
    d["test"] = "test/images"
    yaml_path = ROOT / "data" / "data_local.yaml"
    yaml_path.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    return yaml_path


def compute_iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def read_gt(img_path: Path, names: dict[int, str] | list[str]) -> list[tuple[str, list[float]]]:
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    lab_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
    gts = []
    for line in lab_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cls_id, xc, yc, bw, bh = line.split()
        xc, yc, bw, bh = float(xc) * w, float(yc) * h, float(bw) * w, float(bh) * h
        gts.append((names[int(cls_id)], [xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2]))
    return gts


def match_predictions(
    gts: list[tuple[str, list[float]]],
    preds: list[dict],
    iou_thresh: float = IOU_MATCH,
) -> tuple[list[tuple[int, int, float]], set[int], set[int]]:
    """Greedy 1-to-1 matching by descending IoU >= iou_thresh."""
    pairs = []
    for gi, (_, gbox) in enumerate(gts):
        for pi, pred in enumerate(preds):
            score = compute_iou(gbox, pred["box"])
            if score >= iou_thresh:
                pairs.append((score, gi, pi))
    pairs.sort(reverse=True, key=lambda x: x[0])

    matched = []
    used_g, used_p = set(), set()
    for score, gi, pi in pairs:
        if gi not in used_g and pi not in used_p:
            used_g.add(gi)
            used_p.add(pi)
            matched.append((gi, pi, score))
    return matched, used_g, used_p


def evaluate_model(model_name: str, yaml_path: Path) -> dict:
    weights = ROOT / "runs" / model_name / "weights" / "best.pt"
    model = YOLO(str(weights))
    size_mb = weights.stat().st_size / 1e6

    # 1. Standard Ultralytics test evaluation (mAP50, mAP50-95, optimal-F1 P/R/F1)
    val_res = model.val(
        data=str(yaml_path),
        split="test",
        imgsz=IMGSZ,
        plots=False,
        verbose=False,
        project=str(ROOT / "runs" / "eval_tmp"),
        name=f"phase6_{model_name}",
        exist_ok=True,
    )
    name_to_val = {}
    for pos, cls_idx in enumerate(val_res.box.ap_class_index):
        cls_name = model.names[int(cls_idx)]
        name_to_val[cls_name] = {
            "val_P": float(val_res.box.p[pos]),
            "val_R": float(val_res.box.r[pos]),
            "val_F1": float(val_res.box.f1[pos]),
            "val_mAP50": float(val_res.box.ap50[pos]),
            "val_mAP50_95": float(val_res.box.ap[pos]),
        }

    # 2. Frozen operating-point evaluation (conf=0.05, agnostic_nms=True, IoU>=0.5)
    labels_cm = CLASSES + ["background"]
    idx_cm = {lbl: i for i, lbl in enumerate(labels_cm)}
    cm = np.zeros((len(labels_cm), len(labels_cm)), dtype=int)  # rows=True, cols=Predicted

    test_imgs = sorted((DATA / "test" / "images").glob("*"))
    per_image_rows = []
    loc_found_per_cls = Counter()
    gt_per_cls = Counter()

    annot_dir = ROOT / "runs" / f"test_annotated_{model_name}"
    annot_dir.mkdir(parents=True, exist_ok=True)

    for img_path in test_imgs:
        res = model.predict(
            str(img_path),
            imgsz=IMGSZ,
            conf=CONF,
            agnostic_nms=AGNOSTIC_NMS,
            verbose=False,
        )[0]
        cv2.imwrite(str(annot_dir / f"{img_path.stem}_pred.jpg"), res.plot())

        preds = [
            {
                "label": model.names[int(c)],
                "confidence": float(cf),
                "box": [float(v) for v in b],
            }
            for c, cf, b in zip(res.boxes.cls, res.boxes.conf, res.boxes.xyxy.tolist())
        ]
        gts = read_gt(img_path, model.names)

        # Counting & financial metrics via counting.py
        pred_summary = count_coins(preds)
        gt_dets = [{"label": lbl, "confidence": 1.0, "box": box} for lbl, box in gts]
        gt_summary = count_coins(gt_dets)

        matched, used_g, used_p = match_predictions(gts, preds, IOU_MATCH)
        img_ok = 0
        for gi, pi, _ in matched:
            g_lbl = gts[gi][0]
            p_lbl = preds[pi]["label"]
            gt_per_cls[g_lbl] += 1
            loc_found_per_cls[g_lbl] += 1
            cm[idx_cm[g_lbl], idx_cm[p_lbl]] += 1
            if g_lbl == p_lbl:
                img_ok += 1

        for gi, (g_lbl, _) in enumerate(gts):
            if gi not in used_g:
                gt_per_cls[g_lbl] += 1
                cm[idx_cm[g_lbl], idx_cm["background"]] += 1

        n_false = 0
        for pi, pred in enumerate(preds):
            if pi not in used_p:
                n_false += 1
                cm[idx_cm["background"], idx_cm[pred["label"]]] += 1

        count_err = abs(pred_summary["n_coins"] - gt_summary["n_coins"])
        total_err = abs(pred_summary["total_millimes"] - gt_summary["total_millimes"])

        per_image_rows.append({
            "model": model_name,
            "image": img_path.name.split("_jpg")[0],
            "gt_coins": gt_summary["n_coins"],
            "pred_coins": pred_summary["n_coins"],
            "count_abs_error": count_err,
            "exact_count": int(count_err == 0),
            "gt_total_millimes": gt_summary["total_millimes"],
            "pred_total_millimes": pred_summary["total_millimes"],
            "total_abs_error_millimes": total_err,
            "exact_total": int(total_err == 0),
            "found_iou05": len(matched),
            "correct_class": img_ok,
            "false_boxes": n_false,
            "inference_ms": round(float(res.speed["inference"]), 2),
        })

    # Per-class operating-point metrics from confusion matrix
    per_class_rows = []
    tp_sum = fp_sum = fn_sum = 0
    for c_lbl in CLASSES:
        ci = idx_cm[c_lbl]
        tp = int(cm[ci, ci])
        fp = int(cm[:, ci].sum() - tp)  # Other classes + background predicted as c_lbl
        fn = int(cm[ci, :].sum() - tp)  # GT c_lbl predicted as other classes or missed
        tp_sum += tp
        fp_sum += fp
        fn_sum += fn
        op_p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        op_r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        op_f1 = (2 * op_p * op_r / (op_p + op_r)) if (op_p + op_r) > 0 else 0.0

        vm = name_to_val.get(c_lbl, {"val_P": 0.0, "val_R": 0.0, "val_F1": 0.0, "val_mAP50": 0.0, "val_mAP50_95": 0.0})
        per_class_rows.append({
            "class": c_lbl,
            "value_millimes": COIN_VALUES[c_lbl],
            "gt_instances": int(gt_per_cls[c_lbl]),
            "found_iou05": int(loc_found_per_cls[c_lbl]),
            "op_TP": tp,
            "op_FP": fp,
            "op_FN": fn,
            "op_precision": round(op_p, 4),
            "op_recall": round(op_r, 4),
            "op_F1": round(op_f1, 4),
            "val_precision": round(vm["val_P"], 4),
            "val_recall": round(vm["val_R"], 4),
            "val_F1": round(vm["val_F1"], 4),
            "mAP50": round(vm["val_mAP50"], 4),
            "mAP50_95": round(vm["val_mAP50_95"], 4),
        })

    df_cls = pd.DataFrame(per_class_rows)
    df_img = pd.DataFrame(per_image_rows)

    micro_p = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0.0
    micro_r = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    # Normalized confusion matrix (row-normalized over GT; last row normalized over row sum)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    overall = {
        "model": model_name,
        "model_size_mb": round(size_mb, 2),
        "test_images": len(test_imgs),
        "gt_coins": int(df_img["gt_coins"].sum()),
        "val_precision": round(float(val_res.box.mp), 4),
        "val_recall": round(float(val_res.box.mr), 4),
        "val_F1": round(float(val_res.box.f1.mean()), 4),
        "mAP50": round(float(val_res.box.map50), 4),
        "mAP50_95": round(float(val_res.box.map), 4),
        "op_conf": CONF,
        "op_agnostic_nms": AGNOSTIC_NMS,
        "op_iou_match": IOU_MATCH,
        "op_found_coins": int(df_img["found_iou05"].sum()),
        "op_correct_class": int(df_img["correct_class"].sum()),
        "op_class_accuracy_on_gt": round(float(df_img["correct_class"].sum() / df_img["gt_coins"].sum()), 4),
        "op_class_accuracy_on_found": round(float(df_img["correct_class"].sum() / df_img["found_iou05"].sum()), 4),
        "op_false_boxes": int(df_img["false_boxes"].sum()),
        "op_micro_precision": round(micro_p, 4),
        "op_micro_recall": round(micro_r, 4),
        "op_micro_F1": round(micro_f1, 4),
        "op_macro_precision": round(float(df_cls["op_precision"].mean()), 4),
        "op_macro_recall": round(float(df_cls["op_recall"].mean()), 4),
        "op_macro_F1": round(float(df_cls["op_F1"].mean()), 4),
        "count_MAE": round(float(df_img["count_abs_error"].mean()), 4),
        "exact_count_images": int(df_img["exact_count"].sum()),
        "exact_count_pct": round(100.0 * float(df_img["exact_count"].mean()), 2),
        "financial_MAE_millimes": round(float(df_img["total_abs_error_millimes"].mean()), 2),
        "exact_total_images": int(df_img["exact_total"].sum()),
        "exact_total_pct": round(100.0 * float(df_img["exact_total"].mean()), 2),
        "mean_inference_ms": round(float(df_img["inference_ms"].mean()), 2),
    }

    return {
        "overall": overall,
        "per_class": df_cls,
        "per_image": df_img,
        "cm": cm,
        "cm_norm": cm_norm,
        "labels_cm": labels_cm,
    }


def plot_confusion_matrix(cm: np.ndarray, labels: list[str], title: str, out_path: Path, normalized: bool) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=(1.0 if normalized else None))
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    display_labels = [l.replace("_", " ") for l in labels]
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(display_labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(display_labels, fontsize=9)
    ax.set_xlabel("Classe prédite", fontsize=11)
    ax.set_ylabel("Vraie classe (vérité terrain)", fontsize=11)
    ax.set_title(title, fontsize=12, pad=12)

    thresh = (0.5 if normalized else cm.max() / 2.0)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            if val == 0:
                continue
            txt = f"{val:.2f}" if normalized else f"{int(val)}"
            ax.text(j, i, txt, ha="center", va="center",
                    color=("white" if val > thresh else "black"), fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_per_class_v2(df_cls: pd.DataFrame, out_path: Path) -> None:
    x = np.arange(len(df_cls))
    w = 0.20
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.bar(x - 1.5 * w, df_cls["mAP50"], w, label="mAP50 (courbe PR)")
    ax.bar(x - 0.5 * w, df_cls["op_precision"], w, label=f"Précision (conf={CONF})")
    ax.bar(x + 0.5 * w, df_cls["op_recall"], w, label=f"Rappel (conf={CONF})")
    ax.bar(x + 1.5 * w, df_cls["op_F1"], w, label=f"Score F1 (conf={CONF})")

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in df_cls["class"]], fontsize=9)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Score (0 à 1)")
    ax.set_title("YOLO11n v2 — Performance par classe sur le jeu de test (5 images, 35 pièces)", pad=24)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, fontsize=9, frameon=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_v1_vs_v2(df_comp: pd.DataFrame, out_path: Path) -> None:
    v1 = df_comp.loc[df_comp["model"] == "yolo11n_v1"].iloc[0]
    v2 = df_comp.loc[df_comp["model"] == "yolo11n_v2"].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Left: Detection & classification rates (0..1)
    metrics_left = [
        ("mAP50", v1["mAP50"], v2["mAP50"]),
        ("mAP50-95", v1["mAP50_95"], v2["mAP50_95"]),
        ("F1 micro\n(conf=0.05)", v1["op_micro_F1"], v2["op_micro_F1"]),
        ("Pièces\ntrouvées", v1["op_found_coins"] / v1["gt_coins"], v2["op_found_coins"] / v2["gt_coins"]),
        ("Classe\nexacte", v1["op_class_accuracy_on_gt"], v2["op_class_accuracy_on_gt"]),
    ]
    x1 = np.arange(len(metrics_left))
    w = 0.35
    b1 = axes[0].bar(x1 - w / 2, [m[1] for m in metrics_left], w, label="YOLO11n v1 (baseline)")
    b2 = axes[0].bar(x1 + w / 2, [m[2] for m in metrics_left], w, label="YOLO11n v2 (principal)")
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels([m[0] for m in metrics_left], fontsize=9)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Score / Taux")
    axes[0].set_title("Détection et reconnaissance (test)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    # Right: Errors (lower is better)
    metrics_right = [
        ("Erreur financière\n(TND)", v1["financial_MAE_millimes"] / 1000.0, v2["financial_MAE_millimes"] / 1000.0),
        ("MAE comptage\n(pièces)", v1["count_MAE"], v2["count_MAE"]),
        ("Faux positifs\n(boîtes)", v1["op_false_boxes"] / v1["test_images"], v2["op_false_boxes"] / v2["test_images"]),
    ]
    x2 = np.arange(len(metrics_right))
    b3 = axes[1].bar(x2 - w / 2, [m[1] for m in metrics_right], w, label="YOLO11n v1 (baseline)")
    b4 = axes[1].bar(x2 + w / 2, [m[2] for m in metrics_right], w, label="YOLO11n v2 (principal)")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([m[0] for m in metrics_right], fontsize=9)
    axes[1].set_ylim(0, 6.8)
    axes[1].set_ylabel("Erreur moyenne par image (plus bas = mieux)")
    axes[1].set_title("Erreurs de comptage et de montant (test)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8.5)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    yaml_path = ensure_local_yaml()
    res_v1 = evaluate_model("yolo11n_v1", yaml_path)
    res_v2 = evaluate_model("yolo11n_v2", yaml_path)

    # Save CSV tables
    df_comp = pd.DataFrame([res_v1["overall"], res_v2["overall"]])
    df_comp.to_csv(RESULTS_DIR / "test_comparison_v1_v2.csv", index=False, encoding="utf-8")

    res_v1["per_class"].to_csv(RESULTS_DIR / "test_per_class_v1.csv", index=False, encoding="utf-8")
    res_v2["per_class"].to_csv(RESULTS_DIR / "test_per_class_v2.csv", index=False, encoding="utf-8")

    df_img = pd.concat([res_v1["per_image"], res_v2["per_image"]], ignore_index=True)
    df_img.to_csv(RESULTS_DIR / "test_per_image_v1_v2.csv", index=False, encoding="utf-8")

    labels = res_v2["labels_cm"]
    pd.DataFrame(res_v2["cm"], index=labels, columns=labels).to_csv(
        RESULTS_DIR / "test_confusion_matrix_v2_counts.csv", encoding="utf-8"
    )
    pd.DataFrame(np.round(res_v2["cm_norm"], 4), index=labels, columns=labels).to_csv(
        RESULTS_DIR / "test_confusion_matrix_v2_normalized.csv", encoding="utf-8"
    )
    pd.DataFrame(res_v1["cm"], index=labels, columns=labels).to_csv(
        RESULTS_DIR / "test_confusion_matrix_v1_counts.csv", encoding="utf-8"
    )

    # Save PNG charts
    plot_confusion_matrix(
        res_v2["cm"], labels,
        f"Matrice de confusion — YOLO11n v2 sur test (comptes, conf={CONF}, agnostic_nms={AGNOSTIC_NMS})",
        RESULTS_DIR / "confusion_matrix_v2_counts.png", normalized=False,
    )
    plot_confusion_matrix(
        res_v2["cm_norm"], labels,
        f"Matrice de confusion normalisée — YOLO11n v2 sur test (conf={CONF}, agnostic_nms={AGNOSTIC_NMS})",
        RESULTS_DIR / "confusion_matrix_v2_normalized.png", normalized=True,
    )
    plot_confusion_matrix(
        res_v1["cm"], labels,
        f"Matrice de confusion — YOLO11n v1 sur test (comptes, conf={CONF}, agnostic_nms={AGNOSTIC_NMS})",
        RESULTS_DIR / "confusion_matrix_v1_counts.png", normalized=False,
    )
    plot_per_class_v2(res_v2["per_class"], RESULTS_DIR / "test_per_class_metrics_v2.png")
    plot_v1_vs_v2(df_comp, RESULTS_DIR / "test_comparison_v1_v2.png")

    print("=== OVERALL TEST COMPARISON (v1 vs v2) ===")
    print(df_comp.to_string(index=False))
    print("\n=== PER-CLASS TEST METRICS (yolo11n_v2) ===")
    print(res_v2["per_class"].to_string(index=False))
    print("\n=== PER-IMAGE TEST DETAILS (yolo11n_v2) ===")
    print(res_v2["per_image"].to_string(index=False))
    print("\n=== CONFUSION MATRIX v2 (rows=True, cols=Predicted) ===")
    print(pd.DataFrame(res_v2["cm"], index=labels, columns=labels).to_string())


if __name__ == "__main__":
    main()
