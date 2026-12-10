"""Evaluate Classical OpenCV baseline (Approach A) on valid and frozen test splits,
and compare it against YOLO11n v1 and YOLO11n v2 on the exact same frozen test set.

Saves OpenCV tables/figures and 3-way comparison tables/figures to results/.
Annotated test images are saved under runs/test_annotated_opencv/ (gitignored).
"""

import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "classical_cv"))

from counting import COIN_VALUES, count_coins
from evaluate_phase6 import (
    CLASSES,
    DATA,
    IOU_MATCH,
    RESULTS_DIR,
    match_predictions,
    plot_confusion_matrix,
    read_gt,
)
from opencv_baseline import detect_coins_opencv


def draw_opencv_boxes(img_bgr: np.ndarray, preds: list[dict]) -> np.ndarray:
    vis = img_bgr.copy()
    for p in preds:
        x1, y1, x2, y2 = [int(round(v)) for v in p["box"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 165, 255), 2)
        cv2.putText(
            vis,
            p["label"],
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 165, 255),
            2,
        )
    return vis


def evaluate_opencv_split(split_folder: str, names: list[str]) -> dict:
    imgs = sorted((DATA / split_folder / "images").glob("*"))
    labels_cm = CLASSES + ["background"]
    idx_cm = {lbl: i for i, lbl in enumerate(labels_cm)}
    cm = np.zeros((len(labels_cm), len(labels_cm)), dtype=int)

    per_image_rows = []
    gt_per_cls = Counter()
    loc_found_per_cls = Counter()

    annot_dir = ROOT / "runs" / f"{split_folder}_annotated_opencv"
    annot_dir.mkdir(parents=True, exist_ok=True)

    for img_path in imgs:
        img = cv2.imread(str(img_path))
        t0 = time.perf_counter()
        preds = detect_coins_opencv(img)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        cv2.imwrite(str(annot_dir / f"{img_path.stem}_opencv.jpg"), draw_opencv_boxes(img, preds))

        gts = read_gt(img_path, names)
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
            "model": "opencv_baseline",
            "split": split_folder,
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
            "inference_ms": round(elapsed_ms, 2),
        })

    per_class_rows = []
    tp_sum = fp_sum = fn_sum = 0
    for c_lbl in CLASSES:
        ci = idx_cm[c_lbl]
        tp = int(cm[ci, ci])
        fp = int(cm[:, ci].sum() - tp)
        fn = int(cm[ci, :].sum() - tp)
        tp_sum += tp
        fp_sum += fp
        fn_sum += fn
        op_p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        op_r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        op_f1 = (2 * op_p * op_r / (op_p + op_r)) if (op_p + op_r) > 0 else 0.0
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
        })

    df_cls = pd.DataFrame(per_class_rows)
    df_img = pd.DataFrame(per_image_rows)

    micro_p = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0.0
    micro_r = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    n_found = int(df_img["found_iou05"].sum())
    n_gt = int(df_img["gt_coins"].sum())
    n_ok = int(df_img["correct_class"].sum())

    overall = {
        "model": "opencv_baseline",
        "model_size_mb": 0.0,
        "test_images": len(imgs),
        "gt_coins": n_gt,
        "val_precision": None,
        "val_recall": None,
        "val_F1": None,
        "mAP50": None,
        "mAP50_95": None,
        "op_conf": None,
        "op_agnostic_nms": None,
        "op_iou_match": IOU_MATCH,
        "op_found_coins": n_found,
        "op_correct_class": n_ok,
        "op_class_accuracy_on_gt": round(n_ok / n_gt, 4) if n_gt else 0.0,
        "op_class_accuracy_on_found": round(n_ok / n_found, 4) if n_found else 0.0,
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


def plot_three_way_comparison(df_all: pd.DataFrame, out_path: Path) -> None:
    cv_row = df_all.loc[df_all["model"] == "opencv_baseline"].iloc[0]
    v1_row = df_all.loc[df_all["model"] == "yolo11n_v1"].iloc[0]
    v2_row = df_all.loc[df_all["model"] == "yolo11n_v2"].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    w = 0.25

    metrics_left = [
        ("Pièces\ntrouvées", cv_row["op_found_coins"] / cv_row["gt_coins"],
         v1_row["op_found_coins"] / v1_row["gt_coins"],
         v2_row["op_found_coins"] / v2_row["gt_coins"]),
        ("Classe\nexacte (GT)", cv_row["op_class_accuracy_on_gt"],
         v1_row["op_class_accuracy_on_gt"],
         v2_row["op_class_accuracy_on_gt"]),
        ("Précision\nmicro", cv_row["op_micro_precision"],
         v1_row["op_micro_precision"],
         v2_row["op_micro_precision"]),
        ("Rappel\nmicro", cv_row["op_micro_recall"],
         v1_row["op_micro_recall"],
         v2_row["op_micro_recall"]),
        ("Score F1\nmicro", cv_row["op_micro_F1"],
         v1_row["op_micro_F1"],
         v2_row["op_micro_F1"]),
    ]
    x1 = np.arange(len(metrics_left))
    b1 = axes[0].bar(x1 - w, [m[1] for m in metrics_left], w, label="OpenCV (Approche A)")
    b2 = axes[0].bar(x1, [m[2] for m in metrics_left], w, label="YOLO11n v1")
    b3 = axes[0].bar(x1 + w, [m[3] for m in metrics_left], w, label="YOLO11n v2")
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels([m[0] for m in metrics_left], fontsize=9)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Score / Taux")
    axes[0].set_title("OpenCV vs YOLO11n — Détection et reconnaissance (test)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8.5)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    metrics_right = [
        ("Erreur financière\n(TND)", cv_row["financial_MAE_millimes"] / 1000.0,
         v1_row["financial_MAE_millimes"] / 1000.0,
         v2_row["financial_MAE_millimes"] / 1000.0),
        ("MAE comptage\n(pièces)", cv_row["count_MAE"],
         v1_row["count_MAE"],
         v2_row["count_MAE"]),
        ("Faux positifs\n(boîtes/img)", cv_row["op_false_boxes"] / cv_row["test_images"],
         v1_row["op_false_boxes"] / v1_row["test_images"],
         v2_row["op_false_boxes"] / v2_row["test_images"]),
    ]
    x2 = np.arange(len(metrics_right))
    b4 = axes[1].bar(x2 - w, [m[1] for m in metrics_right], w, label="OpenCV (Approche A)")
    b5 = axes[1].bar(x2, [m[2] for m in metrics_right], w, label="YOLO11n v1")
    b6 = axes[1].bar(x2 + w, [m[3] for m in metrics_right], w, label="YOLO11n v2")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([m[0] for m in metrics_right], fontsize=9)
    ymax = max(max(m[1], m[2], m[3]) for m in metrics_right)
    axes[1].set_ylim(0, ymax * 1.22)
    axes[1].set_ylabel("Erreur moyenne par image (plus bas = mieux)")
    axes[1].set_title("OpenCV vs YOLO11n — Erreurs (test)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8.5)
    for bars in (b4, b5, b6):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + ymax * 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    d = yaml.safe_load((DATA / "data.yaml").read_text(encoding="utf-8"))
    names = d["names"]

    res_val = evaluate_opencv_split("valid", names)
    res_test = evaluate_opencv_split("test", names)

    res_test["per_class"].to_csv(RESULTS_DIR / "test_per_class_opencv.csv", index=False, encoding="utf-8")
    res_test["per_image"].to_csv(RESULTS_DIR / "test_per_image_opencv.csv", index=False, encoding="utf-8")
    res_val["per_image"].to_csv(RESULTS_DIR / "valid_per_image_opencv.csv", index=False, encoding="utf-8")

    labels = res_test["labels_cm"]
    pd.DataFrame(res_test["cm"], index=labels, columns=labels).to_csv(
        RESULTS_DIR / "test_confusion_matrix_opencv_counts.csv", encoding="utf-8"
    )
    pd.DataFrame(np.round(res_test["cm_norm"], 4), index=labels, columns=labels).to_csv(
        RESULTS_DIR / "test_confusion_matrix_opencv_normalized.csv", encoding="utf-8"
    )

    plot_confusion_matrix(
        res_test["cm"], labels,
        "Matrice de confusion — OpenCV classique sur test (comptes, IoU>=0.5)",
        RESULTS_DIR / "confusion_matrix_opencv_counts.png", normalized=False,
    )
    plot_confusion_matrix(
        res_test["cm_norm"], labels,
        "Matrice de confusion normalisée — OpenCV classique sur test (IoU>=0.5)",
        RESULTS_DIR / "confusion_matrix_opencv_normalized.png", normalized=True,
    )

    df_yolo = pd.read_csv(RESULTS_DIR / "test_comparison_v1_v2.csv")
    df_all = pd.concat([pd.DataFrame([res_test["overall"]]), df_yolo], ignore_index=True)
    df_all.to_csv(RESULTS_DIR / "test_comparison_all_methods.csv", index=False, encoding="utf-8")
    plot_three_way_comparison(df_all, RESULTS_DIR / "test_comparison_all_methods.png")

    print("=== OPENCV ON VALID (7 images, 63 coins) ===")
    print(pd.DataFrame([res_val["overall"]]).to_string(index=False))
    print("\n=== OPENCV ON TEST (5 images, 35 coins) ===")
    print(res_test["per_image"].to_string(index=False))
    print("\n=== OPENCV PER-CLASS ON TEST ===")
    print(res_test["per_class"].to_string(index=False))
    print("\n=== ALL METHODS ON TEST (OpenCV vs YOLO11n v1 vs YOLO11n v2) ===")
    print(df_all.to_string(index=False))


if __name__ == "__main__":
    main()
