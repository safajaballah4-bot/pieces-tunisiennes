"""Bank-grade Streamlit interface for Tunisian Coins Detection, Recognition & Counting."""

import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "classical_cv"))

from counting import COIN_VALUES, count_coins, format_tnd
from opencv_baseline import detect_coins_opencv

MODEL_PATH = ROOT / "runs" / "yolo11n_v2" / "weights" / "best.pt"
IMGSZ = 1024
LOW_CONF_REVIEW_THRESHOLD = 0.25

DISPLAY_NAMES = {
    "5_dinars": "5 Dinars (5.000 TND)",
    "2_dinars": "2 Dinars (2.000 TND)",
    "1_dinar": "1 Dinar (1.000 TND)",
    "500_millimes": "500 Millimes (0.500 TND)",
    "200_millimes": "200 Millimes (0.200 TND)",
    "100_millimes": "100 Millimes (0.100 TND)",
    "50_millimes": "50 Millimes (0.050 TND)",
    "20_millimes": "20 Millimes (0.020 TND)",
    "10_millimes": "10 Millimes (0.010 TND)",
}

SHORT_LABELS = {
    "5_dinars": "5 DT",
    "2_dinars": "2 DT",
    "1_dinar": "1 DT",
    "500_millimes": "500m",
    "200_millimes": "200m",
    "100_millimes": "100m",
    "50_millimes": "50m",
    "20_millimes": "20m",
    "10_millimes": "10m",
}

CLASS_COLORS_BGR = {
    "10_millimes": (14, 165, 233),
    "20_millimes": (234, 179, 8),
    "50_millimes": (16, 185, 129),
    "100_millimes": (245, 130, 32),
    "200_millimes": (20, 184, 166),
    "500_millimes": (168, 85, 247),
    "1_dinar": (59, 130, 246),
    "2_dinars": (236, 72, 153),
    "5_dinars": (39, 155, 197),
}


st.set_page_config(
    page_title="TND CashVision · Bank Coin Terminal",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #f4f6fa;
    }
    .bank-topbar {
        background: linear-gradient(120deg, #0b1f3a 0%, #143258 70%, #1c4170 100%);
        border-radius: 14px;
        padding: 1.35rem 1.75rem;
        border-bottom: 4px solid #c59b27;
        color: #ffffff;
        margin-bottom: 1.15rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
        box-shadow: 0 6px 20px rgba(11, 31, 58, 0.14);
    }
    .bank-brand {
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        margin: 0;
        color: #ffffff;
    }
    .bank-subtitle {
        font-size: 0.90rem;
        color: #cbd8ea;
        margin: 0.25rem 0 0 0;
    }
    .bank-pills {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
    }
    .bank-pill {
        background: rgba(255, 255, 255, 0.10);
        border: 1px solid rgba(197, 155, 39, 0.55);
        color: #f7e3a1;
        border-radius: 999px;
        padding: 0.30rem 0.80rem;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .kpi-primary {
        background: linear-gradient(135deg, #0b1f3a 0%, #173763 100%);
        border: 1px solid #c59b27;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        color: #ffffff;
        box-shadow: 0 4px 12px rgba(11, 31, 58, 0.14);
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #dde3ec;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 6px rgba(11, 31, 58, 0.04);
    }
    .kpi-lbl {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
        margin-bottom: 0.25rem;
    }
    .kpi-primary .kpi-lbl {
        color: #eccb68;
    }
    .kpi-val {
        font-size: 1.75rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        color: #0b1f3a;
        line-height: 1.15;
    }
    .kpi-primary .kpi-val {
        color: #ffffff;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 0.25rem;
    }
    .kpi-primary .kpi-sub {
        color: #cbd8ea;
    }
    .drawer-tile {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.55rem 0.65rem;
        text-align: center;
    }
    .drawer-tile-active {
        background: #fffdf5;
        border: 1.5px solid #c59b27;
        border-radius: 10px;
        padding: 0.55rem 0.65rem;
        text-align: center;
        box-shadow: 0 2px 6px rgba(197, 155, 39, 0.14);
    }
    .drawer-denom {
        font-size: 0.78rem;
        font-weight: 700;
        color: #0b1f3a;
    }
    .drawer-qty {
        font-size: 1.25rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        color: #0b1f3a;
        margin: 0.1rem 0;
    }
    .drawer-sub {
        font-size: 0.72rem;
        font-variant-numeric: tabular-nums;
        color: #64748b;
    }
    .reconcile-ok {
        background: #ecfdf5;
        border-left: 5px solid #10b981;
        padding: 0.85rem 1rem;
        border-radius: 8px;
        color: #065f46;
        font-weight: 600;
    }
    .reconcile-diff {
        background: #fffbeb;
        border-left: 5px solid #d97706;
        padding: 0.85rem 1rem;
        border-radius: 8px;
        color: #92400e;
        font-weight: 600;
    }
    .step-card {
        background: #ffffff;
        border: 1px solid #dde3ec;
        border-top: 4px solid #0b1f3a;
        border-radius: 12px;
        padding: 1.1rem 1.2rem;
        height: 100%;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model() -> YOLO:
    return YOLO(str(MODEL_PATH))


def run_yolo(bgr: np.ndarray, conf: float) -> tuple[list[dict], float]:
    model = load_model()
    t0 = time.perf_counter()
    r = model.predict(bgr, imgsz=IMGSZ, conf=conf, agnostic_nms=True, verbose=False)[0]
    infer_ms = float(r.speed.get("inference", (time.perf_counter() - t0) * 1000.0))
    detections = [
        {
            "label": model.names[int(cls)],
            "confidence": float(c),
            "box": [float(v) for v in box],
        }
        for cls, c, box in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy.tolist())
    ]
    return detections, infer_ms


def run_opencv(bgr: np.ndarray) -> tuple[list[dict], float]:
    t0 = time.perf_counter()
    detections = detect_coins_opencv(bgr)
    infer_ms = (time.perf_counter() - t0) * 1000.0
    return detections, infer_ms


def draw_clean_annotations(
    bgr: np.ndarray,
    detections: list[dict],
    show_conf: bool = True,
) -> np.ndarray:
    """Draw crisp bounding boxes with numbered bank-audit badges."""
    vis = bgr.copy()
    h, w = vis.shape[:2]
    thickness = max(2, int(round(min(h, w) / 360)))
    font_scale = max(0.45, min(h, w) / 1500.0)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for idx, det in enumerate(detections, start=1):
        label = det["label"]
        conf = det["confidence"]
        x1, y1, x2, y2 = [int(round(v)) for v in det["box"]]
        color = CLASS_COLORS_BGR.get(label, (39, 155, 197))

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)

        short = SHORT_LABELS.get(label, label)
        tag = f"#{idx} {short} {conf:.0%}" if show_conf else f"#{idx} {short}"
        (tw, th), baseline = cv2.getTextSize(tag, font, font_scale, 1)

        ty1 = max(0, y1 - th - baseline - 6)
        ty2 = ty1 + th + baseline + 6
        tx2 = min(w, x1 + tw + 8)
        cv2.rectangle(vis, (x1, ty1), (tx2, ty2), color, -1)

        brightness = 0.299 * color[2] + 0.587 * color[1] + 0.114 * color[0]
        txt_color = (11, 31, 58) if brightness > 155 else (255, 255, 255)
        cv2.putText(vis, tag, (x1 + 4, ty2 - baseline - 3), font, font_scale, txt_color, 1, cv2.LINE_AA)

    return vis


def build_receipt_csv(result: dict, engine_name: str, filename: str) -> bytes:
    """Create an auditable bank deposit slip CSV in integer millimes and TND."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    for label in reversed(list(COIN_VALUES.keys())):
        qty = result["counts"][label]
        if qty > 0:
            rows.append({
                "timestamp": ts,
                "source_file": filename,
                "engine": engine_name,
                "denomination": label,
                "unit_millimes": COIN_VALUES[label],
                "count": qty,
                "subtotal_millimes": result["subtotals_millimes"][label],
                "total_tnd": format_tnd(result["total_millimes"]),
            })
    if not rows:
        rows.append({
            "timestamp": ts,
            "source_file": filename,
            "engine": engine_name,
            "denomination": "NONE",
            "unit_millimes": 0,
            "count": 0,
            "subtotal_millimes": 0,
            "total_tnd": "0.000",
        })
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


# --- Header ---
st.markdown(
    """
    <div class="bank-topbar">
        <div>
            <div class="bank-brand">🏦 TND CashVision · Bank Coin Verification Terminal</div>
            <p class="bank-subtitle">
                Automated Tunisian Coin Localization, Denomination Sorting & Integer-Millime Cash-Desk Audit
            </p>
        </div>
        <div class="bank-pills">
            <span class="bank-pill">YOLO11n v2 · 5.61 MB</span>
            <span class="bank-pill">Currency: TND (1000 millimes)</span>
            <span class="bank-pill">Prototype · Human Verification Recommended</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Teller Terminal Controls")
    engine = st.radio(
        "Recognition Engine",
        ["YOLO11n v2 (Main Model)", "Classical OpenCV (Baseline)"],
        index=0,
    )
    use_yolo = engine.startswith("YOLO11n")

    if use_yolo:
        conf = st.slider(
            "Confidence threshold",
            min_value=0.01,
            max_value=0.90,
            value=0.05,
            step=0.01,
            help="Frozen Phase 7 validation setting: conf=0.05 with agnostic_nms=True.",
        )
        show_conf = st.checkbox("Display confidence % on boxes", value=True)
    else:
        conf = 0.0
        show_conf = False
        st.caption("OpenCV uses train-calibrated HoughCircles + HSV + diameter rules.")

    st.divider()
    st.subheader("🧾 Teller Reconciliation")
    declared_tnd = st.number_input(
        "Client declared amount (TND)",
        min_value=0.000,
        value=0.000,
        step=0.010,
        format="%.3f",
        help="Optional: enter the client's slip amount to check cash-desk variance.",
    )

    st.divider()
    st.subheader("🛡️ Governance & Limits")
    st.warning(
        "Research prototype trained on **27 images** (9 classes). "
        "Detects coin positions reliably, but visually similar coins "
        "(e.g. 50/100/200m or 500m/1DT/2DT) require teller confirmation."
    )
    st.caption("Out of scope: 1, 2, 5 millimes coins, banknotes, video.")

# --- Upload ---
file = st.file_uploader(
    "Import tray / counter coin photograph (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"],
)

if file is None:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="step-card"><h4>1. Tray Capture & Upload</h4>'
            '<p>Import a counter photograph of Tunisian coins. EXIF orientation is corrected automatically.</p></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="step-card"><h4>2. AI Detection & Quality Flag</h4>'
            '<p>YOLO11n v2 (<code>imgsz=1024</code>, <code>agnostic_nms=True</code>) flags low-confidence coins (&lt;25%) for teller review.</p></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="step-card"><h4>3. Cash-Desk Reconciliation</h4>'
            '<p>Exact integer-millime accounting via <code>counting.py</code> with CSV audit slip export.</p></div>',
            unsafe_allow_html=True,
        )
else:
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    rgb = np.array(img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if use_yolo:
        detections, infer_ms = run_yolo(bgr, conf)
    else:
        detections, infer_ms = run_opencv(bgr)

    result = count_coins(detections)
    annotated_rgb = cv2.cvtColor(draw_clean_annotations(bgr, detections, show_conf=show_conf), cv2.COLOR_BGR2RGB)

    low_conf_count = sum(1 for d in detections if d["confidence"] < LOW_CONF_REVIEW_THRESHOLD) if use_yolo else 0
    total_tnd_str = format_tnd(result["total_millimes"])

    # --- Top Executive KPI Row ---
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f'<div class="kpi-primary"><div class="kpi-lbl">Total (TND)</div>'
            f'<div class="kpi-val">{total_tnd_str} TND</div>'
            f'<div class="kpi-sub">{result["total_millimes"]} millimes (integer sum)</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-lbl">Number of coins</div>'
            f'<div class="kpi-val">{result["n_coins"]}</div>'
            f'<div class="kpi-sub">{sum(1 for v in result["counts"].values() if v > 0)} active denominations</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        review_txt = f"{low_conf_count} flagged (&lt;25%)" if use_yolo else "Rule-based"
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-lbl">Teller Review Status</div>'
            f'<div class="kpi-val">{review_txt}</div>'
            f'<div class="kpi-sub">Engine: {"YOLO11n v2" if use_yolo else "OpenCV"}</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-lbl">Processing Speed</div>'
            f'<div class="kpi-val">{infer_ms:.0f} ms</div>'
            f'<div class="kpi-sub">CPU inference latency</div></div>',
            unsafe_allow_html=True,
        )

    # --- Optional Teller Variance Check ---
    if declared_tnd > 0:
        declared_millimes = int(round(declared_tnd * 1000))
        diff_millimes = result["total_millimes"] - declared_millimes
        st.write("")
        if diff_millimes == 0:
            st.markdown(
                f'<div class="reconcile-ok">✅ DEPOSIT MATCHED — Detected {total_tnd_str} TND matches declared {format_tnd(declared_millimes)} TND (0 millimes variance).</div>',
                unsafe_allow_html=True,
            )
        else:
            sign = "+" if diff_millimes > 0 else "-"
            st.markdown(
                f'<div class="reconcile-diff">⚠️ TELLER VARIANCE DETECTED — Declared: {format_tnd(declared_millimes)} TND | '
                f'Detected: {total_tnd_str} TND | Difference: {sign}{format_tnd(abs(diff_millimes))} TND ({sign}{abs(diff_millimes)} millimes). Please inspect flagged coins.</div>',
                unsafe_allow_html=True,
            )

    st.write("")
    col_orig, col_pred = st.columns(2)
    with col_orig:
        st.subheader("Original Counter Photo")
        st.image(rgb, use_container_width=True)
    with col_pred:
        st.subheader("Annotated Verification View")
        st.image(annotated_rgb, use_container_width=True)

    # --- Cash Drawer 9-Denomination Strip ---
    st.subheader("Cash Drawer Strip (All 9 Tunisian Denominations)")
    ordered_denoms = list(reversed(list(COIN_VALUES.keys())))  # 5 DT down to 10m
    tile_cols = st.columns(len(ordered_denoms))
    for col_widget, denom in zip(tile_cols, ordered_denoms):
        qty = result["counts"][denom]
        sub_m = result["subtotals_millimes"][denom]
        css_cls = "drawer-tile-active" if qty > 0 else "drawer-tile"
        with col_widget:
            st.markdown(
                f'<div class="{css_cls}">'
                f'<div class="drawer-denom">{SHORT_LABELS[denom]}</div>'
                f'<div class="drawer-qty">{qty}</div>'
                f'<div class="drawer-sub">{sub_m} mil.</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.write("")
    tab_slip, tab_audit, tab_compare = st.tabs([
        "🧾 Cash-Desk Deposit Slip",
        "🔍 Per-Coin Audit (#ID)",
        "⚖️ Approach A vs B Live Comparison",
    ])

    with tab_slip:
        rows = [
            {
                "Denomination": DISPLAY_NAMES[denom],
                "Unit Value (millimes)": COIN_VALUES[denom],
                "Count": result["counts"][denom],
                "Subtotal (millimes)": result["subtotals_millimes"][denom],
                "Subtotal (TND)": format_tnd(result["subtotals_millimes"][denom]),
            }
            for denom in ordered_denoms
            if result["counts"][denom] > 0
        ]
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.warning("No coins detected at this confidence threshold.")

        csv_bytes = build_receipt_csv(result, engine, file.name)
        st.download_button(
            label="⬇️ Download Audit Slip (CSV)",
            data=csv_bytes,
            file_name=f"tnd_audit_{Path(file.name).stem}.csv",
            mime="text/csv",
        )

    with tab_audit:
        if detections:
            audit_rows = [
                {
                    "Box #": idx,
                    "Predicted Class": DISPLAY_NAMES.get(d["label"], d["label"]),
                    "Confidence": f"{d['confidence']:.1%}" if use_yolo else f"circ {d.get('circularity', 0):.2f}",
                    "Teller Status": (
                        "Verify (<25%)" if (use_yolo and d["confidence"] < LOW_CONF_REVIEW_THRESHOLD)
                        else ("OK" if use_yolo else "Rule-based")
                    ),
                    "Value (millimes)": COIN_VALUES.get(d["label"], 0),
                }
                for idx, d in enumerate(detections, start=1)
            ]
            st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No detections to audit.")

    with tab_compare:
        yolo_dets, yolo_ms = run_yolo(bgr, conf if use_yolo else 0.05)
        cv_dets, cv_ms = run_opencv(bgr)
        yolo_res = count_coins(yolo_dets)
        cv_res = count_coins(cv_dets)

        comp_df = pd.DataFrame([
            {
                "Approach": "B — YOLO11n v2 (Main Model)",
                "Coins Detected": yolo_res["n_coins"],
                "Total (millimes)": yolo_res["total_millimes"],
                "Total (TND)": format_tnd(yolo_res["total_millimes"]),
                "Latency (ms)": round(yolo_ms, 1),
            },
            {
                "Approach": "A — Classical OpenCV (Baseline)",
                "Coins Detected": cv_res["n_coins"],
                "Total (millimes)": cv_res["total_millimes"],
                "Total (TND)": format_tnd(cv_res["total_millimes"]),
                "Latency (ms)": round(cv_ms, 1),
            },
        ])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        c_a, c_b = st.columns(2)
        with c_a:
            st.caption("Approach A — Classical OpenCV")
            st.image(cv2.cvtColor(draw_clean_annotations(bgr, cv_dets, show_conf=False), cv2.COLOR_BGR2RGB), use_container_width=True)
        with c_b:
            st.caption("Approach B — YOLO11n v2")
            st.image(cv2.cvtColor(draw_clean_annotations(bgr, yolo_dets, show_conf=True), cv2.COLOR_BGR2RGB), use_container_width=True)
