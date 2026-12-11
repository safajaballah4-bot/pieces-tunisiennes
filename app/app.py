"""Luxury Fintech / Bank-Grade Streamlit interface for Tunisian Coins & Money Counting."""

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
    "500_millimes": "500",
    "200_millimes": "200",
    "100_millimes": "100",
    "50_millimes": "50",
    "20_millimes": "20",
    "10_millimes": "10",
}

# Coin metal style & relative visual size (mm from Cnumis reference)
COIN_VISUALS = {
    "5_dinars":     {"metal": "bimetallic", "px": 46, "unit": "5 DT"},
    "2_dinars":     {"metal": "silver",     "px": 46, "unit": "2 DT"},
    "1_dinar":      {"metal": "silver",     "px": 43, "unit": "1 DT"},
    "500_millimes": {"metal": "silver",     "px": 38, "unit": "500m"},
    "200_millimes": {"metal": "gold",       "px": 46, "unit": "200m"},
    "100_millimes": {"metal": "gold",       "px": 42, "unit": "100m"},
    "50_millimes":  {"metal": "gold",       "px": 39, "unit": "50m"},
    "20_millimes":  {"metal": "gold",       "px": 36, "unit": "20m"},
    "10_millimes":  {"metal": "gold",       "px": 32, "unit": "10m"},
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
    page_title="TND CashVision · Bank Coin Vault",
    page_icon="🪙",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #eef2f9 0%, #f5f7fb 55%, #f2eee4 100%);
    }
    .vault-banner {
        background:
            repeating-linear-gradient(
                135deg,
                rgba(212, 164, 48, 0.05) 0px,
                rgba(212, 164, 48, 0.05) 10px,
                transparent 10px,
                transparent 22px
            ),
            linear-gradient(125deg, #09172e 0%, #12294d 60%, #183766 100%);
        border-radius: 18px;
        padding: 1.45rem 1.9rem;
        border: 1px solid rgba(218, 173, 58, 0.45);
        border-bottom: 4px solid #d4a024;
        color: #ffffff;
        margin-bottom: 1.25rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
        box-shadow: 0 12px 30px rgba(9, 23, 46, 0.18);
    }
    .vault-left {
        flex: 1 1 420px;
    }
    .vault-kicker {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.16em;
        color: #f3c85c;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .vault-title {
        font-size: 1.75rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
        color: #ffffff;
    }
    .vault-sub {
        font-size: 0.92rem;
        color: #cedbeb;
        margin: 0.3rem 0 0.75rem 0;
    }
    .vault-pills {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
    }
    .vault-pill {
        background: rgba(255, 255, 255, 0.09);
        border: 1px solid rgba(243, 200, 92, 0.5);
        color: #fae3a2;
        border-radius: 999px;
        padding: 0.26rem 0.78rem;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .coin-showcase {
        display: flex;
        align-items: center;
        gap: 0.65rem;
    }
    /* Realistic 3D CSS Coins */
    .coin-disc {
        border-radius: 50%;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-variant-numeric: tabular-nums;
        box-shadow:
            inset 0 2px 3px rgba(255, 255, 255, 0.72),
            inset 0 -3px 5px rgba(0, 0, 0, 0.28),
            0 4px 10px rgba(0, 0, 0, 0.22);
        flex-shrink: 0;
        user-select: none;
    }
    .coin-gold {
        background: radial-gradient(circle at 32% 28%, #fff1a8 0%, #e6b438 45%, #b57c12 100%);
        border: 2.5px solid #966308;
        color: #4d3000;
    }
    .coin-silver {
        background: radial-gradient(circle at 32% 28%, #ffffff 0%, #d4dce6 52%, #8e9bad 100%);
        border: 2.5px solid #6b788b;
        color: #1e293b;
    }
    .coin-bimetallic {
        background: radial-gradient(circle at 32% 28%, #ffffff 0%, #d5dde7 46%, #94a3b8 56%, #e7b53b 62%, #b57c12 100%);
        border: 2.5px solid #966308;
        color: #1e293b;
    }
    .kpi-vault {
        background:
            radial-gradient(circle at top right, rgba(212, 160, 36, 0.22), transparent 55%),
            linear-gradient(135deg, #0b1f3a 0%, #15345e 100%);
        border: 1.5px solid #d4a024;
        border-radius: 14px;
        padding: 1.05rem 1.25rem;
        color: #ffffff;
        box-shadow: 0 8px 20px rgba(11, 31, 58, 0.18);
    }
    .kpi-card {
        background: rgba(255, 255, 255, 0.96);
        border: 1px solid #dce3ee;
        border-top: 3px solid #15345e;
        border-radius: 14px;
        padding: 1.0rem 1.2rem;
        box-shadow: 0 4px 12px rgba(11, 31, 58, 0.05);
    }
    .kpi-lbl {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
        margin-bottom: 0.25rem;
    }
    .kpi-vault .kpi-lbl {
        color: #f4cd68;
    }
    .kpi-val {
        font-size: 1.80rem;
        font-weight: 800;
        font-variant-numeric: tabular-nums;
        color: #0b1f3a;
        line-height: 1.15;
    }
    .kpi-vault .kpi-val {
        color: #ffffff;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 0.25rem;
    }
    .kpi-vault .kpi-sub {
        color: #d6e2f0;
    }
    .drawer-card {
        background: rgba(255, 255, 255, 0.80);
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 0.65rem 0.45rem;
        text-align: center;
        opacity: 0.68;
        min-height: 118px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: space-between;
    }
    .drawer-card-active {
        background: linear-gradient(180deg, #ffffff 0%, #fffaf0 100%);
        border: 1.5px solid #d4a024;
        border-radius: 14px;
        padding: 0.65rem 0.45rem;
        text-align: center;
        box-shadow: 0 6px 14px rgba(212, 160, 36, 0.16);
        min-height: 118px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: space-between;
    }
    .drawer-qty {
        font-size: 1.15rem;
        font-weight: 800;
        font-variant-numeric: tabular-nums;
        color: #0b1f3a;
    }
    .drawer-sub {
        font-size: 0.72rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
        color: #8a610c;
    }
    .drawer-card .drawer-sub {
        color: #94a3b8;
    }
    .reconcile-ok {
        background: #ecfdf5;
        border: 1px solid #6ee7b7;
        border-left: 6px solid #10b981;
        padding: 0.9rem 1.1rem;
        border-radius: 10px;
        color: #065f46;
        font-weight: 600;
    }
    .reconcile-diff {
        background: #fffbeb;
        border: 1px solid #fcd34d;
        border-left: 6px solid #d97706;
        padding: 0.9rem 1.1rem;
        border-radius: 10px;
        color: #92400e;
        font-weight: 600;
    }
    .step-card {
        background: #ffffff;
        border: 1px solid #dce3ee;
        border-top: 4px solid #d4a024;
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 4px 12px rgba(11, 31, 58, 0.05);
        height: 100%;
    }
    .catalog-strip {
        background: #ffffff;
        border: 1px solid #dce3ee;
        border-radius: 14px;
        padding: 0.95rem 1.2rem;
        margin-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def coin_disc_html(denom: str, size_px: int | None = None) -> str:
    vis = COIN_VISUALS[denom]
    px = size_px or vis["px"]
    font_px = max(9, int(round(px * 0.28)))
    label = SHORT_LABELS[denom]
    return (
        f'<div class="coin-disc coin-{vis["metal"]}" '
        f'style="width:{px}px;height:{px}px;font-size:{font_px}px;">{label}</div>'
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

        short = COIN_VISUALS.get(label, {}).get("unit", label)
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


# --- Luxury Vault Header with 3D Metallic Tunisian Coins ---
st.markdown(
    f"""
    <div class="vault-banner">
        <div class="vault-left">
            <div class="vault-kicker">Central Bank Currency · Automated Cash-Desk AI</div>
            <div class="vault-title">TND CashVision · Coin Detection & Treasury Counter</div>
            <p class="vault-sub">
                Instant Tunisian coin localization, denomination sorting, and exact integer-millime accounting.
            </p>
            <div class="vault-pills">
                <span class="vault-pill">🪙 9 Denominations (10m – 5 DT)</span>
                <span class="vault-pill">🧠 YOLO11n v2 · 5.61 MB</span>
                <span class="vault-pill">💰 1 TND = 1000 Millimes</span>
            </div>
        </div>
        <div class="coin-showcase">
            {coin_disc_html("5_dinars", 64)}
            {coin_disc_html("2_dinars", 56)}
            {coin_disc_html("200_millimes", 50)}
            {coin_disc_html("100_millimes", 44)}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar ---
with st.sidebar:
    st.header("🏦 Teller Desk Controls")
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
    st.subheader("🧾 Deposit Slip Check")
    declared_tnd = st.number_input(
        "Client declared amount (TND)",
        min_value=0.000,
        value=0.000,
        step=0.010,
        format="%.3f",
        help="Optional: compare counted coins against the customer's deposit slip.",
    )

    st.divider()
    st.subheader("🛡️ Governance & Limits")
    st.warning(
        "Prototype trained on **27 images** (9 classes). "
        "Coin detection is strong, while look-alike coins "
        "(e.g. 50/100/200m or 500m/1DT/2DT) need human confirmation."
    )
    st.caption("Out of scope: 1, 2, 5 millimes coins, banknotes, video.")

# --- Upload ---
file = st.file_uploader(
    "Import counter / tray coin photo (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"],
)

ordered_denoms = list(reversed(list(COIN_VALUES.keys())))  # 5 DT down to 10m

if file is None:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="step-card"><h4>🪙 1. Tray Photo Capture</h4>'
            '<p>Drop a counter photograph of Tunisian coins. EXIF orientation is fixed automatically.</p></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="step-card"><h4>🔍 2. AI Coin Recognition</h4>'
            '<p>YOLO11n v2 (<code>imgsz=1024</code>, <code>agnostic_nms=True</code>) locates each coin and flags uncertain (&lt;25%) predictions.</p></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="step-card"><h4>💵 3. Treasury Reconciliation</h4>'
            '<p><code>counting.py</code> computes integer millimes, reconciles declared slips, and exports a CSV audit receipt.</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="catalog-strip"><b>Supported Tunisian Coin Denominations (Cnumis Reference)</b></div>', unsafe_allow_html=True)
    st.write("")
    cat_cols = st.columns(len(ordered_denoms))
    for cw, denom in zip(cat_cols, ordered_denoms):
        with cw:
            st.markdown(
                f'<div class="drawer-card-active" style="min-height:98px;">'
                f'{coin_disc_html(denom)}'
                f'<div class="drawer-sub">{COIN_VALUES[denom]} mil.</div>'
                f'</div>',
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

    # --- Executive Money & Coin KPI Row ---
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f'<div class="kpi-vault"><div class="kpi-lbl">💰 Total (TND)</div>'
            f'<div class="kpi-val">{total_tnd_str} TND</div>'
            f'<div class="kpi-sub">{result["total_millimes"]} millimes (exact integer sum)</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-lbl">🪙 Number of coins</div>'
            f'<div class="kpi-val">{result["n_coins"]}</div>'
            f'<div class="kpi-sub">{sum(1 for v in result["counts"].values() if v > 0)} active denominations</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        review_txt = f"{low_conf_count} flagged (&lt;25%)" if use_yolo else "Rule-based"
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-lbl">🛡️ Teller Audit</div>'
            f'<div class="kpi-val">{review_txt}</div>'
            f'<div class="kpi-sub">Engine: {"YOLO11n v2" if use_yolo else "OpenCV"}</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-lbl">⚡ Processing Speed</div>'
            f'<div class="kpi-val">{infer_ms:.0f} ms</div>'
            f'<div class="kpi-sub">CPU inference time</div></div>',
            unsafe_allow_html=True,
        )

    # --- Optional Teller Variance Check ---
    if declared_tnd > 0:
        declared_millimes = int(round(declared_tnd * 1000))
        diff_millimes = result["total_millimes"] - declared_millimes
        st.write("")
        if diff_millimes == 0:
            st.markdown(
                f'<div class="reconcile-ok">✅ DEPOSIT VERIFIED — Counted {total_tnd_str} TND matches client slip {format_tnd(declared_millimes)} TND (0 millimes variance).</div>',
                unsafe_allow_html=True,
            )
        else:
            sign = "+" if diff_millimes > 0 else "-"
            st.markdown(
                f'<div class="reconcile-diff">⚠️ CASH-DESK VARIANCE — Client slip: {format_tnd(declared_millimes)} TND | '
                f'Counted: {total_tnd_str} TND | Variance: {sign}{format_tnd(abs(diff_millimes))} TND ({sign}{abs(diff_millimes)} millimes).</div>',
                unsafe_allow_html=True,
            )

    st.write("")
    col_orig, col_pred = st.columns(2)
    with col_orig:
        st.subheader("Original Tray Photo")
        st.image(rgb, use_container_width=True)
    with col_pred:
        st.subheader("AI Detection & Denomination Overlay")
        st.image(annotated_rgb, use_container_width=True)

    # --- Metallic 9-Coin Cash Drawer ---
    st.subheader("🪙 Cash Drawer Strip (Tunisian Coin Sorter)")
    tile_cols = st.columns(len(ordered_denoms))
    for col_widget, denom in zip(tile_cols, ordered_denoms):
        qty = result["counts"][denom]
        sub_m = result["subtotals_millimes"][denom]
        css_cls = "drawer-card-active" if qty > 0 else "drawer-card"
        with col_widget:
            st.markdown(
                f'<div class="{css_cls}">'
                f'{coin_disc_html(denom)}'
                f'<div class="drawer-qty">× {qty}</div>'
                f'<div class="drawer-sub">{format_tnd(sub_m)} TND</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.write("")
    tab_slip, tab_audit, tab_compare = st.tabs([
        "💵 Cash-Desk Deposit Slip & Value Split",
        "🔍 Per-Coin Audit (#ID)",
        "⚖️ Approach A vs B Live Comparison",
    ])

    with tab_slip:
        rows = [
            {
                "Denomination": DISPLAY_NAMES[denom],
                "Unit (mil.)": COIN_VALUES[denom],
                "Count": result["counts"][denom],
                "Subtotal (mil.)": result["subtotals_millimes"][denom],
                "Subtotal (TND)": format_tnd(result["subtotals_millimes"][denom]),
            }
            for denom in ordered_denoms
            if result["counts"][denom] > 0
        ]
        if rows:
            c_tbl, c_chart = st.columns([1.6, 1.0])
            with c_tbl:
                df_slip = pd.DataFrame(rows)
                st.dataframe(df_slip, use_container_width=True, hide_index=True)
                csv_bytes = build_receipt_csv(result, engine, file.name)
                st.download_button(
                    label="⬇️ Download Bank Audit Receipt (CSV)",
                    data=csv_bytes,
                    file_name=f"tnd_audit_{Path(file.name).stem}.csv",
                    mime="text/csv",
                )
            with c_chart:
                st.caption("Money Share by Denomination (TND)")
                chart_df = pd.DataFrame({
                    "Denomination": [COIN_VISUALS[d]["unit"] for d in ordered_denoms if result["counts"][d] > 0],
                    "Value (TND)": [result["subtotals_millimes"][d] / 1000.0 for d in ordered_denoms if result["counts"][d] > 0],
                }).set_index("Denomination")
                st.bar_chart(chart_df, color="#d4a024")
        else:
            st.warning("No coins detected at this confidence threshold.")

    with tab_audit:
        if detections:
            audit_rows = [
                {
                    "Box #": idx,
                    "Predicted Coin": DISPLAY_NAMES.get(d["label"], d["label"]),
                    "Confidence": f"{d['confidence']:.1%}" if use_yolo else f"circ {d.get('circularity', 0):.2f}",
                    "Teller Check": (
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
