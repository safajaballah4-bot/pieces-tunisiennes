"""Counting and money module.

Input: a list of detections, each one a dict with
    "label": str, "confidence": float, "box": [x1, y1, x2, y2]
Money is computed in integer millimes: total = sum(count * value).
Labels must be identical to docs/classes.csv.
"""

COIN_VALUES = {
    "10_millimes": 10,
    "20_millimes": 20,
    "50_millimes": 50,
    "100_millimes": 100,
    "200_millimes": 200,
    "500_millimes": 500,
    "1_dinar": 1000,
    "2_dinars": 2000,
    "5_dinars": 5000,
}


def format_tnd(millimes):
    """Convert integer millimes to a text in TND, e.g. 5300 -> '5.300'."""
    return f"{millimes // 1000}.{millimes % 1000:03d}"


def count_coins(detections, min_conf=0.0):
    """Count coins per label and compute subtotals and the total.

    Detections with confidence below min_conf are ignored (and counted).
    Detections with a label not in COIN_VALUES are not added (and listed).
    """
    counts = {label: 0 for label in COIN_VALUES}
    unknown_labels = []
    ignored_low_conf = 0

    for det in detections:
        label = det["label"]
        if det["confidence"] < min_conf:
            ignored_low_conf += 1
            continue
        if label not in COIN_VALUES:
            unknown_labels.append(label)
            continue
        counts[label] += 1

    subtotals = {label: counts[label] * COIN_VALUES[label] for label in COIN_VALUES}
    total_millimes = sum(subtotals.values())

    return {
        "counts": counts,
        "subtotals_millimes": subtotals,
        "n_coins": sum(counts.values()),
        "total_millimes": total_millimes,
        "total_tnd": format_tnd(total_millimes),
        "ignored_low_conf": ignored_low_conf,
        "unknown_labels": unknown_labels,
    }