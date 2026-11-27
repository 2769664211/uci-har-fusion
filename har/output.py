import csv
import json

import numpy as np

from .data import LABELS

METHOD_NAMES = {
    "acc": "accelerometer_only",
    "gyro": "gyroscope_only",
    "concat": "feature_concat",
    "vote": "probability_fusion",
}


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def write_results(output, results, demo):
    output.mkdir(parents=True, exist_ok=True)
    main = results["main"]
    write_csv(output / "main_results.csv", ("method", "correct_windows", "accuracy_pct", "macro_f1_pct"), (
        (METHOD_NAMES[method], score["correct"], percentage(score["acc"]), percentage(score["f1"]))
        for method, score in main.items()
    ))

    missing_rows = []
    for condition in results["missing"]:
        for method in ("concat", "vote"):
            score = condition[method]
            missing_rows.append((
                percentage(condition["rate"]), condition["count"], METHOD_NAMES[method],
                percentage(score["acc"]), percentage(score["f1"]),
                percentage(main[method]["acc"] - score["acc"]), percentage(main[method]["f1"] - score["f1"]),
            ))
    write_csv(output / "missing_results.csv", (
        "gyro_missing_pct", "missing_windows", "method", "accuracy_pct",
        "macro_f1_pct", "accuracy_drop_pp", "macro_f1_drop_pp",
    ), missing_rows)
    write_csv(output / "fusion_confusion_matrix.csv", ("true_vs_predicted", *LABELS), (
        (activity, *counts) for activity, counts in zip(LABELS, main["vote"]["cm"])
    ))
    (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(output / "demo_bundle.npz", **demo)
    (output / "missing_macro_f1.svg").write_text(missing_curve(results["missing"]), encoding="utf-8")


def percentage(fraction):
    return f"{fraction * 100:.2f}"


def missing_curve(conditions):
    width, height = 800, 460
    left, right, top, bottom = 85, 750, 86, 336
    minimum, maximum = 0.70, 0.86

    def x(rate):
        return left + rate * (right - left)

    def y(score):
        return bottom - (score - minimum) / (maximum - minimum) * (bottom - top)

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
        '<title>Macro-F1 as gyroscope windows are masked on UCI HAR</title>',
        '<desc>Probability fusion drops less than feature concatenation when gyroscope windows are missing.</desc>',
        '<rect width="800" height="460" fill="#fff"/>',
        '<g font-family="Arial, sans-serif" fill="#193147" font-size="15">',
        '<text x="85" y="37" font-size="22" font-weight="bold">Gyroscope missingness and Macro-F1</text>',
        '<text x="85" y="65">Macro-F1 (%)</text>',
    ]
    for tick in (0.70, 0.74, 0.78, 0.82, 0.86):
        ordinate = y(tick)
        elements += [
            f'<path d="M {left} {ordinate:.1f} H {right}" stroke="#dae1e8"/>',
            f'<text x="72" y="{ordinate + 5:.1f}" text-anchor="end">{tick * 100:.0f}</text>',
        ]
    for condition in conditions:
        rate = condition["rate"]
        elements.append(f'<text x="{x(rate):.1f}" y="360" text-anchor="middle">{rate:.0%}</text>')
    elements.append('<text x="417" y="391" text-anchor="middle">Gyroscope windows missing</text>')
    for method, color, label, legend_x in (
        ("concat", "#a14f27", "Feature concatenation", 148),
        ("vote", "#075f97", "Probability fusion with fallback", 398),
    ):
        coordinates = [(x(r["rate"]), y(r[method]["f1"])) for r in conditions]
        points = " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy in coordinates)
        elements.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        for cx, cy in coordinates:
            elements.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{color}"/>')
        elements += [
            f'<path d="M {legend_x} 423 h 24" stroke="{color}" stroke-width="3"/>',
            f'<text x="{legend_x + 32}" y="428">{label}</text>',
        ]
    elements.extend(("</g>", "</svg>"))
    return "\n".join(elements) + "\n"
