"""E1: group existing FER predictions by predeclared illumination proxies."""

import argparse
import csv
import hashlib
import json
import os
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from src.emotion_recognition.svm_fer_classifier import EMOTIONS
from src.evaluation.evaluate import FAILED
from src.experiment_utils import (
    THRESHOLDS,
    TIERS,
    image_path,
    measure_illumination,
    read_face,
    write_csv,
)


def read_predictions(run_dir: Path, data_dir: Path, feature_type: str) -> tuple[dict, dict]:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if summary.get("feature_type", "lbp") != feature_type:
        raise ValueError(f"Wrong feature type for {run_dir}; expected {feature_type}.")
    if summary.get("input_mode") != "cropped_faces":
        raise ValueError("Cached E1 requires both evaluations to use cropped_faces mode.")
    if Path(summary["data_dir"]).resolve() != data_dir.resolve():
        raise ValueError(f"Evaluation dataset does not match --data-dir: {run_dir}")
    rows = {}
    with (run_dir / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"file", "true_label", "predicted_label", "error"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing prediction CSV columns in {run_dir}")
        for row in reader:
            name = row["file"]
            image_path(data_dir, name)
            if name in rows:
                raise ValueError(f"Duplicate prediction filename: {name}")
            if row["true_label"] not in EMOTIONS:
                raise ValueError(f"Unknown reference label in {name}")
            folder = Path(name).parts[0]
            expected_label = {"angry": "anger", "happy": "happiness", "sad": "sadness"}.get(
                folder, folder
            )
            if row["true_label"] != expected_label:
                raise ValueError(f"Reference label does not match image folder: {name}")
            if row["predicted_label"] not in EMOTIONS and not (
                row["predicted_label"] == FAILED and row["error"]
            ):
                raise ValueError(f"Invalid predicted label in {name}")
            if row["error"] and row["predicted_label"] != FAILED:
                raise ValueError(f"Inconsistent processing error in {name}")
            rows[name] = row
    if not rows or len(rows) != summary["total_images"]:
        raise ValueError(f"Prediction count does not match summary in {run_dir}")
    correct = sum(r["true_label"] == r["predicted_label"] for r in rows.values())
    errors = sum(bool(r["error"]) for r in rows.values())
    if (
        not np.isclose(correct / len(rows), summary["accuracy"])
        or errors != summary["failed_images"]
    ):
        raise ValueError(f"Prediction metrics do not match summary in {run_dir}")
    return summary, rows


def make_figures(
    output: Path, data_dir: Path, rows: list[dict], metrics: list[dict], cases: list[dict]
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, key, title in zip(
        axes, ("accuracy", "macro_f1"), ("Accuracy", "Macro-F1 (fixed 7 labels)")
    ):
        for model, color in (("hog", "#c66b24"), ("lbp", "#256b8c")):
            values = [
                row[f"{model}_{key}"] if row[f"{model}_{key}"] is not None else np.nan
                for row in metrics
            ]
            ax.plot(TIERS, values, marker="o", label=model.upper(), color=color)
        ax.set(title=title, ylim=(0, 1), xlabel="Illumination proxy tier")
        ax.set_xticks(range(3), [f"{t}\nn={m['images']}" for t, m in zip(TIERS, metrics)])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.2)
        ax.legend()
    fig.suptitle("E1: cached predictions on original images; tiers are heuristic proxies")
    fig.savefig(output / "tier_metrics.png", dpi=180)
    plt.close(fig)

    counts = np.array([[m["class_counts"][label] for label in EMOTIONS] for m in metrics])
    shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(10, 3.7), layout="constrained")
    heat = ax.imshow(shares, cmap="Blues", vmin=0, vmax=max(0.3, float(shares.max())))
    ax.set_xticks(range(7), EMOTIONS, rotation=25, ha="right")
    ax.set_yticks(range(3), [f"{t} (n={m['images']})" for t, m in zip(TIERS, metrics)])
    ax.set_title("Class mix within each tier (count and percentage)")
    for i in range(3):
        for j in range(7):
            ax.text(
                j, i, f"{counts[i, j]}\n{shares[i, j]:.0%}", ha="center", va="center", fontsize=9
            )
    fig.colorbar(heat, ax=ax, label="Share within tier")
    fig.savefig(output / "class_distribution.png", dpi=180)
    plt.close(fig)

    rng = random.Random(42)
    fig, axes = plt.subplots(3, 4, figsize=(10, 8), layout="constrained")
    audit_rows = []
    for tier, row_axes in zip(TIERS, axes):
        pool = [r for r in rows if r["tier"] == tier]
        examples = rng.sample(pool, min(4, len(pool)))
        audit_rows.extend(examples)
        for index, ax in enumerate(row_axes):
            ax.axis("off")
            if index < len(examples):
                row = examples[index]
                ax.imshow(read_face(data_dir, row["file"]), cmap="gray", vmin=0, vmax=255)
                ax.set_title(
                    f"{tier} | {row['true_label']}\nstd={row['std_gray']:.1f}, dark={row['shadow_ratio']:.1%}",
                    fontsize=9,
                )
            else:
                ax.text(0.5, 0.5, f"{tier}: no further samples", ha="center", va="center")
    fig.suptitle("Tier audit samples (seed 42; selected without prediction correctness)")
    fig.savefig(output / "tier_examples.png", dpi=180)
    plt.close(fig)
    write_csv(output / "tier_examples.csv", audit_rows, list(rows[0]))

    fig, axes = plt.subplots(
        max(1, len(cases)),
        3,
        figsize=(10, max(3, 3 * len(cases))),
        squeeze=False,
        layout="constrained",
    )
    if not cases:
        for ax in axes[0]:
            ax.axis("off")
        axes[0, 0].text(0, 0.5, "No measurable HOG errors available.")
    for row, row_axes in zip(cases, axes):
        face = read_face(data_dir, row["file"])
        gx = cv2.Sobel(face, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(face, cv2.CV_32F, 0, 1)
        views = (face, face < THRESHOLDS["dark_pixel_below"], np.hypot(gx, gy))
        titles = (
            f"{row['tier']} | true={row['true_label']}\nHOG={row['hog_prediction']}, LBP={row['lbp_prediction']}",
            "Dark pixels < 40 (proxy)",
            "Sobel gradient magnitude",
        )
        for ax, view, title in zip(row_axes, views, titles):
            ax.imshow(view, cmap="gray" if title != titles[2] else "magma")
            ax.set_title(title, fontsize=10)
            ax.axis("off")
    fig.suptitle("HOG failure examples: manual review needed to attribute cause to lighting")
    fig.savefig(output / "failure_examples.png", dpi=180)
    plt.close(fig)


def run_e1(data_dir: Path, hog_run: Path, lbp_run: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite E1 results: {output}")
    hog_summary, hog = read_predictions(hog_run, data_dir, "hog")
    lbp_summary, lbp = read_predictions(lbp_run, data_dir, "lbp")
    if set(hog) != set(lbp) or any(hog[k]["true_label"] != lbp[k]["true_label"] for k in hog):
        raise ValueError("HOG and LBP predictions must cover exactly the same files and labels.")
    files = {
        p.relative_to(data_dir).as_posix()
        for p in data_dir.glob("*/*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }
    if files != set(hog):
        raise ValueError(
            "Cached predictions do not cover the current dataset exactly. Evaluate it again."
        )
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, name in enumerate(sorted(hog), 1):
        row = {
            "file": name,
            "true_label": hog[name]["true_label"],
            "tier": "unassigned",
            "std_gray": "",
            "shadow_ratio": "",
            "mean_gray": "",
            "measurement_error": "",
            "hog_prediction": hog[name]["predicted_label"],
            "lbp_prediction": lbp[name]["predicted_label"],
        }
        row["hog_correct"] = row["hog_prediction"] == row["true_label"]
        row["lbp_correct"] = row["lbp_prediction"] == row["true_label"]
        try:
            row.update(measure_illumination(read_face(data_dir, name)))
        except (ValueError, OSError) as exc:
            row["measurement_error"] = str(exc)
        rows.append(row)
        if index % 500 == 0 or index == len(hog):
            print(f"Measured illumination {index}/{len(hog)}", file=sys.stderr, flush=True)
    write_csv(output / "strata.csv", rows, list(rows[0]))

    metrics, class_rows = [], []
    for tier in TIERS:
        selected = [r for r in rows if r["tier"] == tier]
        counts = Counter(r["true_label"] for r in selected)
        result = {
            "tier": tier,
            "images": len(selected),
            "classes_present": len(counts),
            "class_counts": {label: counts[label] for label in EMOTIONS},
        }
        for model in ("hog", "lbp"):
            truth = [r["true_label"] for r in selected]
            predicted = [r[f"{model}_prediction"] for r in selected]
            result[f"{model}_accuracy"] = (
                float(accuracy_score(truth, predicted)) if selected else None
            )
            result[f"{model}_macro_f1"] = (
                float(
                    f1_score(
                        truth, predicted, labels=list(EMOTIONS), average="macro", zero_division=0
                    )
                )
                if selected
                else None
            )
        metrics.append(result)
        class_rows.append({"tier": tier, "images": len(selected), **result["class_counts"]})
    fields = [
        "tier",
        "images",
        "classes_present",
        "hog_accuracy",
        "hog_macro_f1",
        "lbp_accuracy",
        "lbp_macro_f1",
    ]
    write_csv(
        output / "tier_metrics.csv", [{key: m[key] for key in fields} for m in metrics], fields
    )
    write_csv(output / "class_distribution.csv", class_rows, ["tier", "images", *EMOTIONS])

    pool = sorted(
        (r for r in rows if r["tier"] in TIERS and not r["hog_correct"]),
        key=lambda r: (-TIERS.index(r["tier"]), r["file"]),
    )
    cases, seen_labels = [], set()
    for row in pool:
        if row["true_label"] not in seen_labels:
            cases.append(row)
            seen_labels.add(row["true_label"])
        if len(cases) == 3:
            break
    if len(cases) < 3:
        cases.extend(r for r in pool if r not in cases)
        cases = cases[:3]
    write_csv(output / "failure_cases.csv", cases, list(rows[0]))

    def declining(key):
        values = [m[key] for m in metrics]
        return (
            all(a >= b for a, b in zip(values, values[1:]))
            if all(v is not None for v in values)
            else None
        )

    warnings = [
        "Global gray standard deviation and dark-pixel fraction are proxies, not measured illumination or ground-truth shadows.",
        "Thresholds were copied unchanged from the project proposal; they have not been calibrated or independently validated on development data.",
        "Class mix, pose, blur, skin/hair/background and annotation ambiguity can confound tier comparisons.",
        "Original prediction CSVs contain no image hashes; reuse assumes the source images have not changed since evaluation.",
        "Selected failures and gradient maps illustrate associations; they do not establish shadow-caused errors.",
    ]
    if any(m["classes_present"] < 7 for m in metrics):
        warnings.append(
            "At least one tier is empty or lacks emotion classes; fixed-seven-class Macro-F1 requires caution."
        )
    summary = {
        "started_at": started,
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_dir": str(data_dir.resolve()),
        "output_dir": str(output.resolve()),
        "thresholds": THRESHOLDS,
        "measurement_stage": "128x128 grayscale, before Gamma/DoG/contrast normalization",
        "total_images": len(rows),
        "unassigned_images": sum(r["tier"] == "unassigned" for r in rows),
        "tiers": metrics,
        "hog_accuracy_monotonic_nonincreasing": declining("hog_accuracy"),
        "hog_macro_f1_monotonic_nonincreasing": declining("hog_macro_f1"),
        "manual_illumination_audit_complete": False,
        "causal_illumination_claim_established": False,
        "failure_selection": "Up to three HOG errors, C3 then C2 then C1, distinct true labels first; filenames break ties.",
        "sources": {
            "hog": {"run": str(hog_run.resolve()), "evaluation": hog_summary},
            "lbp": {"run": str(lbp_run.resolve()), "evaluation": lbp_summary},
        },
        "prediction_csv_sha256": {
            name: hashlib.sha256((folder / "predictions.csv").read_bytes()).hexdigest()
            for name, folder in (("hog", hog_run), ("lbp", lbp_run))
        },
        "warnings": warnings,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_figures(output, data_dir, rows, metrics, cases)
    write_report(output, summary, hog_run, lbp_run, cases)
    return summary


def write_report(
    output: Path, summary: dict, hog_run: Path, lbp_run: Path, cases: list[dict]
) -> None:
    def link(path):
        return Path(os.path.relpath(path.resolve(), output.resolve())).as_posix()

    def score(value):
        return "N/A" if value is None else f"{value:.2%}"

    lines = [
        "# E1 — Phân tầng ánh sáng và kiểm chứng baseline",
        "",
        "- **Motivation/Background**: Kiểm tra liệu baseline suy giảm khi các chỉ báo ánh sáng khó tăng.",
        "- **Purpose**: Tổng hợp hai bộ dự đoán đã có theo tiêu chí phân tầng định trước.",
        "- **Overview Pipeline**: Ảnh xám gốc → đo chỉ báo → phân tầng → ghép dự đoán → tính chỉ số và xuất hình.",
        "- **Detailed Plan**: Nguồn và quy trình, chỉ số theo tầng, phân bố lớp, ảnh kiểm tra và ca lỗi.",
        f"- **References**: [HOG evaluation]({link(hog_run / 'summary.json')}), [LBP evaluation]({link(lbp_run / 'summary.json')}), [strata](strata.csv), [summary](summary.json).",
        f"- **Created**: {summary['finished_at']}",
        f"- **Last Updated**: {summary['finished_at']}",
        "",
        "---",
        "",
        "> **5W1H**",
        "> - **What**: E1 trên tập ảnh test đã được hai model dự đoán trước đó.",
        "> - **Why**: Kiểm tra xu hướng suy giảm baseline và tìm ví dụ để phân tích cơ chế.",
        f"> - **When**: Phân tầng {summary['started_at']} đến {summary['finished_at']}; thời điểm dự đoán gốc được giữ trong [summary](summary.json).",
        "> - **Where**: CPU local; hình và CSV được lưu cùng báo cáo.",
        "> - **Who**: Script E1 của dự án FER, phục vụ báo cáo BTL.",
        "> - **How**: Dùng cùng file/nhãn và chế độ cropped_faces. Không fit model, không chỉnh tham số hoặc ngưỡng theo kết quả test.",
        "",
        "## Tiêu chí cố định",
        "",
        "Đo trên ảnh xám 128×128 trước chuẩn hóa ánh sáng. Pixel tối có giá trị < 40. C1: std ≤ 25 và tỷ lệ tối ≤ 5%; C3: std > 50 hoặc tỷ lệ tối > 25%; C2: phần còn lại.",
        "",
        f"Tổng {summary['total_images']} ảnh; {summary['unassigned_images']} ảnh không đo được và được ghi rõ trong [strata.csv](strata.csv). Không mặc định tên C3 đồng nghĩa ngược sáng/bóng đổ thật.",
        "",
        "## Chỉ số theo tầng",
        "",
        "Accuracy = số dự đoán đúng / số ảnh trong tầng. Macro-F1 trung bình trên đủ bảy nhãn, zero_division=0. Lỗi xử lý của dự đoán gốc vẫn tính là sai. Tầng rỗng có N/A.",
        "",
        "| Tầng | Số ảnh | Số lớp có mẫu | HOG Accuracy | HOG Macro-F1 | LBP Accuracy | LBP Macro-F1 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in summary["tiers"]:
        lines.append(
            f"| {m['tier']} | {m['images']} | {m['classes_present']} | {score(m['hog_accuracy'])} | {score(m['hog_macro_f1'])} | {score(m['lbp_accuracy'])} | {score(m['lbp_macro_f1'])} |"
        )
    lines += [
        "",
        "![Chỉ số theo tầng](tier_metrics.png)",
        "",
        "## Kiểm tra phân bố lớp và cách phân tầng",
        "",
        "![Phân bố lớp](class_distribution.png)",
        "",
        "![Ảnh mẫu từng tầng](tier_examples.png)",
        "",
        "Ảnh mẫu được chọn bằng seed 42, không dựa vào đúng/sai. Cần rà mắt, tóc, nền, góc mặt và mờ; chúng có thể làm chỉ báo tăng mà không phải ánh sáng. Chưa có nhãn ánh sáng do người kiểm tra.",
        "",
        "## Các ca baseline sai để rà soát",
        "",
        "![Các ca lỗi](failure_examples.png)",
        "",
        "Các ví dụ được ưu tiên C3 rồi C2/C1, lấy lớp thật khác nhau trước. Mask pixel tối không phải ground-truth bóng đổ; gradient mạnh cũng có thể là biên biểu cảm thật.",
        "",
    ]
    for i, row in enumerate(cases, 1):
        original = Path(summary["data_dir"]) / row["file"]
        lines.append(
            f"{i}. [{row['file']}]({link(original)}): {row['tier']}, nhãn thật `{row['true_label']}`, HOG `{row['hog_prediction']}`, LBP `{row['lbp_prediction']}`; std={row['std_gray']:.2f}, pixel tối={row['shadow_ratio']:.2%}. Cần đối chiếu trực quan để phân biệt ánh sáng với góc nhìn/mờ/biểu cảm."
        )
    lines += [
        "",
        "## Kết luận và giới hạn",
        "",
        f"HOG Accuracy không tăng qua C1→C2→C3: **{summary['hog_accuracy_monotonic_nonincreasing']}**; HOG Macro-F1 không tăng: **{summary['hog_macro_f1_monotonic_nonincreasing']}**. Đây chỉ là mô tả các số đo, không phải kiểm định nhân quả hoặc ý nghĩa thống kê.",
        "",
        "**Chưa đủ bằng chứng khẳng định ánh sáng làm gãy baseline.** Cần xác minh tầng bằng ảnh thực tế và kiểm soát phân bố lớp/góc nhìn/mờ. Nếu kết quả không theo giả thuyết, giữ nguyên báo cáo; không đổi ngưỡng để ép baseline giảm.",
        "",
    ]
    lines.extend(f"- {warning}" for warning in summary["warnings"])
    lines += [
        "",
        "Tệp bổ sung: [chỉ số](tier_metrics.csv), [phân bố lớp](class_distribution.csv), [danh sách ảnh mẫu](tier_examples.csv), [các ca lỗi](failure_cases.csv).",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--hog-results", type=Path, required=True)
    parser.add_argument("--lbp-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("experiments/results") / datetime.now().strftime(
        "%Y%m%d_%H%M%S_E1"
    )
    try:
        summary = run_e1(args.data_dir, args.hog_results, args.lbp_results, output)
        print(
            json.dumps(
                {
                    "output_dir": str(output.resolve()),
                    "total_images": summary["total_images"],
                    "tiers": summary["tiers"],
                    "hog_accuracy_monotonic_nonincreasing": summary[
                        "hog_accuracy_monotonic_nonincreasing"
                    ],
                },
                indent=2,
            )
        )
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
