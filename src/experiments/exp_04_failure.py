"""E4: paired synthetic lighting stress test of frozen HOG and LBP models."""

import argparse
import csv
import gc
import json
import platform
from collections import Counter
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from src.emotion_recognition.svm_fer_classifier import (
    BASELINE_MODEL_PATH,
    DEFAULT_MODEL_PATH,
    EMOTIONS,
    FEATURE_SPECS,
    load_classifier,
)
from src.experiment_utils import SEED, file_hash, read_face, save_csv, save_json, score_rows
from src.pipeline import extract_features


def conditions() -> list[dict]:
    return (
        [{"name": "original", "family": "original", "value": None}]
        + [{"name": f"mean_{v}", "family": "mean_cap", "value": v} for v in (20, 15, 10, 5, 2, 0)]
        + [
            {"name": f"shadow_{v}", "family": "left_shadow", "value": v / 100}
            for v in (25, 50, 75, 90, 100)
        ]
    )


def degrade(face: np.ndarray, condition: dict) -> np.ndarray:
    if face.shape != (128, 128) or face.dtype != np.uint8:
        raise ValueError("Expected an unnormalized 128x128 uint8 grayscale face.")
    family, value = condition["family"], condition["value"]
    if family == "original":
        return face.copy()
    if value is None or not np.isfinite(value):
        raise ValueError("Degradation level must be finite.")
    if family == "mean_cap":
        if not 0 <= value <= 255:
            raise ValueError("Mean cap must be in [0,255].")
        mean = float(face.mean())
        factor = min(1.0, value / mean) if mean else 0.0
        return np.floor(face.astype(np.float64) * factor).clip(0, 255).astype(np.uint8)
    if family == "left_shadow":
        if not 0 <= value <= 1:
            raise ValueError("Shadow fraction must be in [0,1].")
        result = face.copy()
        result[:, : round(128 * value)] = 0
        return result
    raise ValueError(f"Unknown degradation family: {family}")


def select_test(data_dir: Path, max_samples: int) -> tuple[list[dict], int]:
    if not data_dir.is_dir() or data_dir.name.lower() in {"train", "validation"}:
        raise ValueError("E4 needs held-out evaluation images, not the model training directory.")
    if max_samples < 0:
        raise ValueError("--max-samples must be nonnegative; 0 means all evaluation images.")
    aliases = {"angry": "anger", "happy": "happiness", "sad": "sadness"}
    folders = sorted(p for p in data_dir.iterdir() if p.is_dir())
    if len(folders) != 7 or {aliases.get(p.name, p.name) for p in folders} != set(EMOTIONS):
        raise ValueError("Evaluation data must have exactly seven labeled emotion folders.")
    samples = [
        {
            "file": path.relative_to(data_dir).as_posix(),
            "true_label": aliases.get(folder.name, folder.name),
        }
        for folder in folders
        for path in sorted(folder.iterdir())
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if {r["true_label"] for r in samples} != set(EMOTIONS):
        raise ValueError("Every emotion needs at least one evaluation image.")
    total = len(samples)
    if max_samples and max_samples < total:
        samples, _ = train_test_split(
            samples,
            train_size=max_samples,
            stratify=[r["true_label"] for r in samples],
            random_state=SEED,
        )
    if {r["true_label"] for r in samples} != set(EMOTIONS):
        raise ValueError("Selected test subset must include all seven classes.")
    samples = sorted(samples, key=lambda r: r["file"])
    for row in samples:
        row["sha256"] = file_hash(data_dir / row["file"])
    return samples, total


def predict_level(
    classifier,
    kind: str,
    faces: list[np.ndarray],
    samples: list[dict],
    condition: dict,
    black_prediction: str | None,
) -> list[dict]:
    is_black = (condition["family"] == "mean_cap" and condition["value"] == 0) or (
        condition["family"] == "left_shadow" and condition["value"] == 1
    )
    if is_black and black_prediction is None:
        black_prediction = str(
            classifier.predict(
                extract_features(np.zeros((128, 128), dtype=np.uint8), feature_type=kind).reshape(
                    1, -1
                )
            )[0]
        )
    rows = []
    for start in range(0, len(samples), 64):
        images = [degrade(face, condition) for face in faces[start : start + 64]]
        predicted = (
            [black_prediction] * len(images)
            if is_black
            else classifier.predict(
                np.stack([extract_features(image, feature_type=kind) for image in images])
            )
        )
        for sample, image, prediction in zip(samples[start : start + 64], images, predicted):
            rows.append(
                {
                    "file": sample["file"],
                    "true_label": sample["true_label"],
                    "prediction": str(prediction),
                    "actual_mean_gray": float(image.mean()),
                    "unique_intensities": int(
                        np.count_nonzero(np.bincount(image.ravel(), minlength=256))
                    ),
                    "masked_fraction": round(128 * condition["value"]) / 128
                    if condition["family"] == "left_shadow"
                    else 0.0,
                }
            )
        if len(rows) % 256 == 0 or len(rows) == len(samples):
            print(f"Predicted {kind}/{condition['name']}: {len(rows)}/{len(samples)}", flush=True)
    return rows


def validate_cached(rows: list[dict], samples: list[dict], metrics: dict) -> None:
    if len(rows) != len(samples) or {r["file"]: r["true_label"] for r in rows} != {
        r["file"]: r["true_label"] for r in samples
    }:
        raise ValueError("Cached predictions do not cover the selected test images exactly.")
    if any(r["prediction"] not in EMOTIONS for r in rows):
        raise ValueError("Invalid cached prediction label.")
    if any(not np.isclose(v, metrics[k]) for k, v in score_rows(rows).items()):
        raise ValueError("Cached metrics do not match predictions.")


def run_e4(
    data_dir: Path,
    models: dict[str, Path],
    output: Path,
    *,
    max_samples: int = 350,
    resume: bool = False,
) -> dict:
    if output.exists() and not resume:
        raise FileExistsError(f"Refusing to overwrite E4 results: {output}")
    if resume and not output.is_dir():
        raise ValueError("--resume requires an existing E4 directory.")
    if set(models) != {"hog", "lbp"}:
        raise ValueError("E4 requires both frozen HOG and LBP models.")
    samples, total = select_test(data_dir, max_samples)
    print(
        f"E4: selected {len(samples)}/{total} held-out images; hashing frozen models...", flush=True
    )
    protocol = {
        "version": 1,
        "seed": SEED,
        "data_dir": str(data_dir.resolve()),
        "max_samples": max_samples,
        "total_available_images": total,
        "samples": samples,
        "conditions": conditions(),
        "models": {
            kind: {
                "path": str(path.resolve()),
                "sha256": file_hash(path),
                "feature_version": FEATURE_SPECS[kind][1],
            }
            for kind, path in models.items()
        },
        "environment": {
            "python": platform.python_version(),
            **{
                p: version(p)
                for p in (
                    "numpy",
                    "scikit-learn",
                    "scipy",
                    "joblib",
                    "Pillow",
                    "opencv-python-headless",
                    "matplotlib",
                )
            },
        },
        "transforms": "After 128x128 grayscale preparation, before features. Mean: floor(image*min(1,cap/original_mean)), zero stays zero. Shadow: zero left round(128*fraction) columns; no JPEG re-encoding.",
    }
    if resume:
        if json.loads((output / "protocol.json").read_text(encoding="utf-8")) != protocol:
            raise ValueError(
                "E4 resume protocol mismatch: data, model, split or environment changed."
            )
    else:
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "protocol.json", protocol)
        save_csv(output / "samples.csv", samples)
        save_json(
            output / "started.json",
            {"started_at": datetime.now().astimezone().isoformat(timespec="seconds")},
        )
    faces = [read_face(data_dir, row["file"]) for row in samples]
    results = []
    for kind in ("hog", "lbp"):
        classifier = None
        black_prediction = None
        original_scores = None
        for condition in conditions():
            name = condition["name"]
            checkpoint_path = output / f"result_{kind}_{name}.json"
            predictions_path = output / f"predictions_{kind}_{name}.csv"
            if checkpoint_path.exists():
                checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                if (
                    checkpoint["condition"] != condition
                    or checkpoint["model"] != kind
                    or file_hash(predictions_path) != checkpoint["predictions_sha256"]
                ):
                    raise ValueError(f"E4 checkpoint mismatch: {kind}/{name}")
                with predictions_path.open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                metrics = checkpoint["metrics"]
                validate_cached(rows, samples, metrics)
                print(f"Reusing {kind}/{name}", flush=True)
            else:
                if classifier is None:
                    print(f"Loading frozen model: {kind}", flush=True)
                    classifier = load_classifier(models[kind], feature_type=kind)
                start = perf_counter()
                print(f"Evaluating {kind}/{name}", flush=True)
                rows = predict_level(classifier, kind, faces, samples, condition, black_prediction)
                metrics = {
                    "model": kind,
                    "condition": name,
                    "family": condition["family"],
                    "requested_level": condition["value"],
                    "images": len(rows),
                    **score_rows(rows),
                    "actual_mean_gray": float(np.mean([r["actual_mean_gray"] for r in rows])),
                    "masked_fraction": rows[0]["masked_fraction"],
                    "all_black_images": sum(
                        r["unique_intensities"] == 1 and r["actual_mean_gray"] == 0 for r in rows
                    ),
                    "unique_predictions": len({r["prediction"] for r in rows}),
                    "evaluation_seconds": perf_counter() - start,
                }
                save_csv(predictions_path, rows)
                save_json(
                    checkpoint_path,
                    {
                        "model": kind,
                        "condition": condition,
                        "metrics": metrics,
                        "predictions_sha256": file_hash(predictions_path),
                    },
                )
            if name == "mean_0":
                black_prediction = rows[0]["prediction"]
                if len({r["prediction"] for r in rows}) != 1:
                    raise ValueError("Identical black inputs must produce identical predictions.")
            if name == "original":
                original_scores = metrics
            results.append(
                {
                    **metrics,
                    "delta_accuracy_pp": 100 * (metrics["accuracy"] - original_scores["accuracy"]),
                    "delta_macro_f1_pp": 100 * (metrics["macro_f1"] - original_scores["macro_f1"]),
                }
            )
            print(
                f"Completed {kind}/{name}: accuracy={metrics['accuracy']:.4f}, macro-F1={metrics['macro_f1']:.4f}",
                flush=True,
            )
        del classifier
        gc.collect()
    save_csv(output / "metrics.csv", results)
    summary = {
        **json.loads((output / "started.json").read_text(encoding="utf-8")),
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "images": len(samples),
        "available_test_images": total,
        "subset_study": len(samples) < total,
        "seed": SEED,
        "class_counts": dict(Counter(r["true_label"] for r in samples)),
        "results": results,
        "models_retrained": False,
        "test_used": True,
        "protocol": "Paired fixed test subset, no fitting, no tuning or image selection by prediction correctness; original evaluated freshly. Conditions fixed in advance. Synthetic pixels are not measured lux or a physical camera exposure model.",
    }
    save_json(output / "summary.json", summary)
    write_report(output, summary, faces, samples)
    return summary


def write_report(output: Path, summary: dict, faces: list[np.ndarray], samples: list[dict]) -> None:
    lookup = {(r["model"], r["condition"]): r for r in summary["results"]}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    for row_axes, names, labels, title in (
        (
            axes[0],
            ["original", *[f"mean_{v}" for v in (20, 15, 10, 5, 2, 0)]],
            ["Original", "≤20", "≤15", "≤10", "≤5", "≤2", "0"],
            "Mean grayscale cap (8-bit pixels)",
        ),
        (
            axes[1],
            ["original", *[f"shadow_{v}" for v in (25, 50, 75, 90, 100)]],
            ["0%", "25%", "50%", "75%", "90%", "100%"],
            "Left black mask: requested area",
        ),
    ):
        for ax, key in zip(row_axes, ("accuracy", "macro_f1")):
            for kind, color in (("hog", "#c66b24"), ("lbp", "#256b8c")):
                ax.plot(
                    range(len(names)),
                    [lookup[kind, n][key] for n in names],
                    marker="o",
                    label=kind.upper(),
                    color=color,
                )
            ax.set(ylim=(0, 1), title=f"{title}: {key}")
            ax.set_xticks(range(len(names)), labels)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", alpha=0.2)
            ax.legend()
    fig.savefig(output / "failure_curves.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, 7, figsize=(15, 5), layout="constrained")
    specs = conditions()
    groups = (
        [specs[0], *[c for c in specs if c["family"] == "mean_cap"]],
        [specs[0], *[c for c in specs if c["family"] == "left_shadow"]],
    )
    for row_axes, group in zip(axes, groups):
        for ax in row_axes:
            ax.axis("off")
        for ax, condition in zip(row_axes, group):
            image = degrade(faces[0], condition)
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{condition['name']}\nmean={image.mean():.2f}", fontsize=9)
    fig.suptitle(f"Fixed sample selected by filename: {samples[0]['file']}; gray scale 0..255")
    fig.savefig(output / "degradation_examples.png", dpi=150)
    plt.close(fig)

    cases = []
    seen_labels = set()
    condition_map = {c["name"]: c for c in specs}
    for kind, name in (("hog", "mean_20"), ("hog", "shadow_50"), ("lbp", "shadow_25")):
        with (output / f"predictions_{kind}_original.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            originals = {r["file"]: r for r in csv.DictReader(stream)}
        with (output / f"predictions_{kind}_{name}.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            for row in csv.DictReader(stream):
                original = originals[row["file"]]
                if (
                    original["prediction"] == row["true_label"]
                    and row["prediction"] != row["true_label"]
                    and row["true_label"] not in seen_labels
                ):
                    cases.append(
                        {
                            **row,
                            "model": kind,
                            "condition": name,
                            "original_prediction": original["prediction"],
                        }
                    )
                    seen_labels.add(row["true_label"])
                    break
    save_json(
        output / "failure_cases.json",
        {
            "selection": "Post-evaluation illustrations, up to one original-correct/degraded-wrong case in each slot: HOG/mean20, HOG/shadow50, LBP/shadow25; distinct true labels, filename order. Does not change the test sample or metrics; not frequency estimates.",
            "cases": cases,
        },
    )
    fig, axes = plt.subplots(
        max(1, len(cases)),
        2,
        figsize=(8, max(3, 3 * len(cases))),
        squeeze=False,
        layout="constrained",
    )
    for row_axes in axes:
        for ax in row_axes:
            ax.axis("off")
    index_by_file = {r["file"]: i for i, r in enumerate(samples)}
    for row_axes, case in zip(axes, cases):
        face = faces[index_by_file[case["file"]]]
        for ax, image, title in zip(
            row_axes,
            (face, degrade(face, condition_map[case["condition"]])),
            (
                f"true={case['true_label']}\noriginal={case['original_prediction']}",
                f"{case['model']}/{case['condition']}\nprediction={case['prediction']}",
            ),
        ):
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            ax.set_title(title)
    if not cases:
        axes[0, 0].text(0, 0.5, "No eligible failure examples in the fixed selection.")
    fig.savefig(output / "failure_examples.png", dpi=150)
    plt.close(fig)

    stamp = summary["finished_at"]
    lines = [
        "# E4 — Kiểm tra giới hạn khi giảm sáng và tăng vùng tối",
        "",
        "- **Motivation/Background**: E1–E3 chưa xác nhận lợi ích ánh sáng trong mọi tình huống.",
        "- **Purpose**: Đo độ suy giảm của hai pipeline đóng băng trên cùng ảnh khi thay đổi pixel có kiểm soát.",
        "- **Overview Pipeline**: Lấy mẫu test cố định → biến đổi ảnh xám → features/SVM hiện có → đường cong và ca lỗi.",
        "- **Detailed Plan**: Giao thức, chỉ số, ảnh minh họa và giới hạn diễn giải.",
        "- **References**: [Giao thức/model hash](protocol.json), [ảnh và hash](samples.csv), [CSV chỉ số](metrics.csv), [ca lỗi](failure_cases.json).",
        f"- **Created**: {stamp}",
        f"- **Last Updated**: {stamp}",
        "",
        "> **5W1H**",
        "> - **What**: Accuracy/Macro-F1 HOG và LBP ở ảnh gốc và 11 điều kiện suy giảm, hai chuỗi khảo sát riêng.",
        "> - **Why**: Kiểm tra giới hạn giữ thông tin và độ nhạy của pipeline, không đặt trước ngưỡng gãy.",
        f"> - **When**: {summary['started_at']} đến {stamp}; seed {SEED}, checkpoint từng model/điều kiện.",
        "> - **Where**: CPU local; model, môi trường và hash nằm trong protocol.json.",
        "> - **Who**: Script E4 của dự án FER, phục vụ BTL.",
        "> - **How**: Mẫu phân tầng theo nhãn từ test, giữ cùng ảnh ở mọi mức; không fit, không chỉnh tham số, không chọn ảnh theo dự đoán đúng/sai. Ảnh gốc được dự đoán lại mới.",
        "",
        f"**{summary['images']}/{summary['available_test_images']} ảnh test**; khảo sát tập con: **{summary['subset_study']}**. Cơ cấu nhãn: `{json.dumps(summary['class_counts'], ensure_ascii=False)}`. Model LBP vẫn dùng Gamma=0.2/DoG=(1,4)/Spatial LBP; HOG dùng ảnh xám thô. Đây là kiểm tra model đã đóng băng, không dùng để chọn tham số từ test.",
        "",
        "Giảm sáng: scale toàn ảnh để mean **không vượt** mức yêu cầu rồi floor về uint8; ảnh vốn tối hơn giữ nguyên, ảnh đen giữ đen. Mean thực đo có thể thấp hơn cap khoảng một mức do lượng tử hóa. Vùng che đen: mask cứng bên trái, chiều rộng round(128×tỷ lệ); mức 90% thực tế che 115/128 cột. Hai biến đổi được đo riêng, sau resize128 và trước features, không mã hóa JPEG lại.",
        "",
        "Accuracy = số đúng / tổng ảnh; Macro-F1 = trung bình F1 đủ bảy nhãn, zero_division=0. Δ là điểm phần trăm so với ảnh gốc của cùng model. Mean là trung bình mức xám thực đo của tập ở điều kiện đó; không phải lux. Mức original trong biểu đồ mask tương ứng 0% che.",
        "",
        "![Đường cong suy giảm](failure_curves.png)",
        "",
        "| Model | Điều kiện | Accuracy | Macro-F1 | Δ Acc (điểm %) | Δ F1 (điểm %) | Mean thực đo |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary["results"]:
        lines.append(
            f"| {r['model']} | {r['condition']} | {r['accuracy']:.2%} | {r['macro_f1']:.2%} | {r['delta_accuracy_pp']:+.2f} | {r['delta_macro_f1_pp']:+.2f} | {r['actual_mean_gray']:.2f} |"
        )
    lines += ["", "## Quan sát kết quả", ""]
    for kind in ("hog", "lbp"):
        worst = min(
            (r for r in summary["results"] if r["model"] == kind), key=lambda r: r["macro_f1"]
        )
        lines.append(
            f"- `{kind}`: Macro-F1 thấp nhất trong các mức đã thử ở `{worst['condition']}` ({worst['macro_f1']:.2%}), chênh {worst['delta_macro_f1_pp']:+.2f} điểm phần trăm so với ảnh gốc. Đây là mức thấp nhất quan sát được, không phải ngưỡng lux hoặc ngưỡng thất bại phổ quát."
        )
    better = [
        c["name"]
        for c in specs
        if lookup["lbp", c["name"]]["macro_f1"] > lookup["hog", c["name"]]["macro_f1"]
    ]
    lines += [
        f"- LBP có Macro-F1 cao hơn HOG tại: `{', '.join(better) if better else 'không có mức nào'}`. Chỉ mô tả các mức trên mẫu này, chưa có kiểm định hoặc nhiều seed.",
        "",
        "**Ảnh đen hoàn toàn không còn thông tin khuôn mặt.** Với mean_0 và shadow_100, mọi ảnh có cùng pixel; pipeline dự đoán một nhãn cố định. Accuracy còn lại là tỷ lệ nhãn đó trong tập, không phải khả năng nhận ra biểu cảm trên ảnh đen. Hai điều kiện cùng đầu vào đen được dùng chung một dự đoán/model để tránh tính lặp; nhãn tham chiếu vẫn giữ cho từng ảnh.",
        "",
        "## Ảnh minh họa",
        "",
        "![Các mức suy giảm](degradation_examples.png)",
        "",
        "## Ca dự đoán từ đúng thành sai",
        "",
        "![Các ca lỗi](failure_examples.png)",
        "",
        "Các ví dụ minh họa được chọn sau khi đánh giá theo quy tắc trong failure_cases.json để có cả hai model, không dùng để ước lượng tần suất hoặc kết luận đại diện cho toàn tập. Mất chi tiết do lượng tử hóa hoặc che khuất có thể làm thay đổi biểu hiện nhìn thấy, trong khi nhãn dataset vẫn giữ nguyên.",
        "",
    ]
    for case in cases:
        lines.append(
            f"- `{case['file']}`: {case['model']}/{case['condition']}, nhãn dataset `{case['true_label']}`, ảnh gốc `{case['original_prediction']}` → ảnh suy giảm `{case['prediction']}`; mean={float(case['actual_mean_gray']):.2f}, số mức xám={case['unique_intensities']}."
        )
    lines += [
        "",
        "## Giới hạn",
        "",
        "- Lượt local mặc định lấy 350 ảnh test, chưa đo toàn bộ test hoặc nhiều seed; chọn --max-samples 0 để chạy toàn bộ, sẽ lâu hơn.",
        "- Không hiệu chỉnh model từ kết quả này; không so trực tiếp các số test này với validation E2/E3.",
        "- Không mô phỏng cảm biến, noise, phơi sáng, bóng mềm hoặc hướng sáng thực tế. Mask có biên cứng và che luôn nội dung, không chỉ thay đổi chiếu sáng.",
        "- Dữ liệu không có subject ID; chưa kiểm tra ảnh gần trùng, trùng byte hoặc cùng người giữa train/test, nên không khẳng định tính độc lập theo người.",
        "- Mức xám không phải lux, không đặt ngưỡng sinh lý hay ngưỡng nhận dạng phổ quát. Chênh lệch có thể không đơn điệu do lượng tử hóa và nhãn/đặc trưng.",
        "- LBP/HOG là hai pipeline khác biểu diễn và chuẩn hóa; so sánh này không tách riêng đóng góp của DoG/Gamma như một yếu tố duy nhất.",
        "- Có checkpoint từng model/điều kiện; --resume kiểm tra ảnh, model và môi trường. Lượt đang chạy khi ngắt phải dự đoán lại, các lượt hoàn tất được dùng lại.",
        "",
    ]
    if (output / "OBSERVATIONS.md").is_file():
        lines += ["[Nhận xét bổ sung](OBSERVATIONS.md)", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/test"))
    parser.add_argument("--hog-model", type=Path, default=BASELINE_MODEL_PATH)
    parser.add_argument("--lbp-model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--max-samples", type=int, default=350)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume and args.output_dir is None:
        parser.error("--resume requires --output-dir")
    output = args.output_dir or Path("experiments/results") / datetime.now().strftime(
        "%Y%m%d_%H%M%S_E4"
    )
    try:
        summary = run_e4(
            args.data_dir,
            {"hog": args.hog_model, "lbp": args.lbp_model},
            output,
            max_samples=args.max_samples,
            resume=args.resume,
        )
        print(
            json.dumps(
                {
                    "output_dir": str(output.resolve()),
                    "images": summary["images"],
                    "results": summary["results"],
                },
                indent=2,
            )
        )
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
