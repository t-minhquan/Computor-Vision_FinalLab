"""E2: one-factor parameter study on a fixed development train/validation split."""

import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
from sklearn.svm import SVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.emotion_recognition.svm_fer_classifier import EMOTIONS
from src.experiment_utils import (
    BASE,
    SEED,
    SVM,
    measure_illumination,
    prepare_split,
    read_face,
    save_json,
    score_rows,
    write_csv,
)
from src.feature_extraction.lbp_descriptor import extract_lbp, uniform_lbp_map
from src.preprocessing.contrast_equalization import normalize_contrast
from src.preprocessing.dog_filter import filter_dog
from src.preprocessing.gamma_correction import correct_gamma


def configurations() -> list[dict]:
    configs = [{"name": "reference", "factor": "reference", **BASE}]
    for key, values in (("gamma", (0.1, 0.5, 1.0)), ("sigma1", (1.5, 2.0)), ("sigma2", (2.0, 8.0))):
        for value in values:
            configs.append({"name": f"{key}_{value:g}", "factor": key, **BASE, key: value})
    configs.append({"name": "lbp16_r2", "factor": "lbp", **BASE, "points": 16, "radius": 2})
    return configs


def stages(face: np.ndarray, config: dict) -> tuple:
    gamma = correct_gamma(face, config["gamma"])
    dog = filter_dog(gamma, config["sigma1"], config["sigma2"])
    contrast = normalize_contrast(dog)
    return face, gamma, dog, contrast


def parameter_features(face: np.ndarray, config: dict) -> np.ndarray:
    return extract_lbp(stages(face, config)[-1], points=config["points"], radius=config["radius"])


def intermediate_figure(output: Path, face: np.ndarray, config: dict) -> None:
    views = stages(face, config)
    mapped = uniform_lbp_map(views[-1], points=config["points"], radius=config["radius"])
    fig, axes = plt.subplots(1, 5, figsize=(13, 3), layout="constrained")
    for index, (ax, image, title) in enumerate(
        zip(
            axes,
            (*views, mapped),
            ("Original gray", "Gamma", "DoG (signed)", "Contrast", "Uniform LBP bins"),
        )
    ):
        if index == 2:
            limit = max(float(np.abs(image).max()), 1e-6)
            ax.imshow(image, cmap="coolwarm", vmin=-limit, vmax=limit)
        elif index == 4:
            ax.imshow(
                image, cmap="turbo", vmin=0, vmax=config["points"] * (config["points"] - 1) + 2
            )
        else:
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(
        f"{config['name']}: gamma={config['gamma']}, DoG=({config['sigma1']},{config['sigma2']}), LBP=({config['points']},{config['radius']})"
    )
    fig.savefig(output / f"intermediate_{config['name']}.png", dpi=150)
    plt.close(fig)


def run_e2(train_dir: Path, output: Path, *, max_samples: int = 3500, resume: bool = False) -> dict:
    if output.exists() and not resume:
        raise FileExistsError(
            f"Refusing to overwrite results: {output}. Use --resume for this exact run."
        )
    if resume and not output.is_dir():
        raise ValueError("--resume requires an existing E2 output directory.")
    split, excluded, source_unique_images = prepare_split(train_dir, max_samples)
    protocol = {
        "version": 1,
        "train_dir": str(train_dir.resolve()),
        "seed": SEED,
        "validation_fraction": 0.2,
        "max_samples": max_samples,
        "split": split,
        "excluded": excluded,
        "configurations": configurations(),
        "svm": SVM,
        "environment": {
            "python": platform.python_version(),
            **{
                p: version(p)
                for p in ("numpy", "scikit-learn", "opencv-python-headless", "matplotlib")
            },
        },
    }
    if resume:
        saved = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
        if saved != protocol:
            raise ValueError(
                "Resume protocol mismatch: image content, split, configuration or environment changed."
            )
    else:
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "protocol.json", protocol)
        write_csv(output / "split.csv", split, ["file", "true_label", "sha256", "split"])
        write_csv(output / "excluded.csv", excluded, ["file", "true_label", "sha256", "reason"])
    started_path = output / "started.json"
    if not started_path.exists():
        save_json(
            started_path, {"started_at": datetime.now().astimezone().isoformat(timespec="seconds")}
        )
    training_indices = [i for i, r in enumerate(split) if r["split"] == "train"]
    validation_indices = [i for i, r in enumerate(split) if r["split"] == "validation"]
    truth = [split[i]["true_label"] for i in validation_indices]
    print(
        f"E2: {len(training_indices)} train / {len(validation_indices)} validation; {len(excluded)} duplicate/conflicting files excluded; no test images.",
        flush=True,
    )
    faces = [read_face(train_dir, row["file"]) for row in split]
    sample_index = validation_indices[0]
    tier_by_index = {i: measure_illumination(faces[i])["tier"] for i in validation_indices}
    results = []
    for config in configurations():
        name = config["name"]
        checkpoint = output / f"result_{name}.json"
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
            if saved["config"] != config:
                raise ValueError(f"Checkpoint configuration mismatch: {name}")
            prediction_path = output / f"predictions_{name}.csv"
            if (
                hashlib.sha256(prediction_path.read_bytes()).hexdigest()
                != saved["predictions_sha256"]
            ):
                raise ValueError(f"Checkpoint predictions changed: {name}")
            result = saved["metrics"]
            print(f"Reusing completed configuration: {name}", flush=True)
        else:
            start = perf_counter()
            print(f"Extracting features: {name}", flush=True)
            features = np.stack([parameter_features(face, config) for face in faces])
            feature_seconds = perf_counter() - start
            classifier = SVC(**SVM)
            print(f"Fitting SVM: {name} ({features.shape[1]} features)", flush=True)
            start = perf_counter()
            classifier.fit(
                features[training_indices], [split[i]["true_label"] for i in training_indices]
            )
            fit_seconds = perf_counter() - start
            print(f"Predicting validation: {name} (fit took {fit_seconds:.1f}s)", flush=True)
            start = perf_counter()
            predictions = classifier.predict(features[validation_indices])
            predict_seconds = perf_counter() - start
            rows = [
                {
                    "file": split[i]["file"],
                    "true_label": label,
                    "prediction": str(pred),
                    "tier": tier_by_index[i],
                }
                for i, label, pred in zip(validation_indices, truth, predictions)
            ]
            result = {
                "name": name,
                "factor": config["factor"],
                "features": features.shape[1],
                **score_rows(rows),
                "feature_seconds": feature_seconds,
                "fit_seconds": fit_seconds,
                "predict_seconds": predict_seconds,
            }
            temporary = output / f"predictions_{name}.tmp"
            with temporary.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=["file", "true_label", "prediction", "tier"]
                )
                writer.writeheader()
                writer.writerows(rows)
            prediction_path = output / f"predictions_{name}.csv"
            temporary.replace(prediction_path)
            save_json(
                checkpoint,
                {
                    "config": config,
                    "metrics": result,
                    "tiers": {
                        tier: {
                            "images": sum(r["tier"] == tier for r in rows),
                            **score_rows([r for r in rows if r["tier"] == tier]),
                        }
                        for tier in ("C1", "C2", "C3")
                    },
                    "predictions_sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
                },
            )
            del features, classifier
        intermediate_figure(output, faces[sample_index], config)
        results.append(result)
        print(
            f"Completed {name}: validation accuracy={result['accuracy']:.4f}, macro-F1={result['macro_f1']:.4f}",
            flush=True,
        )
    metrics_path = output / "metrics.csv"
    if metrics_path.exists():
        metrics_path.unlink()
    write_csv(metrics_path, results, list(results[0]))
    summary = {
        **json.loads(started_path.read_text(encoding="utf-8")),
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "protocol": "protocol.json",
        "train_images": len(training_indices),
        "validation_images": len(validation_indices),
        "source_unique_images": source_unique_images,
        "subset_study": len(split) < source_unique_images,
        "excluded_images": len(excluded),
        "results": results,
        "best_observed_config": max(results, key=lambda r: r["macro_f1"])["name"],
        "intermediate_sample": split[sample_index],
        "selection_rule": "Highest validation Macro-F1 among tested one-factor configurations; first configuration breaks ties. Not a joint optimum.",
        "test_used": False,
        "production_model_changed": False,
    }
    save_json(output / "summary.json", summary)
    write_report(output, summary)
    return summary


def write_report(output: Path, summary: dict) -> None:
    def fmt(value):
        return "N/A" if value is None else f"{value:.2%}"

    results = summary["results"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, key in zip(axes, ("accuracy", "macro_f1")):
        ax.bar([r["name"] for r in results], [r[key] for r in results], color="#256b8c")
        ax.set(ylim=(0, 1), title=f"Validation {key}")
        ax.tick_params(axis="x", rotation=55)
    fig.savefig(output / "parameter_metrics.png", dpi=160)
    plt.close(fig)
    stamp = summary["finished_at"]
    lines = [
        "# E2 — Khảo sát tham số Gamma, DoG và Spatial LBP",
        "",
        "- **Motivation/Background**: Cần kiểm tra độ nhạy tham số của pipeline FER.",
        "- **Purpose**: So sánh từng yếu tố trên validation, giữ cố định SVM và split.",
        "- **Overview Pipeline**: Split phát triển → trích đặc trưng từng cấu hình → fit SVM riêng → validation → ảnh trung gian.",
        "- **Detailed Plan**: Giao thức, bảng kết quả, chỉ số theo tầng và giới hạn.",
        "- **References**: [Giao thức và môi trường](protocol.json), [split và hash ảnh](split.csv), [dự đoán từng cấu hình](.), [đề cương](../../../DE_TAI_FACEID_EMOTION.md).",
        f"- **Created**: {stamp}",
        f"- **Last Updated**: {stamp}",
        "",
        "> **5W1H**",
        "> - **What**: Accuracy và Macro-F1 validation của 9 cấu hình, mỗi lần thay một yếu tố so với reference.",
        "> - **Why**: Khảo sát tham số trên tập phát triển, không dùng test để chọn cấu hình.",
        f"> - **When**: {summary['started_at']} đến {stamp}; seed 42.",
        "> - **Where**: CPU local; kết quả và ảnh trung gian nằm cùng báo cáo.",
        "> - **Who**: Script E2 của dự án FER, phục vụ BTL.",
        "> - **How**: Mẫu phân tầng theo lớp từ thư mục train; split 80/20 cố định, bỏ file trùng byte trước split; fit SVM riêng, không dùng hai model đã fit toàn train.",
        "",
        f"Dữ liệu: **{summary['train_images']} train / {summary['validation_images']} validation**. Khảo sát trên tập con: **{summary['subset_study']}**. Loại {summary['excluded_images']} file trùng byte hoặc trùng byte nhưng nhãn mâu thuẫn, xem [excluded.csv](excluded.csv). Không đọc thư mục test.",
        "",
        "Reference: Gamma=0.2, DoG=(1,4), uniform LBP P=8/R=1, grid 8×8, L1 toàn vector. SVM RBF C=10, gamma=scale, class_weight=balanced ở mọi lượt. Gamma khảo sát 0.1/0.2/0.5/1; sigma1 1/1.5/2 với sigma2=4; sigma2 2/4/8 với sigma1=1; LBP (8,1)/(16,2). Reference được dùng chung cho các đường khảo sát.",
        "",
        "Accuracy = số dự đoán đúng / tổng ảnh validation. Macro-F1 = trung bình F1 đủ bảy lớp, zero_division=0. Thời gian fit chỉ gồm SVC.fit trên CPU, không gồm trích đặc trưng hoặc dự đoán.",
        "",
        "| Cấu hình | Số đặc trưng | Accuracy | Macro-F1 | Fit (s) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['name']} | {r['features']} | {r['accuracy']:.2%} | {r['macro_f1']:.2%} | {r['fit_seconds']:.2f} |"
        )
    lines += [
        "",
        "![So sánh tham số](parameter_metrics.png)",
        "",
        f"Cấu hình có Macro-F1 validation cao nhất trong các lượt đã thử: **{summary['best_observed_config']}**. Không ghép các giá trị thắng từng nhóm để tuyên bố tối ưu tổ hợp; chưa đo độ biến thiên qua nhiều seed và chưa thay model chạy ứng dụng.",
        "",
        "## Nhận xét theo từng yếu tố",
        "",
    ]
    reference = next(r for r in results if r["name"] == "reference")
    for factor in ("gamma", "sigma1", "sigma2", "lbp"):
        candidates = [r for r in results if r["factor"] in ("reference", factor)]
        best = max(candidates, key=lambda r: r["macro_f1"])
        delta = 100 * (best["macro_f1"] - reference["macro_f1"])
        lines.append(
            f"- **{factor}**: tốt nhất trong nhóm là `{best['name']}`, Macro-F1 {best['macro_f1']:.2%}, chênh {delta:+.2f} điểm phần trăm so với reference. Đây là quan sát trên cùng một split, chưa có kiểm định ý nghĩa thống kê."
        )
    lines += [
        "",
        "## Phân bố lớp trong split phát triển",
        "",
        "Số lượng lấy từ split cố định, dùng chung cho mọi cấu hình. Lớp ít mẫu có thể khiến Macro-F1 dao động lớn.",
        "",
        "| Nhãn | Train | Validation |",
        "| :--- | ---: | ---: |",
    ]
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    counts = {
        s: Counter(r["true_label"] for r in protocol["split"] if r["split"] == s)
        for s in ("train", "validation")
    }
    for label in EMOTIONS:
        lines.append(f"| {label} | {counts['train'][label]} | {counts['validation'][label]} |")
    lines += [
        "",
        "## Ảnh trung gian",
        "",
        f"Dùng cùng ảnh validation `{summary['intermediate_sample']['file']}`, chọn theo thứ tự tên file trước khi xem dự đoán. DoG hiển thị thang đối xứng quanh 0, tự co giãn theo max tuyệt đối của từng ảnh nên không so sánh biên độ giữa các hình bằng màu. LBP là chỉ số bin, không phải cường độ sáng. Màu giữa hai cấu hình LBP có số bin khác nhau không so sánh trực tiếp.",
        "",
    ]
    for config in configurations():
        lines += [
            f"### {config['name']}",
            "",
            f"![Các bước {config['name']}](intermediate_{config['name']}.png)",
            "",
        ]
    lines += [
        "## Validation theo tầng E1",
        "",
        "Dùng đúng chỉ báo và ngưỡng E1 trên ảnh xám trước chuẩn hóa. Tầng nhỏ/thiếu lớp không đủ để kết luận; đây vẫn là validation, không so ngang với chỉ số test của E1.",
        "",
        "| Tầng validation | Số ảnh | Số lớp có mẫu |",
        "| :--- | ---: | ---: |",
    ]
    with (output / "predictions_reference.csv").open(encoding="utf-8", newline="") as stream:
        predictions = list(csv.DictReader(stream))
    for tier in ("C1", "C2", "C3"):
        selected = [r for r in predictions if r["tier"] == tier]
        lines.append(f"| {tier} | {len(selected)} | {len({r['true_label'] for r in selected})} |")
    lines += [
        "",
        "| Cấu hình | Tầng | Số ảnh | Accuracy | Macro-F1 |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for r in results:
        checkpoint = json.loads((output / f"result_{r['name']}.json").read_text(encoding="utf-8"))
        for tier, scores in checkpoint["tiers"].items():
            lines.append(
                f"| {r['name']} | {tier} | {scores['images']} | {fmt(scores['accuracy'])} | {fmt(scores['macro_f1'])} |"
            )
    lines += [
        "",
        "## Giới hạn và bước tiếp theo",
        "",
        "- Lượt local mặc định chỉ là khảo sát tập con 3.500 ảnh; có thể chạy toàn bộ dữ liệu phát triển bằng `--max-samples 0`, sẽ cần train lại cả 9 cấu hình.",
        "- Không có subject ID nên không bảo đảm tách người giữa train và validation. Chỉ loại được file giống hệt byte, không phát hiện ảnh gần trùng hoặc ảnh cùng người.",
        "- P=16/R=2 có 15.552 đặc trưng so với 3.776 của P=8/R=1; kết quả còn phản ánh kích thước biểu diễn và gamma=scale tự tính theo dữ liệu fit.",
        "- Kết quả một split và một lượt chọn tham số có thể lạc quan; không coi là độ chính xác tổng quát hóa cuối cùng.",
        "- C1/C2/C3 là chỉ báo gần đúng, chưa có nhãn ánh sáng hoặc kiểm soát tóc/nền/góc mặt.",
        "- Có checkpoint sau từng cấu hình. Nếu ngắt giữa SVC.fit, chỉ cấu hình đang chạy phải làm lại; các cấu hình đã hoàn tất được kiểm tra và dùng lại với `--resume`.",
        "",
        "[CSV chỉ số](metrics.csv) · [Tóm tắt](summary.json)",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, default=Path("data/raw/train"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=3500,
        help="Development subset size; 0 uses all unique training images.",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume and args.output_dir is None:
        parser.error("--resume requires --output-dir")
    output = args.output_dir or Path("experiments/results") / datetime.now().strftime(
        "%Y%m%d_%H%M%S_E2"
    )
    try:
        summary = run_e2(args.train_dir, output, max_samples=args.max_samples, resume=args.resume)
        print(
            json.dumps(
                {
                    "output_dir": str(output.resolve()),
                    "best_observed_config": summary["best_observed_config"],
                },
                indent=2,
            )
        )
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
