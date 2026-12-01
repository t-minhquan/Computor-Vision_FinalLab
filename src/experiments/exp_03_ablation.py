"""E3: remove one pipeline component at a time on the frozen E2 development split."""

import argparse
import csv
import hashlib
import json
import os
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
    SVM,
    image_path,
    measure_illumination,
    read_face,
    save_csv,
    save_json,
    score_rows,
)
from src.feature_extraction.lbp_descriptor import extract_lbp, uniform_lbp_map
from src.preprocessing.contrast_equalization import normalize_contrast
from src.preprocessing.dog_filter import filter_dog
from src.preprocessing.gamma_correction import correct_gamma

VARIANTS = ("full", "no_dog", "no_illumination", "global_lbp")


def processed_face(face: np.ndarray, variant: str) -> np.ndarray:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown ablation variant: {variant}")
    if variant == "no_illumination":
        return face
    image = correct_gamma(face, BASE["gamma"])
    if variant != "no_dog":
        image = filter_dog(image, BASE["sigma1"], BASE["sigma2"])
    return normalize_contrast(image)


def ablation_features(face: np.ndarray, variant: str) -> np.ndarray:
    image = processed_face(face, variant)
    if variant != "global_lbp":
        return extract_lbp(image)
    histogram = np.bincount(uniform_lbp_map(image).ravel(), minlength=59).astype(np.float32)
    return histogram / max(float(histogram.sum()), 1.0)


def read_source(e2_run: Path) -> tuple[dict, list[dict], dict]:
    protocol = json.loads((e2_run / "protocol.json").read_text(encoding="utf-8"))
    if protocol["svm"] != SVM:
        raise ValueError("E2 source must use the same fixed SVM configuration.")
    if protocol["environment"]["python"] != platform.python_version():
        raise ValueError("E2 environment mismatch: python")
    for package, expected in protocol["environment"].items():
        if package != "python" and version(package) != expected:
            raise ValueError(f"E2 environment mismatch: {package}")
    root = Path(protocol["train_dir"])
    if not root.is_dir() or root.name.lower() in {"test", "validation", "evaluation"}:
        raise ValueError("E3 requires the E2 development training directory, not test images.")
    split = protocol["split"]
    files, hashes = set(), set()
    aliases = {"angry": "anger", "happy": "happiness", "sad": "sadness"}
    for index, row in enumerate(split, 1):
        path = image_path(root, row["file"])
        folder = Path(row["file"]).parts[0]
        if row["split"] not in {"train", "validation"} or row["true_label"] != aliases.get(
            folder, folder
        ):
            raise ValueError("Invalid E2 split or reference label.")
        if row["file"] in files or row["sha256"] in hashes:
            raise ValueError("E2 split contains duplicate files or image hashes.")
        files.add(row["file"])
        hashes.add(row["sha256"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Image content changed since E2: {row['file']}")
        if index % 1000 == 0:
            print(f"Verified E2 image hashes: {index}/{len(split)}", flush=True)
    for kind in ("train", "validation"):
        if {r["true_label"] for r in split if r["split"] == kind} != set(EMOTIONS):
            raise ValueError("Both E2 splits must contain all seven emotion labels.")
    reference = json.loads((e2_run / "result_reference.json").read_text(encoding="utf-8"))
    if reference["config"] != {"name": "reference", "factor": "reference", **BASE}:
        raise ValueError("E2 reference preprocessing does not match the full E3 pipeline.")
    predictions_path = e2_run / "predictions_reference.csv"
    if hashlib.sha256(predictions_path.read_bytes()).hexdigest() != reference["predictions_sha256"]:
        raise ValueError("E2 reference prediction checksum mismatch.")
    with predictions_path.open(encoding="utf-8", newline="") as stream:
        predictions = list(csv.DictReader(stream))
    validate_predictions(predictions, split, reference["metrics"])
    return protocol, predictions, reference


def validate_predictions(rows: list[dict], split: list[dict], metrics: dict) -> None:
    expected = {r["file"]: r["true_label"] for r in split if r["split"] == "validation"}
    if len(rows) != len(expected) or {r["file"]: r["true_label"] for r in rows} != expected:
        raise ValueError("Predictions do not cover the frozen validation split exactly.")
    if any(r["prediction"] not in EMOTIONS or r["tier"] not in ("C1", "C2", "C3") for r in rows):
        raise ValueError("Invalid predicted label or illumination tier.")
    if any(not np.isclose(value, metrics[key]) for key, value in score_rows(rows).items()):
        raise ValueError("Cached metrics do not match predictions.")


def run_e3(e2_run: Path, output: Path, *, resume: bool = False) -> dict:
    if output.exists() and not resume:
        raise FileExistsError(f"Refusing to overwrite E3 results: {output}")
    if resume and not output.is_dir():
        raise ValueError("--resume requires an existing E3 output directory.")
    source, reference_rows, reference = read_source(e2_run)
    source_summary = json.loads((e2_run / "summary.json").read_text(encoding="utf-8"))
    split = source["split"]
    protocol = {
        "version": 1,
        "source_e2": str(e2_run.resolve()),
        "source_protocol_sha256": hashlib.sha256(
            (e2_run / "protocol.json").read_bytes()
        ).hexdigest(),
        "reference_predictions_sha256": reference["predictions_sha256"],
        "base": BASE,
        "svm": SVM,
        "variants": list(VARIANTS),
        "split": split,
        "environment": source["environment"],
        "train_dir": source["train_dir"],
    }
    if resume:
        if json.loads((output / "protocol.json").read_text(encoding="utf-8")) != protocol:
            raise ValueError("E3 resume protocol mismatch.")
    else:
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "protocol.json", protocol)
        save_json(
            output / "started.json",
            {"started_at": datetime.now().astimezone().isoformat(timespec="seconds")},
        )
        save_csv(output / "split.csv", split)
    train_indices = [i for i, r in enumerate(split) if r["split"] == "train"]
    val_indices = [i for i, r in enumerate(split) if r["split"] == "validation"]
    root = Path(source["train_dir"])
    print(
        f"E3: frozen E2 split, {len(train_indices)} train / {len(val_indices)} validation.",
        flush=True,
    )
    faces = [read_face(root, row["file"]) for row in split]
    tiers = {i: measure_illumination(faces[i])["tier"] for i in val_indices}
    if any(
        r["tier"] != tiers[i]
        for r, i in zip(
            sorted(reference_rows, key=lambda r: r["file"]),
            sorted(val_indices, key=lambda i: split[i]["file"]),
        )
    ):
        raise ValueError("E2 reference illumination tiers do not match the source images.")
    results = []
    for variant in VARIANTS:
        checkpoint_path = output / f"result_{variant}.json"
        predictions_path = output / f"predictions_{variant}.csv"
        if checkpoint_path.exists():
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if (
                checkpoint["variant"] != variant
                or hashlib.sha256(predictions_path.read_bytes()).hexdigest()
                != checkpoint["predictions_sha256"]
            ):
                raise ValueError(f"E3 checkpoint mismatch: {variant}")
            with predictions_path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            metrics = checkpoint["metrics"]
            validate_predictions(rows, split, metrics)
            print(f"Reusing completed variant: {variant}", flush=True)
        else:
            if variant == "full":
                rows = reference_rows
                metrics = {**reference["metrics"], "name": variant, "origin": "cached_e2_reference"}
                metrics.pop("factor", None)
            else:
                print(f"Extracting features: {variant}", flush=True)
                start = perf_counter()
                features = np.stack([ablation_features(face, variant) for face in faces])
                feature_seconds = perf_counter() - start
                classifier = SVC(**SVM)
                print(f"Fitting SVM: {variant} ({features.shape[1]} features)", flush=True)
                start = perf_counter()
                classifier.fit(
                    features[train_indices], [split[i]["true_label"] for i in train_indices]
                )
                fit_seconds = perf_counter() - start
                print(f"Predicting validation: {variant} (fit {fit_seconds:.1f}s)", flush=True)
                start = perf_counter()
                predictions = classifier.predict(features[val_indices])
                predict_seconds = perf_counter() - start
                rows = [
                    {
                        "file": split[i]["file"],
                        "true_label": split[i]["true_label"],
                        "prediction": str(pred),
                        "tier": tiers[i],
                    }
                    for i, pred in zip(val_indices, predictions)
                ]
                metrics = {
                    "name": variant,
                    "features": features.shape[1],
                    **score_rows(rows),
                    "feature_seconds": feature_seconds,
                    "fit_seconds": fit_seconds,
                    "predict_seconds": predict_seconds,
                    "origin": "fit_e3",
                }
                del features, classifier
            save_csv(predictions_path, rows)
            checkpoint = {
                "variant": variant,
                "metrics": metrics,
                "predictions_sha256": hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
            }
            save_json(checkpoint_path, checkpoint)
        metrics = {
            **metrics,
            "delta_accuracy_pp": 100 * (metrics["accuracy"] - reference["metrics"]["accuracy"]),
            "delta_macro_f1_pp": 100 * (metrics["macro_f1"] - reference["metrics"]["macro_f1"]),
        }
        results.append(metrics)
        print(
            f"Completed {variant}: accuracy={metrics['accuracy']:.4f}, macro-F1={metrics['macro_f1']:.4f}",
            flush=True,
        )
    save_csv(output / "metrics.csv", results)
    summary = {
        **json.loads((output / "started.json").read_text(encoding="utf-8")),
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_e2": str(e2_run.resolve()),
        "train_images": len(train_indices),
        "validation_images": len(val_indices),
        "subset_study": source_summary["subset_study"],
        "results": results,
        "test_used": False,
        "production_model_changed": False,
        "intermediate_sample": split[val_indices[0]]["file"],
        "reference_note": "Gamma=0.2 reference is the original deployed pipeline, not the E2 validation winner; reference times come from E2.",
    }
    save_json(output / "summary.json", summary)
    write_report(output, summary, faces[val_indices[0]])
    return summary


def write_report(output: Path, summary: dict, sample: np.ndarray) -> None:
    def fmt(value):
        return "N/A" if value is None else f"{value:.2%}"

    results = summary["results"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, key in zip(axes, ("accuracy", "macro_f1")):
        ax.bar([r["name"] for r in results], [r[key] for r in results], color="#256b8c")
        ax.set(ylim=(0, 1), title=f"Validation {key}")
        ax.tick_params(axis="x", rotation=25)
    fig.savefig(output / "ablation_metrics.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(4, 3, figsize=(12, 11), layout="constrained")
    for variant, row_axes in zip(VARIANTS, axes):
        for ax, image, title in zip(
            row_axes[:2], (sample, processed_face(sample, variant)), ("Original gray", "Before LBP")
        ):
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{variant}: {title}")
            ax.axis("off")
        features = ablation_features(sample, variant)
        row_axes[2].plot(features, linewidth=0.6)
        row_axes[2].set(title=f"{len(features)} L1-normalized features", xlabel="Feature index")
    fig.savefig(output / "ablation_intermediates.png", dpi=150)
    plt.close(fig)
    stamp = summary["finished_at"]
    source_link = Path(os.path.relpath(Path(summary["source_e2"]) / "REPORT.md", output)).as_posix()
    lines = [
        "# E3 — Ablation pipeline nhận diện biểu cảm",
        "",
        "- **Motivation/Background**: Cần đo đóng góp của DoG, chuẩn hóa ánh sáng và chia ô LBP.",
        "- **Purpose**: Bỏ từng thành phần, giữ split và quy tắc SVM cố định.",
        "- **Overview Pipeline**: Kiểm tra hash E2 → fit ba biến thể → validation → chênh lệch so với full.",
        "- **Detailed Plan**: Giao thức, chỉ số tổng thể/theo tầng và ảnh trung gian.",
        f"- **References**: [E2]({source_link}), [giao thức](protocol.json), [split](split.csv), [CSV](metrics.csv).",
        f"- **Created**: {stamp}",
        f"- **Last Updated**: {stamp}",
        "",
        "> **5W1H**",
        "> - **What**: Accuracy/Macro-F1 của full và ba ablation trên validation E2.",
        "> - **Why**: Xác định thành phần nào giúp hoặc làm giảm kết quả trên split này.",
        f"> - **When**: {summary['started_at']} đến {stamp}; seed và split kế thừa E2, thời gian full lấy từ E2.",
        "> - **Where**: CPU local; artifacts cùng báo cáo.",
        "> - **Who**: Script E3 của dự án FER, phục vụ BTL.",
        "> - **How**: Hash ảnh và dự đoán tham chiếu được kiểm tra; fit SVM riêng cho từng biểu diễn, chỉ dùng ảnh train để fit.",
        "",
        f"**{summary['train_images']} train / {summary['validation_images']} validation**, cùng split đã loại file trùng của E2. Không dùng test. Đây là ablation trên split phát triển đã dùng cho E2, không phải kiểm chứng độc lập.",
        "",
        "Mốc full giữ Gamma=0.2, DoG=(1,4), Spatial uniform LBP P=8/R=1, 8×8 ô, L1 toàn vector. Không thay bằng Gamma=0.5 từ E2 để đo đúng pipeline gốc. Mọi lượt dùng SVM RBF C=10, gamma=scale, class_weight=balanced. Quy tắc gamma=scale giữ nguyên nhưng giá trị số tự tính từ features train có thể khác giữa các biểu diễn.",
        "",
        "- `full`: Gamma → DoG → contrast → Spatial LBP; dùng lại dự đoán E2 đã kiểm tra.",
        "- `no_dog`: Gamma → contrast → Spatial LBP; các bước còn lại giữ nguyên, kể cả lượng tử hóa contrast.",
        "- `no_illumination`: ảnh xám gốc → Spatial LBP; bỏ cả Gamma, DoG và contrast.",
        "- `global_lbp`: giữ chuỗi chuẩn hóa, thay 64 histogram ô bằng một histogram toàn ảnh 59 bins, L1.",
        "",
        "Accuracy = số đúng / tổng validation; Macro-F1 = trung bình F1 đủ bảy nhãn, zero_division=0. Δ tính bằng điểm phần trăm so với full; Δ dương nghĩa là biến thể bỏ thành phần tốt hơn full trên split này. Fit (s) chỉ tính SVC.fit, không gồm trích đặc trưng hoặc dự đoán.",
        "",
        "| Biến thể | Số đặc trưng | Accuracy | Macro-F1 | Δ Acc (điểm %) | Δ F1 (điểm %) | Fit (s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['name']} | {r['features']} | {r['accuracy']:.2%} | {r['macro_f1']:.2%} | {r['delta_accuracy_pp']:+.2f} | {r['delta_macro_f1_pp']:+.2f} | {r['fit_seconds']:.2f} |"
        )
    lines += ["", "![Chỉ số ablation](ablation_metrics.png)", "", "## Nhận xét", ""]
    for r in results[1:]:
        direction = (
            "cao hơn"
            if r["delta_macro_f1_pp"] > 0
            else "thấp hơn"
            if r["delta_macro_f1_pp"] < 0
            else "bằng"
        )
        lines.append(
            f"- `{r['name']}` có Macro-F1 {direction} full {abs(r['delta_macro_f1_pp']):.2f} điểm phần trăm. Đây là quan sát trên một split; chưa có kiểm định ý nghĩa thống kê hoặc xác nhận trên dữ liệu độc lập."
        )
    lines += [
        "",
        "## Ảnh và đặc trưng trung gian",
        "",
        f"Cùng ảnh validation `{summary['intermediate_sample']}`, chọn theo tên file trước khi xem dự đoán. Hai cột ảnh dùng thang xám 0–255; cột cuối là vector đặc trưng, không phải xác suất. Global LBP có số chiều và thang histogram khác Spatial LBP.",
        "",
        "![Ảnh và đặc trưng](ablation_intermediates.png)",
        "",
        "## Chỉ số theo tầng E1",
        "",
        "Tầng là chỉ báo độ lệch chuẩn/tỷ lệ pixel tối trước chuẩn hóa. Macro-F1 luôn dùng bảy nhãn; tầng thiếu lớp/ít mẫu dễ dao động.",
        "",
        "| Biến thể | Tầng | Số ảnh | Số lớp có mẫu | Accuracy | Macro-F1 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        with (output / f"predictions_{r['name']}.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for tier in ("C1", "C2", "C3"):
            selected = [row for row in rows if row["tier"] == tier]
            scores = score_rows(selected)
            lines.append(
                f"| {r['name']} | {tier} | {len(selected)} | {len(Counter(row['true_label'] for row in selected))} | {fmt(scores['accuracy'])} | {fmt(scores['macro_f1'])} |"
            )
    lines += [
        "",
        "## Giới hạn",
        "",
        "- Kế thừa split phát triển của E2, một split/seed; không so trực tiếp với test E1 của model fit toàn train.",
        "- Không có subject ID, chỉ kiểm tra trùng byte; chưa loại được ảnh gần trùng hoặc cùng người giữa hai phần.",
        "- Tầng ánh sáng chưa có nhãn kiểm chứng; tóc, nền, góc mặt và mờ có thể ảnh hưởng.",
        "- Ablation thay biểu diễn nên cần fit lại; chênh lệch phản ánh cả lượng thông tin, lượng tử hóa và gamma=scale tự tính của SVM, không chứng minh cơ chế ánh sáng đơn lẻ.",
        "- Checkpoint sau từng biến thể; ngắt giữa SVC.fit phải fit lại riêng lượt đó. Không xuất model phục vụ ứng dụng từ khảo sát này.",
        "",
    ]
    if (output / "OBSERVATIONS.md").is_file():
        lines += ["", "[Nhận xét và chẩn đoán ảnh mẫu](OBSERVATIONS.md)", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume and args.output_dir is None:
        parser.error("--resume requires --output-dir")
    output = args.output_dir or Path("experiments/results") / datetime.now().strftime(
        "%Y%m%d_%H%M%S_E3"
    )
    try:
        summary = run_e3(args.e2_results, output, resume=args.resume)
        print(
            json.dumps(
                {"output_dir": str(output.resolve()), "results": summary["results"]}, indent=2
            )
        )
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
