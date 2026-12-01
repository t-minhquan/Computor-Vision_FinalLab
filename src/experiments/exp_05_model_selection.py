"""Compare nine LBP/SVM candidates and a HOG control on a frozen development split."""

import argparse
import gc
import json
import platform
from collections import Counter
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from src.emotion_recognition.svm_fer_classifier import EMOTIONS, FEATURE_SPECS, save_classifier
from src.experiment_utils import (
    SEED,
    file_hash,
    measure_illumination,
    prepare_split,
    read_face,
    save_csv,
    save_json,
    score_rows,
)
from src.pipeline import extract_features

PRESETS = ("lbp", "lbp_gamma05", "lbp_raw", "hog")


def configurations() -> list[dict]:
    return [
        {"name": f"{preset}_C{c}", "feature_type": preset, "C": c}
        for preset in PRESETS
        for c in ((10,) if preset == "hog" else (1, 10, 100))
    ]


def choose_candidate(results: list[dict]) -> dict | None:
    reference = next(row for row in results if row["name"] == "lbp_C10")
    eligible = [
        row for row in results
        if row["feature_type"] != "hog"
        and row["macro_f1"] > reference["macro_f1"] + 1e-12
        and row["accuracy"] >= reference["accuracy"] - 1e-12
    ]
    return max(eligible, key=lambda r: (r["macro_f1"], r["accuracy"], -r["C"]), default=None)


def freeze_split(eligible: list[dict], max_samples: int) -> list[dict]:
    if max_samples < 0:
        raise ValueError("--max-samples must be nonnegative; 0 uses all unique train images.")
    items = eligible
    if max_samples and max_samples < len(items):
        items, _ = train_test_split(
            items, train_size=max_samples, stratify=[r["true_label"] for r in items],
            random_state=SEED,
        )
    training, validation = train_test_split(
        items, test_size=0.2, stratify=[r["true_label"] for r in items], random_state=SEED
    )
    rows = sorted(
        [{**row, "split": kind} for kind, group in (("train", training), ("validation", validation))
         for row in group], key=lambda r: r["file"]
    )
    for kind in ("train", "validation"):
        if {r["true_label"] for r in rows if r["split"] == kind} != set(EMOTIONS):
            raise ValueError("Both splits must contain all seven classes; increase --max-samples.")
    return rows


def source_versions() -> dict:
    root = Path(__file__).resolve().parents[2]
    paths = [root / "src/pipeline.py", root / "src/emotion_recognition/svm_fer_classifier.py",
             Path(__file__)]
    paths += list((root / "src/preprocessing").glob("*.py"))
    paths += list((root / "src/feature_extraction").glob("*.py"))
    paths.append(root / "src/experiment_utils.py")
    return {p.relative_to(root).as_posix(): file_hash(p) for p in sorted(paths)}


def cached_features(root: Path, rows: list[dict], preset: str, output: Path, log) -> np.ndarray:
    path = output / f"features_{preset}.npy"
    receipt = output / f"features_{preset}.json"
    expected = (len(rows), FEATURE_SPECS[preset][0])
    if receipt.exists():
        if file_hash(path) != json.loads(receipt.read_text())["sha256"]:
            raise ValueError(f"Feature cache checksum mismatch: {preset}")
        features = np.load(path, mmap_mode="r", allow_pickle=False)
        if features.shape != expected or features.dtype != np.float32 or not np.isfinite(features).all():
            raise ValueError(f"Invalid feature cache: {preset}")
        return features
    features = np.empty(expected, dtype=np.float32)
    for i, row in enumerate(rows):
        features[i] = extract_features(read_face(root, row["file"]), feature_type=preset)
        if (i + 1) % 500 == 0 or i + 1 == len(rows):
            log(f"Features {preset}: {i + 1}/{len(rows)}")
    with path.with_suffix(".tmp").open("wb") as stream:
        np.save(stream, features, allow_pickle=False)
    path.with_suffix(".tmp").replace(path)
    save_json(receipt, {"sha256": file_hash(path), "shape": list(expected)})
    return features


def prediction_metrics(rows: list[dict]) -> dict:
    truth = [r["true_label"] for r in rows]
    predicted = [r["prediction"] for r in rows]
    return {
        **score_rows(rows), "predicted_counts": dict(Counter(predicted)),
        "per_class": classification_report(
            truth, predicted, labels=list(EMOTIONS), output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=list(EMOTIONS)).tolist(),
        "tiers": {tier: {"count": sum(r["tier"] == tier for r in rows),
                         **score_rows([r for r in rows if r["tier"] == tier])}
                  for tier in ("C1", "C2", "C3")},
    }


def read_checkpoint(output: Path, config: dict, validation: list[dict]) -> dict:
    import csv

    saved = json.loads((output / f"result_{config['name']}.json").read_text())
    path = output / f"predictions_{config['name']}.csv"
    if saved["config"] != config or file_hash(path) != saved["predictions_sha256"]:
        raise ValueError("Selection checkpoint configuration/checksum mismatch.")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {r["file"]: r["true_label"] for r in validation}
    if len(rows) != len(expected) or {r["file"]: r["true_label"] for r in rows} != expected:
        raise ValueError("Checkpoint does not cover the frozen validation set.")
    if any(r["prediction"] not in EMOTIONS or r["tier"] not in ("C1", "C2", "C3") for r in rows):
        raise ValueError("Invalid checkpoint predictions.")
    if prediction_metrics(rows) != saved["metrics"]:
        raise ValueError("Checkpoint metrics do not match predictions.")
    return {**config, **saved["metrics"], "fit_seconds": saved["fit_seconds"]}


def run_selection(train_dir: Path, output: Path, *, max_samples: int = 10000,
                  resume: bool = False, refit: bool = False) -> dict:
    if output.exists() and not resume:
        raise FileExistsError(f"Refusing to overwrite results: {output}")
    if resume and not (output / "protocol.json").is_file():
        raise ValueError("--resume requires a run with protocol.json.")
    all_rows, excluded, count = prepare_split(train_dir, 0)
    eligible = [{key: row[key] for key in ("file", "true_label", "sha256")} for row in all_rows]
    split = freeze_split(eligible, max_samples)
    protocol = {
        "version": 1, "train_dir": str(train_dir.resolve()), "seed": SEED,
        "max_samples": max_samples, "validation_fraction": 0.2,
        "source_unique_images": count, "eligible": eligible, "excluded": excluded,
        "split": split, "configurations": configurations(),
        "feature_versions": {p: FEATURE_SPECS[p][1] for p in PRESETS},
        "environment": {"python": platform.python_version(), **{
            name: version(name) for name in
            ("numpy", "scikit-learn", "scipy", "joblib", "opencv-python-headless", "matplotlib")}},
        "source_sha256": source_versions(),
        "selection_rule": "LBP only: macro F1 strictly above lbp_C10, accuracy not below it; rank F1, accuracy, smaller C. HOG is a control, not a candidate.",
    }
    if resume:
        if json.loads((output / "protocol.json").read_text()) != protocol:
            raise ValueError("Resume protocol mismatch: data, source code, split or environment changed.")
    else:
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "protocol.json", protocol)
        save_json(output / "started.json", {"started_at": datetime.now().astimezone().isoformat()})
        save_csv(output / "split.csv", split)
        if excluded:
            save_csv(output / "excluded.csv", excluded)

    def log(message):
        line = f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}"
        print(line, flush=True)
        with (output / "train.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    training = [i for i, row in enumerate(split) if row["split"] == "train"]
    validation = [row for row in split if row["split"] == "validation"]
    val_indices = [i for i, row in enumerate(split) if row["split"] == "validation"]
    log(f"Frozen split: {len(training)} train / {len(validation)} validation; no test images.")
    tiers = {r["file"]: measure_illumination(read_face(train_dir, r["file"]))["tier"]
             for r in validation}
    results = []
    for preset in PRESETS:
        features = None
        for config in (c for c in configurations() if c["feature_type"] == preset):
            name = config["name"]
            if (output / f"result_{name}.json").exists():
                results.append(read_checkpoint(output, config, validation))
                log(f"Reusing completed fit: {name}")
                continue
            if features is None:
                features = cached_features(train_dir, split, preset, output, log)
            log(f"Fitting {name}; an interrupted SVC.fit restarts this fit only.")
            start = perf_counter()
            classifier = SVC(kernel="rbf", C=config["C"], gamma="scale", class_weight="balanced")
            classifier.fit(features[training], [split[i]["true_label"] for i in training])
            fit_seconds = perf_counter() - start
            predictions = classifier.predict(features[val_indices])
            rows = [{"file": row["file"], "true_label": row["true_label"],
                     "prediction": str(prediction), "tier": tiers[row["file"]]}
                    for row, prediction in zip(validation, predictions, strict=True)]
            metrics = prediction_metrics(rows)
            predictions_path = output / f"predictions_{name}.csv"
            save_csv(predictions_path, rows)
            save_json(output / f"result_{name}.json", {
                "config": config, "metrics": metrics, "fit_seconds": fit_seconds,
                "predictions_sha256": file_hash(predictions_path),
            })
            results.append({**config, **metrics, "fit_seconds": fit_seconds})
            log(f"Completed {name}: accuracy={metrics['accuracy']:.6f}, macro_f1={metrics['macro_f1']:.6f}")
            del classifier
        del features
        gc.collect()
    candidate = choose_candidate(results)
    summary = {
        "started_at": json.loads((output / "started.json").read_text())["started_at"],
        "finished_at": datetime.now().astimezone().isoformat(),
        "train_images": len(training), "validation_images": len(validation),
        "source_unique_images": count, "excluded_files": len(excluded),
        "results": results, "candidate": candidate,
        "status": "candidate_selected" if candidate else "no_improvement_keep_existing_model",
        "production_model_changed": False,
    }
    save_json(output / "summary.json", summary)
    save_csv(output / "metrics.csv", [{k: r[k] for k in
             ("name", "feature_type", "C", "accuracy", "macro_f1", "fit_seconds")} for r in results])
    write_report(output, summary)
    if refit and candidate:
        final_path = output / "candidate_full_train.joblib"
        receipt = output / "refit.json"
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if (saved["feature_type"] != candidate["feature_type"] or saved["C"] != candidate["C"]
                    or saved["training_images"] != count or file_hash(final_path) != saved["sha256"]):
                raise ValueError("Refit model checksum mismatch.")
        else:
            log(f"Refitting selected {candidate['name']} on all {count} unique train images.")
            features = np.empty((count, FEATURE_SPECS[candidate["feature_type"]][0]), dtype=np.float32)
            for i, row in enumerate(eligible):
                features[i] = extract_features(read_face(train_dir, row["file"]),
                                               feature_type=candidate["feature_type"])
                if (i + 1) % 500 == 0 or i + 1 == count:
                    log(f"Refit features: {i + 1}/{count}")
            classifier = SVC(kernel="rbf", C=candidate["C"], gamma="scale", class_weight="balanced")
            classifier.fit(features, [r["true_label"] for r in eligible])
            temporary = output / f"refit_{uuid4().hex}.tmp"
            save_classifier(classifier, temporary, feature_type=candidate["feature_type"])
            temporary.replace(final_path)
            save_json(receipt, {"model": final_path.name, "sha256": file_hash(final_path),
                               "feature_type": candidate["feature_type"], "C": candidate["C"],
                               "training_images": count,
                               "completed_at": datetime.now().astimezone().isoformat()})
            log(f"Refit saved: {final_path}; production model was not replaced.")
    return summary


def write_report(output: Path, summary: dict) -> None:
    now = summary["finished_at"]
    candidate = summary["candidate"]
    lines = ["# FER — Model selection on development data", "",
             "- **Motivation/Background**: Diagnose class collapse and compare traditional pipelines.",
             "- **Purpose**: Select using validation, without tuning on test.",
             "- **Overview Pipeline**: Deduplicate train → frozen split → 10 fits → selection → optional refit.",
             "- **Detailed Plan**: See protocol.json, per-fit predictions and checkpoints.",
             "- **References**: [Protocol](protocol.json), [metrics](metrics.csv), [summary](summary.json).",
             f"- **Created**: {summary['started_at']}", f"- **Last Updated**: {now}", "",
             "> **5W1H**: What: Accuracy/Macro F1 on "
             f"{summary['validation_images']} validation images; Why: compare candidates; "
             f"When: {now}; Where: this run, CPU; Who: FER project; "
             f"How: {summary['train_images']} train, seed 42, fixed stratified split, "
             "exact duplicate/conflicting-label removal before splitting. No test used.", "",
             "| Variant | Accuracy | Macro F1 | Fit seconds |",
             "|---|---:|---:|---:|"]
    lines += [f"| {r['name']} | {r['accuracy']:.4%} | {r['macro_f1']:.4%} | {r['fit_seconds']:.2f} |"
              for r in summary["results"]]
    lines += ["", f"Selection: **{candidate['name'] if candidate else 'No qualifying improvement; keep existing model'}**.",
              "", "Each result checkpoint includes per-class F1, confusion matrix (EMOTIONS order), "
              "predicted-label counts and heuristic illumination tiers. These tiers are not physical lighting labels.",
              "", "One development split, no significance claim, no verified subject separation. "
              "Do not compare these validation scores directly to earlier full-test scores. "
              "FER2013 test has already been inspected; a later test run is not a new untouched holdout. "
              "No claim about accuracy on internet images or webcams. Original models/results are preserved.",
              "", "Feature caches are versioned and checksummed. Completed fits resume; an interrupted "
              "SVC.fit must restart. Optional --refit saves candidate_full_train.joblib and refit.json, "
              "never models/fer.joblib."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, default=Path("data/raw/train"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-samples", type=int, default=10000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    if args.resume and args.output_dir is None:
        parser.error("--resume requires --output-dir")
    output = args.output_dir or Path("experiments/results") / datetime.now().strftime("%Y%m%d_%H%M%S_selection")
    try:
        result = run_selection(args.train_dir, output, max_samples=args.max_samples,
                               resume=args.resume, refit=args.refit)
        print(json.dumps({"output": str(output), "status": result["status"]}, indent=2))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
