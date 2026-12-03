"""Generate FER report figures/tables from local evidence; never train or download."""

import argparse
import ast
import csv
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report"
LABELS = ["Bình thường", "Vui vẻ", "Buồn bã", "Ngạc nhiên", "Giận dữ", "Ghê tởm", "Sợ hãi"]


def tex(value):
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(c, c) for c in str(value))


def pct(value):
    return f"{100 * value:.2f}".replace(".", ",") + r"\%"


def table(name, title, headers, rows, source):
    head = " & ".join(map(tex, headers)) + r"\\\midrule" + "\n"
    text = r"\begin{longtable}{" + "l" + "r" * (len(headers) - 1) + "}\n"
    if name in ("protocol", "traceability"):
        text = r"\begin{longtable}{p{.25\textwidth}p{.67\textwidth}}" + "\n"
    text += r"\caption{" + title + r"}\label{tab:" + name + r"}\\\toprule" + "\n" + head
    text += r"\endfirsthead\toprule" + "\n" + head + r"\endhead" + "\n"
    text += (
        r"\multicolumn{"
        + str(len(headers))
        + r"}{r}{Còn tiếp ở trang sau}\\\endfoot\bottomrule\endlastfoot"
        + "\n"
    )
    text += "\n".join(" & ".join(row) + r"\\" for row in rows)
    text += "\n" + r"\end{longtable}\ReportNote{Nguồn: " + tex(source) + ".}\n"
    count = len(headers)
    weights = [0.28, 0.72] if count == 2 else [1 / count] * count
    if name == "selection":
        weights = [0.4, 0.2, 0.2, 0.2]
    columns = "|" + "|".join(
        r">{\raggedright\arraybackslash}p{\dimexpr"
        + f"{weight:.6f}" + r"\textwidth-2\tabcolsep-"
        + f"{(count + 1) / count:.6f}" + r"\arrayrulewidth\relax}"
        for weight in weights
    ) + "|"
    import re
    text = re.sub(r"\\begin\{longtable\}\{((?:[^{}]|\{[^{}]*\})*)\}",
                  lambda _: r"\begin{longtable}{" + columns + "}", text)
    for rule in ("toprule", "midrule", "bottomrule"):
        text = text.replace("\\" + rule, r"\hline")
    text = text.replace(r"\\", r"\\\hline").replace(r"\hline\hline", r"\hline")
    (OUT / "tables" / f"{name}.tex").write_text(r"\FloatBarrier" + "\n" + text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=Path("D:/Download/data-mining-latek"))
    args = parser.parse_args()
    for folder in ("config", "tables", "figures", "fonts", "listings", "evidence"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    # A report can rebuild its evidence without depending on the donor template.
    if not (OUT / "config/preamble.tex").exists():
        content = (args.template / "config/preamble.tex").read_text(encoding="utf-8")
        content = content.replace(
            "Khai thác Dữ liệu Khoa học \\& Hệ thống RAG (UTH)", "FER Lab: Biểu cảm khuôn mặt (UTH)"
        )
        content = content.replace(
            r"\setsansfont{Arial}",
            r"\IfFontExistsTF{Arial}{\setsansfont{Arial}}{\setsansfont{Latin Modern Sans}}",
        )
        content = content.replace(
            r"\setmonofont{Courier New}[Scale=0.92]",
            r"\IfFontExistsTF{Courier New}{\setmonofont{Courier New}[Scale=0.92]}{\setmonofont{Latin Modern Mono}[Scale=0.92]}",
        )
        (OUT / "config/preamble.tex").write_text(content, encoding="utf-8")
        for file in (args.template / "fonts").glob("times*.ttf"):
            shutil.copy2(file, OUT / "fonts" / file.name)
        shutil.copy2(args.template / "frame_transparent.png", OUT / "frame_transparent.png")
        shutil.copy2(args.template / "figures/uth_logo.png", OUT / "figures/uth_logo.png")
        shutil.copy2(args.template / "UTH_THESIS_FORMAT_RULES.md", OUT / "FORMAT_REFERENCE.md")

    tracked = {}

    def read(path):
        path = ROOT / path
        raw = path.read_bytes()
        tracked[path.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw) if path.suffix == ".json" else raw.decode("utf-8-sig")

    data = read("src/api/static/evidence/results.json")
    summaries = [read(f"experiments/results/{run}/summary.json") for run in data["ids"][:2]]
    for i, summary in enumerate(summaries):
        assert summary["accuracy"] == data["full"][i]["accuracy"]
        assert summary["macro_f1"] == data["full"][i]["macro_f1"]
        assert summary["confusion_matrix"] == data["full"][i]["matrix"]
        assert summary["labels"] == data["classes"]
    selection = read("experiments/results/fer_selection_v1/summary.json")
    real_run = "20261202_real_photos_frozen_v2"
    real_dir = f"experiments/results/{real_run}"
    real = read(f"{real_dir}/summary.json")
    for filename in ("protocol.json", "manifest.csv", "preparation.csv", "predictions_lbp.csv",
                     "predictions_hog.csv", "ERROR_ANALYSIS.md"):
        read(f"{real_dir}/{filename}")
    lighting_run = "20261202_E6_subset1000"
    lighting_dir = f"experiments/results/{lighting_run}"
    lighting = list(csv.DictReader(read(f"{lighting_dir}/metrics.csv").splitlines()))
    for filename in ("protocol.json", "summary.json", "samples.csv", "example_sources.json"):
        read(f"{lighting_dir}/{filename}")
    conditions = {
        "original": "Ảnh gốc",
        "uniform_dim": "Giảm sáng đều",
        "soft_side_light": "Sáng bên mô phỏng",
        "backlight_proxy": "Ngược sáng mô phỏng",
    }
    rows = []
    for row in lighting:
        model, condition = row["model"], row["condition"]
        read(f"{lighting_dir}/predictions_{model}_{condition}.csv")
        delta = float(row["delta_macro_f1_pp"])
        rows.append([model.upper(), conditions[condition], pct(float(row["accuracy"])),
                     pct(float(row["macro_f1"])), f"{delta:+.2f}".replace(".", ",")])
    table("e6", "Hai mô hình trên cùng 1.000 ảnh ở bốn điều kiện của E6.",
          ["Mô hình", "Điều kiện", "Accuracy", "Macro F1", "Chênh lệch*"], rows,
          "E6, metrics.csv. *Chênh lệch Macro F1 so với ảnh gốc của cùng mô hình (điểm phần trăm)")
    photo_rows = []
    reviewed = list(csv.DictReader(read("report/evidence/reviewed_predictions.csv").splitlines()))
    read("report/evidence/reviewed_boxes.csv")
    from sklearn.metrics import f1_score

    roi_rows = []
    for model in ("lbp", "hog"):
        for mode, name in (("haar", "Haar"), ("reviewed", "Khung theo quan sát")):
            truth = [row["true_label"] for row in reviewed]
            predicted = [row[f"{mode}_{model}"] for row in reviewed]
            correct = sum(a == b for a, b in zip(truth, predicted))
            macro = f1_score(truth, predicted, labels=data["classes"], average="macro", zero_division=0)
            roi_rows.append([model.upper(), name, f"{correct}/{len(truth)}",
                             pct(correct / len(truth)), pct(macro)])
    table("reviewed_roi", "Ảnh hưởng của cách lấy vùng mặt trên cùng 89 ảnh chụp.",
          ["Mô hình", "Vùng mặt", "Đúng/N", "Accuracy", "Macro F1"], roi_rows,
          "reviewed_predictions.csv. Lỗi định vị của Haar được tính trên toàn bộ ảnh")
    for key, label in [("overall", "Toàn bộ"), ("even_light", "Sáng đều"),
                       ("side_light", "Sáng bên"), ("backlight", "Ngược sáng")]:
        for model, result in real["results"].items():
            scores = result["overall"] if key == "overall" else result["by_condition"][key]
            accepted = scores["classification_given_detection"]
            photo_rows.append([
                label, model.upper(), f"{scores['detected_faces']}/{scores['images']}",
                pct(scores["accuracy"]), pct(scores["macro_f1"]),
                pct(accepted["accuracy"]), pct(accepted["macro_f1"]),
            ])
    table("real_photos", "Ảnh thật theo điều kiện sáng và phạm vi chấm điểm.",
          ["Nhóm", "Model", "ROI/N", "Acc", "F1", "Acc ROI", "F1 ROI"], photo_rows,
          "Lượt ảnh thật v2, summary.json. F1 là trung bình macro trên bảy lớp")
    fits = list(
        csv.DictReader(read("experiments/results/fer_selection_v1/metrics.csv").splitlines())
    )
    for run, filename in [
        (data["ids"][2], "tier_metrics.csv"),
        (data["ids"][3], "metrics.csv"),
        (data["ids"][4], "metrics.csv"),
        (data["ids"][5], "metrics.csv"),
    ]:
        read(f"experiments/results/{run}/{filename}")
    table(
        "distribution",
        "Số ảnh theo nhãn trong FER2013 đang dùng.",
        ["Nhãn", "Train", "Test"],
        [[tex(LABELS[i]), str(r[0]), str(r[1])] for i, r in enumerate(data["distribution"])],
        "results.json; data/raw/train và data/raw/test",
    )
    table(
        "overall",
        "Kết quả toàn bộ 7.178 ảnh test.",
        ["Model", "Accuracy", "Macro F1", "Lỗi xử lý"],
        [
            [name, pct(s["accuracy"]), pct(s["macro_f1"]), str(s["failed_images"])]
            for name, s in zip(["HOG--SVM", "LBP--SVM"], summaries)
        ],
        "Hai summary gốc ngày 25/11/2026",
    )
    table(
        "per_class",
        "Precision, recall và F1 theo lớp trên toàn test.",
        ["Lớp", "Model", "Precision", "Recall", "F1", "Support"],
        [
            [
                tex(LABELS[j]),
                name,
                pct(s["per_class"][key]["precision"]),
                pct(s["per_class"][key]["recall"]),
                pct(s["per_class"][key]["f1-score"]),
                str(int(s["per_class"][key]["support"])),
            ]
            for j, key in enumerate(data["classes"])
            for name, s in zip(["HOG", "LBP"], summaries)
        ],
        "classification report trong summary HOG và LBP",
    )
    table(
        "e1",
        "Kết quả theo tầng heuristic E1.",
        ["Tầng", "Số ảnh", "HOG F1", "LBP F1"],
        [[r[0], str(r[1]), pct(r[2]), pct(r[3])] for r in data["e1"]],
        "E1 tier_metrics.csv",
    )
    table(
        "e2",
        "Khảo sát chín cấu hình trên 700 validation.",
        ["Cấu hình", "Accuracy", "Macro F1"],
        [[tex(r[0]), pct(r[1]), pct(r[2])] for r in data["e2"]["rows"]],
        "E2 metrics.csv",
    )
    table(
        "e3",
        "Ablation trên cùng split phát triển của E2.",
        ["Biến thể", "Accuracy", "Macro F1"],
        [[tex(r[0]), pct(r[1]), pct(r[2])] for r in data["e3"]],
        "E3 metrics.csv",
    )
    for kind in ("dim", "mask"):
        table(
            "e4_" + kind,
            "E4: " + ("giảm sáng đồng đều" if kind == "dim" else "mask trái") + ".",
            ["Điều kiện", "HOG Macro F1", "LBP Macro F1"],
            [[tex(r[0]), pct(r[1]), pct(r[2])] for r in data["e4"][kind]],
            "E4 metrics.csv; cùng 350 ảnh, không fit lại",
        )
    table(
        "selection",
        "Lượt chọn model trên 2.000 validation sau xử lý trùng.",
        ["Cấu hình", "Accuracy", "Macro F1", "Fit (s)"],
        [
            [
                tex(r["name"]),
                pct(float(r["accuracy"])),
                pct(float(r["macro_f1"])),
                f"{float(r['fit_seconds']):.2f}",
            ]
            for r in fits
        ],
        "fer_selection_v1/metrics.csv; 8.000 train, 2.000 validation",
    )
    table(
        "protocol",
        "Phân biệt phạm vi các lượt thực nghiệm.",
        ["Lượt", "Giao thức"],
        [
            [tex(a), tex(b)]
            for a, b in [
                ("Toàn test", "7.178 ảnh; hai model đóng băng; cropped_faces."),
                ("E1", "Cùng test; phân nhóm bằng sigma xám và tỷ lệ pixel tối."),
                ("E2 / E3", "2.800 train / 700 validation; 3.500 ảnh từ train, seed 42."),
                ("E4", "350 ảnh test; cùng ảnh qua các mức dim/mask; không fit lại."),
                ("E6", "1.000 ảnh kiểm thử phân tầng, seed 42. Hai mô hình cố định, bốn điều kiện trên cùng ảnh mặt đã cắt."),
                ("Ảnh thật v2", "89 ảnh sau lọc trùng; Haar trên ảnh thường; hai model đóng băng dùng cùng vùng cắt."),
                (
                    "Model selection",
                    "Lọc trùng/xung đột trước chia; 8.000 train / 2.000 validation; 10 fit.",
                ),
            ]
        ],
        "Các protocol và summary gốc",
    )
    table(
        "traceability",
        "Truy vết phát biểu tới nguồn cục bộ.",
        ["Bằng chứng", "Đường dẫn tương đối từ gốc FER"],
        [
            [tex(a), r"\path{" + b + "}"]
            for a, b in [
                ("Chỉ số toàn test", "experiments/results/" + data["ids"][0] + "/summary.json"),
                ("Chỉ số LBP", "experiments/results/" + data["ids"][1] + "/summary.json"),
                ("E1", f"experiments/results/{data['ids'][2]}/tier_metrics.csv"),
                ("E2 / E3", "experiments/results/ (ids trong evidence/manifest.json)"),
                ("E4", f"experiments/results/{data['ids'][5]}/OBSERVATIONS.md"),
                ("E6", f"{lighting_dir}/metrics.csv"),
                ("Chọn model", "experiments/results/fer_selection_v1/summary.json"),
                ("Ảnh thật", f"{real_dir}/summary.json"),
                ("Khung theo quan sát", "report/evidence/reviewed_boxes.csv"),
                ("So sánh hai vùng cắt", "report/evidence/reviewed_predictions.csv"),
                ("Source snapshot", "report/listings/core.py"),
                ("Tất cả hash nguồn", "report/evidence/manifest.json"),
            ]
        ],
        "Manifest tạo bởi scripts/build_fer_report.py",
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    colors = ["#2546c9", "#5f3dc4"]

    def paired(name, rows, names, maximum, xlabel):
        fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
        y = np.arange(len(rows))
        values = np.array([r[1] for r in rows])
        for k, series in enumerate(names):
            ax.barh(y + (k - 0.5) * 0.30, values[:, k], 0.27, label=series, color=colors[k])
        ax.set(
            yticks=y,
            yticklabels=[r[0] for r in rows],
            xlim=(0, maximum),
            xlabel=xlabel,
            ylabel="Lớp / tầng",
        )
        ax.invert_yaxis()
        ax.legend()
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        fig.savefig(OUT / "figures" / f"{name}.pdf")
        plt.close(fig)

    paired(
        "distribution",
        [(LABELS[i], r) for i, r in enumerate(data["distribution"])],
        ["Train", "Test"],
        8000,
        "Số ảnh",
    )
    paired(
        "f1",
        [(LABELS[i], [100 * m["f1"][i] for m in data["full"]]) for i in range(7)],
        ["HOG", "LBP"],
        100,
        "F1 (%)",
    )
    paired(
        "e1",
        [(r[0] + f" (n={r[1]})", [100 * r[2], 100 * r[3]]) for r in data["e1"]],
        ["HOG", "LBP"],
        100,
        "Macro F1 (%)",
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), layout="constrained")
    short = ["BT", "VV", "BB", "NN", "GD", "GT", "SH"]
    for i, ax in enumerate(axes):
        counts = np.array(data["full"][i]["matrix"])
        rates = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(rates, vmin=0, vmax=1, cmap="Blues" if i == 0 else "Purples")
        for r in range(7):
            for c in range(7):
                ax.text(
                    c,
                    r,
                    str(counts[r, c]),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if rates[r, c] > 0.65 else "black",
                )
        ax.set(
            xticks=range(7),
            xticklabels=short,
            yticks=range(7),
            yticklabels=short,
            xlabel="Nhãn dự đoán",
            ylabel="Nhãn thật",
            title=["HOG", "LBP"][i],
        )
    fig.savefig(OUT / "figures/confusion.pdf")
    plt.close(fig)
    for kind in ("dim", "mask"):
        rows = data["e4"][kind]
        rows = [r for r in rows if r[0] != "Ảnh gốc"]
        rows = sorted(rows, key=lambda r: int(r[0].replace("Cap ", "").replace("%", "")))
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        x = [int(r[0].replace("Cap ", "").replace("%", "")) for r in rows]
        for i in range(2):
            ax.plot(
                x, [100 * r[i + 1] for r in rows], "-o", label=["HOG", "LBP"][i], color=colors[i]
            )
        ax.set(
            xlabel="Trần mean xám" if kind == "dim" else "Chiều rộng che trái (%)",
            ylabel="Macro F1 (%)",
            ylim=(0, 100),
        )
        ax.grid(alpha=0.2)
        ax.legend()
        fig.savefig(OUT / "figures" / f"{kind}.pdf")
        plt.close(fig)
    from PIL import Image

    fig, axes = plt.subplots(1, 7, figsize=(12, 2.2), layout="constrained")
    for i, (ax, key) in enumerate(zip(axes, data["classes"])):
        ax.imshow(
            Image.open(ROOT / f"src/api/static/evidence/{key}.jpg"), cmap="gray", vmin=0, vmax=255
        )
        ax.set_title(LABELS[i], fontsize=10)
        ax.axis("off")
    fig.savefig(OUT / "figures/samples.pdf")
    plt.close(fig)
    for source, dest in [
        ("experiments/results/20261125_191312_E2/intermediate_reference.png", "intermediate.png"),
        ("experiments/results/20261125_190458_E1/failure_examples.png", "e1_failures.png"),
        ("src/api/static/evidence/failure-examples.png", "failures.png"),
        ("docs/images/demo/fer-slides-demo.png", "demo.png"),
        (f"{lighting_dir}/lighting_examples.png", "e6_examples.png"),
    ]:
        path = ROOT / source
        tracked[source] = hashlib.sha256(path.read_bytes()).hexdigest()
        shutil.copy2(path, OUT / "figures" / dest)
    code = []
    for source, names in [
        ("src/pipeline.py", ["extract_features"]),
        ("src/emotion_recognition/svm_fer_classifier.py", ["load_classifier"]),
    ]:
        path = ROOT / source
        text = path.read_text()
        tracked[source] = hashlib.sha256(path.read_bytes()).hexdigest()
        for node in ast.parse(text).body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                code.append(
                    "# Source: "
                    + source
                    + "\n"
                    + "\n".join(text.splitlines()[node.lineno - 1 : node.end_lineno])
                )
    (OUT / "listings/core.py").write_text("\n\n".join(code) + "\n", encoding="utf-8")
    (OUT / "evidence/snapshot.json").write_text(
        json.dumps({"frontend": data, "model_selection": selection, "real_photos_v2": real, "e6": lighting},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (OUT / "evidence/manifest.json").write_text(
        json.dumps(
            {
                "source_sha256": tracked,
                "experiment_ids": [*data["ids"], lighting_run, real_run],
                "models_retrained": False,
                "internet_used": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"Generated {len(list((OUT / 'tables').glob('*.tex')))} tables and report figures; no model training or internet."
    )


if __name__ == "__main__":
    main()
