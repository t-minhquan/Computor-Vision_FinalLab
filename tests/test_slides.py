"""Check the offline deck against its builder and recorded experimental evidence."""
import base64
import json
import runpy
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


class DeckParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


@pytest.fixture(scope="module")
def deck():
    built = runpy.run_path(str(ROOT / "scripts/build_fer_slides.py"))
    parser = DeckParser()
    parser.feed(built["document"])
    return built, parser.tags


def test_checked_in_deck_is_reproducible_from_maintained_sources(deck):
    built, _ = deck
    assert (ROOT / "docs/fer_lab_slides.html").read_text(encoding="utf-8") == built["document"]
    assert len(built["slides"]) == 32
    assert len(set(built["KEYS"])) == 32
    assert set(built["NOTES"]) == set(built["KEYS"])
    assert all(len(note) == 3 and all(note) for note in built["NOTES"].values())
    assert built["KEYS"][22:28] == ["failures", "e6", "real-photos", "reviewed-roi", "demo", "conclusion"]
    assert all(slide["group"].startswith("06") for slide in built["slides"][28:])


def test_deck_has_unique_ids_resolvable_navigation_and_embedded_images(deck):
    built, tags = deck
    ids = [attrs["id"] for _, attrs in tags if "id" in attrs]
    assert len(ids) == len(set(ids))
    keys = set(built["KEYS"])
    for tag, attrs in tags:
        if "data-go" in attrs:
            assert attrs["data-go"] in keys
        if "aria-labelledby" in attrs:
            assert all(key in ids for key in attrs["aria-labelledby"].split())
        for name in ("src", "href"):
            target = attrs.get(name, "")
            if name == "href" and target in (
                "https://github.com/t-minhquan/Computor-Vision_FinalLab",
                "https://www.kaggle.com/datasets/msambare/fer2013",
            ):
                continue
            assert not target.startswith(("http:", "https:", "//"))
        if tag == "img":
            assert attrs.get("alt")
            header, body = attrs["src"].split(",", 1)
            assert header.startswith("data:image/") and header.endswith(";base64")
            assert len(base64.b64decode(body, validate=True)) > 20


def test_sources_survive_report_source_cleanup(deck):
    built, tags = deck
    sources = " ".join(s["source"] for s in built["slides"])
    assert "report/" not in sources
    assert "PDF_ALIGNMENT_AND_IMPROVEMENT.md" not in sources
    assert "PIPELINE_ARCHITECTURE.md" not in sources
    assert "DE_TAI_FACEID_EMOTION.md" not in sources
    assert built["reviewed_dir"] == "experiments/results/20261203_real_photos_reviewed_roi"
    for filename in ("reviewed_boxes.csv", "reviewed_predictions.csv"):
        assert (ROOT / built["reviewed_dir"] / filename).is_file()
    links = [attrs["href"] for _, attrs in tags if "href" in attrs]
    assert built["REPORT_PDF"] in links
    assert (ROOT / "docs" / built["REPORT_PDF"]).is_file()
    assert "https://www.kaggle.com/datasets/msambare/fer2013" in links
    assert "https://github.com/t-minhquan/Computor-Vision_FinalLab" in links


def test_model_scores_and_class_counts_match_original_evaluation_reports(deck):
    built, _ = deck
    data = built["DATA"]
    assert sum(row[0] for row in data["distribution"]) == 28709
    assert sum(row[1] for row in data["distribution"]) == 7178
    assert sum(row[1] for row in data["e1"]) == 7178
    for index, run in enumerate(data["ids"][:2]):
        summary = json.loads((ROOT / "experiments/results" / run / "summary.json").read_text())
        assert data["full"][index]["accuracy"] == summary["accuracy"]
        assert data["full"][index]["macro_f1"] == summary["macro_f1"]
        assert summary["labels"] == data["classes"]
        assert sum(sum(row) for row in data["full"][index]["matrix"]) == summary["total_images"]


def test_matrix_cell_values_and_percentages_are_derived_from_real_counts(deck):
    built, tags = deck
    values = [attrs for _, attrs in tags if "data-count" in attrs]
    assert len(values) == 98
    index = 0
    for model in built["DATA"]["full"]:
        for row in model["matrix"]:
            for count in row:
                assert values[index]["data-count"] == built["num"](count)
                assert values[index]["data-rate"] == built["pct"](count / sum(row))
                index += 1
