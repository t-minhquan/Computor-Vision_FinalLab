"""Keep the custom icon family local, flat and independently reusable."""

from pathlib import Path
from xml.etree import ElementTree as ET

from src.emotion_recognition.svm_fer_classifier import EMOTIONS


def test_svg_family_is_valid_and_self_contained():
    folder = Path(__file__).resolve().parents[1] / "src/api/static/assets"
    expected = set(EMOTIONS) | {
        "brand", "hero-face", "empty-face", "upload", "processing", "face-detection",
        "prediction", "dataset", "analytics", "refresh", "model-status", "loading",
    }
    assert {p.stem for p in folder.glob("*.svg")} == expected
    forbidden = {"script", "image", "filter", "linearGradient", "radialGradient", "foreignObject"}
    for name in expected:
        root = ET.parse(folder / f"{name}.svg").getroot()
        assert root.tag == "{http://www.w3.org/2000/svg}svg"
        assert root.attrib["viewBox"] in {"0 0 48 48", "0 0 128 128"}
        for element in root.iter():
            assert element.tag.rsplit("}", 1)[-1] not in forbidden
            assert all("href" not in key and not key.startswith("on") for key in element.attrib)
