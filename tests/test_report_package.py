import runpy
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]


def package_fixture(tmp_path):
    report = tmp_path / "report"
    report.mkdir()
    script = report / "package.py"
    script.write_bytes((ROOT / "report/package.py").read_bytes())
    for name in ("main.tex", "main.pdf", "older.pdf", "main.LOG", "notes.tmp", "old.zip",
                 "compile-output.txt", "preview/page.png", "__pycache__/cache.pyc",
                 "figures/chart.pdf", "fonts/times.ttf"):
        path = report / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    return script, tmp_path / "fer_report_source.zip"


def test_package_contains_current_pdf_and_sources_without_build_artifacts(tmp_path):
    script, destination = package_fixture(tmp_path)
    runpy.run_path(str(script))
    with ZipFile(destination) as archive:
        assert archive.testzip() is None
        names = set(archive.namelist())
        assert names == {"fer_report/main.tex", "fer_report/main.pdf", "fer_report/package.py",
                         "fer_report/figures/chart.pdf", "fer_report/fonts/times.ttf"}
        assert archive.read("fer_report/main.pdf") == b"main.pdf"
    assert not destination.with_suffix(".zip.tmp").exists()


def test_package_failure_preserves_existing_archive(tmp_path, monkeypatch):
    script, destination = package_fixture(tmp_path)
    destination.write_bytes(b"previous submission archive")

    def fail(*args, **kwargs):
        raise OSError("Simulated disk write failure")

    monkeypatch.setattr(ZipFile, "write", fail)
    with pytest.raises(OSError, match="Simulated"):
        runpy.run_path(str(script))
    assert destination.read_bytes() == b"previous submission archive"
