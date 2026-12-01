"""Package standalone LaTeX sources without caches or prior archives."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
destination = ROOT.parent / "fer_report_source.zip"
exclude = {".aux", ".bbl", ".blg", ".log", ".out", ".toc", ".lof", ".lot", ".pyc", ".zip", ".gz"}
with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
    for path in sorted(ROOT.rglob("*")):
        if (
            path.is_file()
            and path.suffix not in exclude
            and "__pycache__" not in path.parts
            and "preview" not in path.relative_to(ROOT).parts
            and path.name != "compile-output.txt"
        ):
            archive.write(path, Path("fer_report") / path.relative_to(ROOT))
print(f"Created {destination}: {destination.stat().st_size:,} bytes")
