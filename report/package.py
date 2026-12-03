"""Package standalone LaTeX sources without caches or prior archives."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
destination = ROOT.parent / "fer_report_source.zip"
exclude = {".aux", ".bbl", ".blg", ".log", ".out", ".toc", ".lof", ".lot", ".pyc", ".zip", ".gz"}
temporary = destination.with_suffix(".zip.tmp")
with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
    for path in sorted(ROOT.rglob("*")):
        if (
            path.is_file()
            and path.suffix.lower() not in exclude | {".tmp"}
            and "__pycache__" not in path.parts
            and "preview" not in path.relative_to(ROOT).parts
            and path.name != "compile-output.txt"
            and (path.parent != ROOT or path.suffix.lower() != ".pdf" or path.name == "main.pdf")
        ):
            archive.write(path, Path("fer_report") / path.relative_to(ROOT))
temporary.replace(destination)
print(f"Created {destination}: {destination.stat().st_size:,} bytes")
