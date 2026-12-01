"""Compile using an already installed XeLaTeX; never install/download packages."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", help="Path to a local xelatex executable")
    parser.add_argument("--tectonic", type=Path, help="Path to portable Tectonic")
    parser.add_argument(
        "--allow-downloads",
        action="store_true",
        help="Allow official TeX bundle downloads after explicit consent",
    )
    args = parser.parse_args()
    if args.tectonic:
        cache = ROOT.parent / ".tools" / "tex-cache"
        cache.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, TECTONIC_CACHE_DIR=str(cache))
        cmd = [str(args.tectonic.resolve()), "--keep-logs", "--keep-intermediates", "--untrusted"]
        if not args.allow_downloads:
            cmd.append("--only-cached")
        cmd.append("main.tex")
        result = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        (ROOT / "compile-output.txt").write_text(result.stdout, encoding="utf-8")
        print(result.stdout[-9000:])
        log = (
            (ROOT / "main.log").read_text(errors="replace") if (ROOT / "main.log").exists() else ""
        )
        status = {
            "status": "COMPILE_FAILED" if result.returncode else "COMPILED_REQUIRES_VISUAL_REVIEW",
            "pdf_verified": False,
            "compiler": "Tectonic 0.17.0",
            "internet_used": args.allow_downloads,
            "overfull_lines": [line for line in log.splitlines() if "Overfull" in line],
            "unresolved": ("undefined references" in log or "undefined citations" in log),
        }
        (ROOT / "BUILD_VALIDATION.json").write_text(json.dumps(status, indent=2))
        return result.returncode
    engine = args.engine or shutil.which("xelatex")
    bib = shutil.which("bibtex")
    if engine and not bib:
        adjacent = Path(engine).with_name("bibtex.exe" if os.name == "nt" else "bibtex")
        if adjacent.is_file():
            bib = str(adjacent)
    status = {
        "status": "NOT_COMPILED",
        "reason": "Local XeLaTeX/BibTeX unavailable",
        "pdf_verified": False,
        "internet_used": False,
    }
    if not engine or not bib:
        (ROOT / "BUILD_VALIDATION.json").write_text(json.dumps(status, indent=2))
        print(status["reason"] + "; source remains ready. No installation attempted.")
        return 2
    env = dict(os.environ, MIKTEX_ENABLE_INSTALLER="0")
    command = [engine, "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    for cmd in [command, [bib, "main"], command, command]:
        result = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        with (ROOT / "compile-output.txt").open("a", encoding="utf-8") as stream:
            stream.write(result.stdout)
        if result.returncode:
            status.update(status="COMPILE_FAILED", reason="See compile-output.txt")
            (ROOT / "BUILD_VALIDATION.json").write_text(json.dumps(status, indent=2))
            return result.returncode
    log = (ROOT / "main.log").read_text(errors="replace")
    status.update(
        status="COMPILED_REQUIRES_VISUAL_REVIEW",
        reason="Compilation completed; inspect PDF and log",
        overfull_lines=[line for line in log.splitlines() if "Overfull" in line],
        unresolved=("undefined references" in log or "undefined citations" in log),
    )
    (ROOT / "BUILD_VALIDATION.json").write_text(json.dumps(status, indent=2))
    print(status["status"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
