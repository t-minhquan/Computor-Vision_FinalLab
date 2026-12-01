import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.experiment_utils import save_csv, save_json, write_csv


def test_exclusive_and_atomic_writers_keep_their_original_semantics(tmp_path):
    path = tmp_path / "rows.csv"
    write_csv(path, [{"label": "neutral"}], ["label"])
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_csv(path, [{"label": "anger"}], ["label"])
    assert path.read_bytes() == original
    save_csv(path, [{"label": "happiness"}])
    assert "happiness" in path.read_text()
    data = tmp_path / "result.json"
    save_json(data, {"state": "before"})
    save_json(data, {"state": "after"})
    assert json.loads(data.read_text()) == {"state": "after"}
    assert not list(tmp_path.glob("*.tmp"))


def test_shared_helpers_and_model_selection_do_not_import_notebook_plot_backends():
    code = (
        "import sys; import src.experiment_utils; "
        "import src.experiments.exp_05_model_selection; "
        "assert 'matplotlib' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "MPLBACKEND": "module://matplotlib_inline.backend_inline"},
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stderr
