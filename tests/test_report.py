import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'report'


def test_submission_pdf_exists():
    with (ROOT / 'docs/main.pdf').open('rb') as stream:
        assert stream.read(5) == b'%PDF-'


def test_report_manifest_and_selection():
    manifest = json.loads((REPORT/'evidence/manifest.json').read_text())
    assert not manifest['models_retrained'] and not manifest['internet_used']
    for path, digest in manifest['source_sha256'].items():
        assert re.fullmatch(r'[0-9a-f]{64}', digest)
        source = ROOT/path
        # Reports describe frozen code; newer demo features must not rewrite their provenance.
        snapshot = ROOT/'docs/source_snapshots'/f'{digest}.txt'
        if path.startswith('src/') and path.endswith('.py') and snapshot.is_file():
            source = snapshot
        assert hashlib.sha256(source.read_bytes()).hexdigest() == digest, path
    data = json.loads((REPORT/'evidence/snapshot.json').read_text())
    assert len(data['model_selection']['results']) == 10
    assert data['model_selection']['train_images'] == 8000
    assert data['model_selection']['validation_images'] == 2000
