import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'report'


def test_report_dependencies_and_citations():
    files = list(REPORT.rglob('*.tex'))
    assert len(files) >= 25
    text = '\n'.join(path.read_text(encoding='utf-8') for path in files)
    for relative in re.findall(r'\\input\{([^}]+)\}', text):
        assert (REPORT / (relative if relative.endswith('.tex') else relative+'.tex')).is_file()
    for relative in re.findall(r'\\(?:includegraphics|lstinputlisting)(?:\[[^]]*\])?\{([^}]+)\}', text):
        assert (REPORT / relative).is_file(), relative
    keys = set(re.findall(r'@\w+\{([^,]+),', (REPORT/'references.bib').read_text()))
    cited = {key for group in re.findall(r'\\cite\{([^}]+)\}', text) for key in group.split(',')}
    assert len(keys) >= 5 and cited <= keys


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


def test_no_donor_identity_or_fake_pdf_validation():
    text = '\n'.join(p.read_text(encoding='utf-8') for p in (REPORT/'sections').glob('*.tex'))
    assert 'Nhữ Phạm Quang Mạnh' not in text
    metadata = (REPORT/'config/metadata.tex').read_text(encoding='utf-8')
    for command in ('TenTruong', 'TenVien', 'TenDeTai', 'TenNhom', 'DiaDiemThoiGian'):
        assert re.search(r'\\newcommand\{\\' + command + r'\}\{[^{}\n]+\}', metadata), command
    if not (REPORT/'main.pdf').exists():
        assert not json.loads((REPORT/'BUILD_VALIDATION.json').read_text())['pdf_verified']
