"""Download a pinned official portable Tectonic release after user consent."""

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
target = root / ".tools" / "tectonic"
target.mkdir(parents=True, exist_ok=True)
url = "https://api.github.com/repos/tectonic-typesetting/tectonic/releases/tags/tectonic@0.17.0"
request = urllib.request.Request(url, headers={"User-Agent": "FER-report-builder"})
with urllib.request.urlopen(request, timeout=60) as stream:
    release = json.load(stream)
asset = next(
    a for a in release["assets"] if a["name"] == "tectonic-0.17.0-x86_64-pc-windows-msvc.zip"
)
with urllib.request.urlopen(asset["browser_download_url"], timeout=120) as stream:
    content = stream.read()
digest = hashlib.sha256(content).hexdigest()
expected = asset.get("digest")
if expected:
    assert expected == "sha256:" + digest, "Release checksum mismatch"
with zipfile.ZipFile(io.BytesIO(content)) as archive:
    member = next(item for item in archive.infolist() if item.filename.endswith("tectonic.exe"))
    (target / "tectonic.exe").write_bytes(archive.read(member))
(target / "download.json").write_text(
    json.dumps(
        {
            "source": asset["browser_download_url"],
            "sha256": digest,
            "release_digest_verified": bool(expected),
        },
        indent=2,
    )
)
print(
    f"Official portable Tectonic downloaded: {len(content):,} bytes; checksum verified={bool(expected)}"
)
