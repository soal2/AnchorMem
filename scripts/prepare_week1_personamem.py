"""Verify locally staged PersonaMem v1 32k files or fetch just the two pinned files."""

import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.week1_data import content_sha256
from src.week1_personamem import DATASET, FILES, data_files, source_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="fetch missing or mismatched pinned public files")
    args = parser.parse_args()
    manifest = source_manifest(ROOT)
    if args.download:
        folder = ROOT / "data/week1/datasets" / DATASET
        folder.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            target = folder / name
            expected = manifest["files"][name]
            if target.is_file() and content_sha256(target) == expected:
                continue
            url = f"https://huggingface.co/datasets/{manifest['repository']}/resolve/{manifest['revision']}/{name}"
            with NamedTemporaryFile(dir=folder, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    with urlopen(url, timeout=120) as response:
                        shutil.copyfileobj(response, stream)
                    stream.flush()
                    if content_sha256(temporary) != expected:
                        raise ValueError(f"Downloaded file digest mismatch: {name}")
                    temporary.replace(target)
                finally:
                    temporary.unlink(missing_ok=True)
    data_files(ROOT)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
