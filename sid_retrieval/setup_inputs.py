"""Restore the exact public data and artifacts used by the paper."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from .prepare_data import prepare, source_files


ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_URL = (
    "https://raw.githubusercontent.com/Gabriel-reina/ReSID/"
    "bb5bdc94707f43223eb1c1cca067534b42be9117/"
)
DATA_URL = "https://huggingface.co/kkknight/MiniOneRec/resolve/05e372f/Amazon/"


def check(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def save(stream, path, expected=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("wb") as handle:
            copyfileobj(stream, handle)
        if expected is not None:
            check(temporary, expected)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def download(url, path, expected=None):
    if path.exists() and expected is not None:
        check(path, expected)
        return
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as stream:
                save(stream, path, expected)
            return
        except (OSError, HTTPException) as error:
            if attempt == 2:
                raise RuntimeError(f"Download failed: {url}") from error


def setup(root, data_source=None, artifact_archive=None, *, data_only=False):
    manifest = json.loads((root / "MANIFEST.sha256.json").read_text())
    artifacts = {} if data_only else manifest["external_artifacts"]
    if data_only:
        pass
    elif artifact_archive is None:
        print(f"Checking or downloading {len(artifacts)} frozen artifacts", flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs = [pool.submit(download, ARTIFACTS_URL + name, root / name, expected)
                    for name, expected in artifacts.items()]
            for job in jobs:
                job.result()
    else:
        print(f"Checking or restoring {len(artifacts)} frozen artifacts", flush=True)
        with ZipFile(artifact_archive) as archive:
            for name, expected in artifacts.items():
                path = root / name
                if path.exists():
                    check(path, expected)
                else:
                    with archive.open(name) as stream:
                        save(stream, path, expected)

    data_paths = manifest["external_data"]
    if (root / "data").exists():
        for name, expected in data_paths.items():
            check(root / name, expected)
    else:
        print("Preparing Industrial and Office", flush=True)
        with TemporaryDirectory(dir=root) as directory:
            workspace = Path(directory)
            if data_source is None:
                data_source = workspace / "Amazon"
                with ThreadPoolExecutor(max_workers=4) as pool:
                    jobs = [pool.submit(download, DATA_URL + name, data_source / name)
                            for name in source_files()]
                    for job in jobs:
                        job.result()
            prepare(data_source, workspace / "data")
            for name, expected in data_paths.items():
                check(workspace / name, expected)
            (workspace / "data").rename(root / "data")
    print(f"Verified {len(artifacts)} artifacts and {len(data_paths)} data files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data-source", type=Path, help="Use a local MiniOneRec Amazon directory")
    parser.add_argument("--artifact-archive", type=Path, help="Use the optional local ReSID artifact ZIP")
    parser.add_argument("--data-only", action="store_true", help="Prepare only public data, without ReSID artifacts")
    args = parser.parse_args()
    if args.data_only and args.artifact_archive:
        parser.error("--data-only and --artifact-archive are mutually exclusive")
    setup(args.root, args.data_source, args.artifact_archive, data_only=args.data_only)


if __name__ == "__main__":
    main()
