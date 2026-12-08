"""Download the portable EBind image bundle with byte-based ETA and hashes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

# HTTP exposes per-file byte progress and avoids incompatible Brotli decoders.
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from decentralized_truth_discovery.baselines.ebind_image_encoder import (
    EBIND_CODE_REVISION, EBIND_MODEL, EBIND_REVISION, PE_FILENAME, PE_MODEL, PE_REVISION,
)
from decentralized_truth_discovery.baselines.image_baselines import atomic_json

HEADERS = {"Accept-Encoding": "identity"}
REPOSITORIES = [
    (EBIND_MODEL, EBIND_REVISION, "", ["config.json", "model.safetensors", "README.md"]),
    (PE_MODEL, PE_REVISION, "backbones/PE-Core-L14-336", [PE_FILENAME, "README.md"]),
]


class EtaProgress(tqdm):
    def __init__(self, *args, **kwargs):
        kwargs.pop("name", None)
        kwargs.update(
            disable=False, ascii=True, dynamic_ncols=True, mininterval=0.5,
            bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{rate_fmt}, elapsed {elapsed}, ETA {remaining}]",
        )
        super().__init__(*args, **kwargs)


def verify_file(path, entry):
    if path.stat().st_size != entry["size"]:
        raise RuntimeError(f"Size mismatch: {path}")
    sha256 = hashlib.sha256()
    git_blob = hashlib.sha1(f"blob {entry['size']}\0".encode("ascii"))
    with path.open("rb") as handle, EtaProgress(
        total=entry["size"], desc=f"Verify {path.name}", unit="B", unit_scale=True,
    ) as progress:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            sha256.update(chunk)
            git_blob.update(chunk)
            progress.update(len(chunk))
    actual = sha256.hexdigest()
    if entry["sha256"] and actual != entry["sha256"]:
        raise RuntimeError(f"SHA256 mismatch: {path}")
    if entry["git_blob_sha1"] and git_blob.hexdigest() != entry["git_blob_sha1"]:
        raise RuntimeError(f"Git blob checksum mismatch: {path}")
    return actual


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path,
                        default=PROJECT.parent / "image-models/ebind-audio-vision")
    args = parser.parse_args(argv)
    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    api = HfApi(endpoint="https://huggingface.co", headers=HEADERS)
    entries = []
    for repository, revision, subdirectory, names in REPOSITORIES:
        print(f"Fetching pinned metadata: {repository} @ {revision}", flush=True)
        info = api.model_info(repository, revision=revision, files_metadata=True)
        files = {item.rfilename: item for item in info.siblings}
        for name in names:
            item = files[name]
            if item.size is None:
                raise RuntimeError(f"Missing file size: {repository}/{name}")
            entries.append({
                "repo_id": repository, "revision": revision, "filename": name,
                "subdirectory": subdirectory, "path": (Path(subdirectory) / name).as_posix(),
                "size": item.size, "sha256": item.lfs.sha256 if item.lfs else None,
                "git_blob_sha1": item.blob_id if not item.lfs else None,
            })
    manifest = {"bundle": "ebind-image-v1", "code_revision": EBIND_CODE_REVISION, "files": entries}
    manifest_path = destination / "download_manifest.json"
    if manifest_path.is_file() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise RuntimeError("Destination contains a different model bundle manifest")
    # Pin all inputs before the first transfer, allowing safe retries.
    atomic_json(manifest_path, manifest)
    print(f"Destination: {destination}", flush=True)
    print(f"Total: {sum(item['size'] for item in entries) / 1e9:.2f} GB; image inference bundle", flush=True)
    checksums = []
    for index, entry in enumerate(entries, 1):
        print(f"\n[{index}/{len(entries)}] {entry['path']}", flush=True)
        path = Path(hf_hub_download(
            entry["repo_id"], entry["filename"], revision=entry["revision"],
            local_dir=destination / entry["subdirectory"], endpoint="https://huggingface.co",
            headers=HEADERS, tqdm_class=EtaProgress,
        ))
        checksums.append(f"{verify_file(path, entry)}  {entry['path']}\n")
    checksums.append(f"{hashlib.sha256(manifest_path.read_bytes()).hexdigest()}  download_manifest.json\n")
    with (destination / "SHA256SUMS").open("w", encoding="ascii", newline="\n") as handle:
        handle.writelines(checksums)
    print("\nDOWNLOAD COMPLETE: pinned EBind and visual backbone verified.", flush=True)


if __name__ == "__main__":
    main()
