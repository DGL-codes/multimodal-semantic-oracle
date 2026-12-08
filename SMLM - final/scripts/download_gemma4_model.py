"""Download a pinned Gemma 4 snapshot with per-file ETA and checksums."""

import argparse
import hashlib
import json
import os
from pathlib import Path

# Use HTTP transfers so every file has a byte-based progress bar and ETA.
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm


REPO_ID = "google/gemma-4-E4B-it"
# Avoid Brotli decoding incompatibilities in existing HTTP client environments.
DOWNLOAD_HEADERS = {"Accept-Encoding": "identity"}
DEFAULT_DESTINATION = (
    Path(__file__).resolve().parents[2] / "image-models" / "gemma-4-E4B-it"
)


class EtaProgress(tqdm):
    def __init__(self, *args, **kwargs):
        kwargs.pop("name", None)
        kwargs.update(
            disable=False,
            ascii=True,
            dynamic_ncols=True,
            mininterval=0.5,
            bar_format=(
                "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} "
                "[{rate_fmt}, elapsed {elapsed}, ETA {remaining}]"
            ),
        )
        super().__init__(*args, **kwargs)


def file_hashes(path):
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    git_blob = hashlib.sha1(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as source, EtaProgress(
        total=size, desc=f"Verify {path.name}", unit="B", unit_scale=True
    ) as progress:
        while chunk := source.read(8 * 1024 * 1024):
            sha256.update(chunk)
            git_blob.update(chunk)
            progress.update(len(chunk))
    return sha256.hexdigest(), git_blob.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    args = parser.parse_args()
    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "download_manifest.json"

    revision = "main"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["repo_id"] != REPO_ID:
            raise RuntimeError("Destination contains a manifest for a different model")
        revision = previous["revision"]

    print(
        f"Fetching repository metadata from https://huggingface.co/{REPO_ID}",
        flush=True,
    )
    info = HfApi(
        endpoint="https://huggingface.co", headers=DOWNLOAD_HEADERS
    ).model_info(
        REPO_ID, revision=revision, files_metadata=True
    )
    if not info.sha or not info.siblings:
        raise RuntimeError("Repository metadata is missing its revision or file list")
    model_files = []
    for sibling in sorted(info.siblings, key=lambda item: item.rfilename):
        target = (destination / sibling.rfilename).resolve()
        if not target.is_relative_to(destination):
            raise RuntimeError(f"Invalid repository path: {sibling.rfilename}")
        if sibling.size is None:
            raise RuntimeError(f"Missing file size: {sibling.rfilename}")
        model_files.append(
            {
                "path": sibling.rfilename,
                "size": sibling.size,
                "sha256": sibling.lfs.sha256 if sibling.lfs else None,
                "git_blob_sha1": sibling.blob_id if not sibling.lfs else None,
            }
        )

    # Save the revision before downloading so an interrupted run resumes the same snapshot.
    manifest = {"repo_id": REPO_ID, "revision": info.sha, "files": model_files}
    temporary_manifest = destination / "download_manifest.json.tmp"
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    temporary_manifest.replace(manifest_path)
    print(f"Pinned revision: {info.sha}", flush=True)
    print(f"Destination: {destination}", flush=True)
    total_gb = sum(item["size"] for item in model_files) / 1e9
    print(f"Files: {len(model_files)}, total {total_gb:.2f} GB", flush=True)

    checksum_lines = []
    for index, entry in enumerate(model_files, start=1):
        print(f"\n[{index}/{len(model_files)}] {entry['path']}", flush=True)
        path = Path(
            hf_hub_download(
                REPO_ID,
                entry["path"],
                revision=info.sha,
                local_dir=destination,
                endpoint="https://huggingface.co",
                headers=DOWNLOAD_HEADERS,
                tqdm_class=EtaProgress,
            )
        )
        if path.stat().st_size != entry["size"]:
            raise RuntimeError(f"Size mismatch: {entry['path']}")
        sha256, git_blob = file_hashes(path)
        if entry["sha256"] and sha256 != entry["sha256"]:
            raise RuntimeError(f"SHA256 mismatch: {entry['path']}")
        if entry["git_blob_sha1"] and git_blob != entry["git_blob_sha1"]:
            raise RuntimeError(f"Git blob checksum mismatch: {entry['path']}")
        checksum_lines.append(f"{sha256}  {entry['path']}\n")

    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    checksum_lines.append(f"{manifest_hash}  download_manifest.json\n")
    with (destination / "SHA256SUMS").open("w", encoding="ascii", newline="\n") as output:
        output.writelines(checksum_lines)
    print("\nDOWNLOAD COMPLETE: all repository files verified.", flush=True)
    print(
        "Upload this folder and scripts/check_gemma4_deployment.py using interactive SFTP.",
        flush=True,
    )


if __name__ == "__main__":
    main()
