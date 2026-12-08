"""Publish selected media and the batch result as content-addressed files."""

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit


MEDIA_EXTENSION = re.compile(r"\.[a-z0-9]{1,5}")
PUBLIC_PATH = re.compile(r"/(?:results/[0-9a-f]{64}\.json|media/[0-9a-f]{64}\.[a-z0-9]{1,5})")


class Publisher:
    def __init__(self, directory, base_url):
        base_url = base_url.rstrip("/")
        parsed = urlsplit(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.query or parsed.fragment or any(
            ord(char) < 33 or ord(char) > 126 or char == "|" for char in base_url
        ) or len(base_url) + len("/results/") + 64 + len(".json") > 512:
            raise ValueError("public_base_url must be an HTTP(S) base URL safe to store in the contract.")
        self.directory = Path(directory).resolve()
        self.base_url = base_url

    def store(self, directory, extension, chunks):
        folder = self.directory / directory
        folder.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="wb", dir=folder, delete=False) as handle:
                temporary = Path(handle.name)
                for chunk in chunks:
                    digest.update(chunk)
                    handle.write(chunk)
            sha256 = digest.hexdigest()
            name = f"{sha256}{extension}"
            os.replace(temporary, folder / name)
            return f"{self.base_url}/{directory}/{name}", sha256
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def batch(self, request, selections):
        results = []
        for object_id, report in selections:
            if report is None:
                results.append({"object_id": object_id, "status": "no_valid_candidate"})
                continue
            extension = report.path.suffix.lower()
            if not MEDIA_EXTENSION.fullmatch(extension):
                raise ValueError(f"Unsupported file extension for {object_id}: {extension}")
            with report.path.open("rb") as media:
                uri, digest = self.store("media", extension, iter(lambda: media.read(1024 * 1024), b""))
            results.append({
                "object_id": object_id, "status": "selected", "source_id": report.source,
                "uri": uri, "sha256": digest,
            })
        document = {
            "schema_version": 1, "request_id": request.request_id, "dataset_id": request.dataset_id,
            "batch_index": request.batch_index, "modality": request.modality, "results": results,
        }
        payload = json.dumps(document, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8") + b"\n"
        return self.store("results", ".json", [payload])
