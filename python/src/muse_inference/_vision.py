"""Check a native vision pair's manifest and files before the worker starts.

The launcher that serves native images hashes the base, vision and tokenizer files against the manifest, and
the worker checks the mmproj digest and processor identity against the packages' metadata. So this side only
does the cheap checks that give a clear message early: the files exist and the manifest is well formed.
"""

from __future__ import annotations

import json
from pathlib import Path

from .catalog import SHA256_DIGEST

MANIFEST_LIMIT = 4096


def _schema_1(manifest: dict) -> None:
    """Schema 1 pins the base, vision and tokenizer files and the processor's Hub repository and revision."""
    for key in ("base_sha256", "vision_sha256", "tokenizer_sha256", "mmproj_sha256"):
        if not SHA256_DIGEST.fullmatch(str(manifest.get(key))):
            raise ValueError(f"The native vision manifest has no valid {key}")
    for key in ("processor_repo_url", "processor_revision"):
        if not isinstance(manifest.get(key), str) or not manifest[key]:
            raise ValueError(f"The native vision manifest has no valid {key}")


# Each schema's own key checks; a new schema adds an entry.
SCHEMAS = {1: _schema_1}


def read_manifest(path: Path) -> dict:
    with path.open("rb") as file:
        data = file.read(MANIFEST_LIMIT + 1)
    if len(data) > MANIFEST_LIMIT:
        raise ValueError(f"The native vision manifest exceeds {MANIFEST_LIMIT} bytes: {path}")
    try:
        manifest = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"The native vision manifest is not JSON: {path}") from error
    schema = manifest.get("schema") if isinstance(manifest, dict) else None
    if type(schema) is not int or schema not in SCHEMAS:
        supported = ", ".join(str(number) for number in SCHEMAS)
        raise ValueError(f"The native vision manifest uses schema {schema!r}; this version reads schema {supported}")
    SCHEMAS[schema](manifest)
    return manifest


def check_pair(vision: Path, manifest: Path) -> None:
    """Refuse a missing vision file or a malformed manifest before the worker starts."""
    for label, path in (("vision package", vision), ("vision manifest", manifest)):
        if not path.is_file():
            raise ValueError(f"Native {label} not found: {path}")
    read_manifest(manifest)
