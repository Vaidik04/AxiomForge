"""Backup and checksum-verified restore utility for database and object storage."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


def backup_directory_with_checksums(source_dir: Path, backup_dir: Path) -> Path:
    """Copy artifacts from source_dir to backup_dir and write a SHA-256 manifest."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    checksums: dict[str, str] = {}
    if source_dir.exists():
        for src_file in sorted(source_dir.rglob("*")):
            if src_file.is_file():
                rel = src_file.relative_to(source_dir).as_posix()
                dest = backup_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dest)
                checksums[rel] = hashlib.sha256(dest.read_bytes()).hexdigest()

    manifest_path = backup_dir / "backup_manifest.json"
    manifest_path.write_text(json.dumps(checksums, sort_keys=True, indent=2), encoding="utf-8")
    return manifest_path


def restore_and_verify_backup(backup_dir: Path, restore_dir: Path) -> bool:
    """Restore backed-up files to restore_dir and verify every SHA-256 checksum."""
    manifest_path = backup_dir / "backup_manifest.json"
    checksums: dict[str, str] = json.loads(manifest_path.read_text(encoding="utf-8"))
    restore_dir.mkdir(parents=True, exist_ok=True)

    for rel, expected_sha in checksums.items():
        src = backup_dir / rel
        if not src.exists():
            return False
        dest = restore_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        actual_sha = hashlib.sha256(dest.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            return False
    return True
